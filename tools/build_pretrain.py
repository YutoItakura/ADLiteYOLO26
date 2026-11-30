# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build a pretrained ADLite-YOLO26 checkpoint (e.g. `yolo26s-adlite-pretrain.pt`) from official `yolo26*.pt` weights.

Pipeline:
1. Unified 100% Tensor Initialization via `DetectionModel.load()`:
   - Bit-for-bit transfer of all structure-matching layers (Stem, P2/P3 C3k2, Downsample Convs, SPPF, C2PSA, PSABlock,
     and Detect head), which remain strictly frozen (`eval()`, `requires_grad=False`) throughout alignment.
   - Analytical 5x5 impulse decomposition into every `ADLiteBottleneck` (`rep_dw` and `pw`) with Kaiming-safe variance.
2. Forward BatchNorm Calibration Pass on real images for `C3k2_ADLite` blocks prior to gradient updates.
3. Label-free Teacher-Student Feature Alignment (`SmoothL1 + 0.5 * Cosine`) across all mid/deep stages (`C3k2_ADLite`,
   `SPPF`, `C2PSA`) with 2x priority weighting on the three neck outputs (`[16, 19, 22]`) entering `Detect`.

Usage (Google Colab / CLI):
    python tools/build_pretrain.py --teacher yolo26s.pt --student-cfg yolo26s-adlite.yaml \
        --out yolo26s-adlite-pretrain.pt --nc 3 --epochs 12 --batch 32
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ultralytics import YOLO
from ultralytics.nn.modules.block import C2PSA, SPPF, C3k2_ADLite, C3k2_light, PSABlock
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.torch_utils import ModelEMA

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}


class UnlabeledImageDataset(Dataset):
    """Lightweight image dataset for label-free Teacher-Student feature alignment."""

    def __init__(self, img_dirs: list[Path], imgsz: int = 640, max_images: int = 0):
        self.files = []
        for d in img_dirs:
            if d.is_dir():
                self.files.extend(sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS))
        if max_images > 0:
            self.files = self.files[:max_images]
        if not self.files:
            raise FileNotFoundError(f"No images found in {img_dirs}")
        self.tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(imgsz, scale=(0.5, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.files[idx]
        with Image.open(path) as im:
            return self.tf(im.convert("RGB"))


def ensure_coco_val2017(cache_dir: Path) -> Path:
    """Download COCO val2017 (5,000 natural images, ~778MB) if no image folder is provided."""
    val_dir = cache_dir / "val2017"
    if not val_dir.exists() or not any(val_dir.iterdir()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_download("http://images.cocodataset.org/zips/val2017.zip", dir=cache_dir, unzip=True, delete=True)
    return val_dir


def normalized_feat_loss(s_feat: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
    """Scale-normalized SmoothL1 + cosine feature alignment loss (v1 formulation)."""
    s_f = s_feat.float()
    t_f = t_feat.float().detach()
    scale = t_f.std().clamp(min=0.1)
    l1 = F.smooth_l1_loss(s_f / scale, t_f / scale)
    cos = 1.0 - F.cosine_similarity(s_f, t_f, dim=1).mean()
    return l1 + 0.5 * cos


def set_adlite_trainable_mode(student: DetectionModel) -> None:
    """Freeze all structure-matching layers (`eval`, `requires_grad=False`) and enable training only on new blocks."""
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    for m in student.model:
        if isinstance(m, (C3k2_ADLite, C3k2_light)):
            m.train(True)
            for p in m.parameters():
                p.requires_grad_(True)
            # Keep pretrained PSABlock inside `attn=True` layer strictly frozen in eval mode
            for sub in m.modules():
                if isinstance(sub, PSABlock):
                    sub.eval()
                    for p in sub.parameters():
                        p.requires_grad_(False)


@torch.no_grad()
def calibrate_adlite_bn_stats(
    student: DetectionModel, loader: DataLoader, dev: torch.device, max_batches: int = 16
) -> None:
    """Calibrate running_mean and running_var of decomposed blocks while keeping frozen layers in eval mode."""
    set_adlite_trainable_mode(student)
    for step, imgs in enumerate(loader):
        if step >= max_batches:
            break
        with torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
            _ = student(imgs.to(dev, non_blocking=True))
    student.eval()


def build_pretrain(
    teacher_weights: str = "yolo26s.pt",
    student_cfg: str = "yolo26s-adlite.yaml",
    output_path: str = "yolo26s-adlite-pretrain.pt",
    nc: int = 3,
    img_dirs: list[str] | None = None,
    imgsz: int = 640,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2e-3,
    workers: int = 2,
    max_images: int = 0,
    device: str = "",
) -> Path:
    """Create a pretrained `.pt` checkpoint by aligning only replaced blocks while freezing all matching layers."""
    dev = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    teacher_yolo = YOLO(teacher_weights)
    teacher, _ = load_checkpoint(teacher_yolo.ckpt_path or teacher_weights, device="cpu", fuse=False)
    teacher_nc = teacher.yaml["nc"]

    # Step 1: Unified 100% tensor initialization via built-in `DetectionModel.load()`
    student = DetectionModel(student_cfg, nc=teacher_nc, verbose=False)
    student.names = deepcopy(teacher.names)
    student.load(teacher, verbose=True)

    if epochs > 0:
        dirs = [Path(p) for p in img_dirs] if img_dirs else [ensure_coco_val2017(Path("datasets/coco_align"))]
        dataset = UnlabeledImageDataset(dirs, imgsz=imgsz, max_images=max_images)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=(dev.type == "cuda"),
            drop_last=(len(dataset) >= batch_size),
        )

        teacher = teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student = student.to(dev)

        # Step 2: Calibrate BN running stats of new blocks before constructing EMA
        calibrate_adlite_bn_stats(student, loader, dev, max_batches=min(16, len(loader)))
        ema = ModelEMA(student)

        # Step 3: Hook replaced stages + SPPF/C2PSA, weighting Detect inputs `[16, 19, 22]` 2x
        first_new = next(i for i, m in enumerate(student.model) if isinstance(m, (C3k2_ADLite, C3k2_light)))
        align_indices = [
            i
            for i, m in enumerate(student.model)
            if i >= first_new and isinstance(m, (C3k2_ADLite, C3k2_light, SPPF, C2PSA))
        ]
        head_inputs = set(student.model[-1].f) if isinstance(student.model[-1].f, list) else set()
        stage_weights = {k: (2.0 if k in head_inputs else 1.0) for k in align_indices}
        w_total = sum(stage_weights.values())

        t_feats: dict[int, torch.Tensor] = {}
        s_feats: dict[int, torch.Tensor] = {}
        hooks = []
        for idx in align_indices:
            hooks.append(
                teacher.model[idx].register_forward_hook(lambda m, inp, out, k=idx: t_feats.__setitem__(k, out))
            )
            hooks.append(
                student.model[idx].register_forward_hook(lambda m, inp, out, k=idx: s_feats.__setitem__(k, out))
            )

        # Keep all structure-matching layers strictly frozen (`eval` + `requires_grad=False`) across all epochs
        set_adlite_trainable_mode(student)
        optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

        LOGGER.info(
            f"Distilling on {len(dataset)} images for {epochs} epochs on {dev} "
            f"(imgsz={imgsz}, batch={batch_size}, stages={align_indices})"
        )

        try:
            for epoch in range(epochs):
                running_loss = 0.0
                for imgs in loader:
                    imgs = imgs.to(dev, non_blocking=True)
                    t_feats.clear()
                    s_feats.clear()

                    with torch.no_grad(), torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
                        _ = teacher(imgs)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
                        _ = student(imgs)
                        loss = (
                            sum(stage_weights[k] * normalized_feat_loss(s_feats[k], t_feats[k]) for k in align_indices)
                            / w_total
                        )

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
                    scaler.step(optimizer)
                    scaler.update()
                    ema.update(student)
                    running_loss += loss.item()

                scheduler.step()
                avg_loss = running_loss / max(len(loader), 1)
                LOGGER.info(f"Epoch [{epoch + 1}/{epochs}] feature_align_loss={avg_loss:.4f}")
        finally:
            for h in hooks:
                h.remove()

        export_model = deepcopy(ema.ema).cpu()
    else:
        export_model = deepcopy(student).cpu()

    if nc != teacher_nc:
        target_model = DetectionModel(student_cfg, nc=nc, verbose=False)
        target_sd = target_model.state_dict()
        csd = export_model.float().state_dict()
        matched = {k: v for k, v in csd.items() if k in target_sd and v.shape == target_sd[k].shape}
        target_model.load_state_dict(matched, strict=False)
        target_model.model[-1].bias_init()
        LOGGER.info(
            f"Adapted pretrained checkpoint head from nc={teacher_nc} to nc={nc} "
            f"({len(matched)}/{len(target_sd)} tensors)."
        )
        export_model = target_model

    export_model.eval()
    for p in export_model.parameters():
        p.requires_grad_(False)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": export_model.half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {**DEFAULT_CFG_DICT, "model": student_cfg},
        "date": None,
        "version": None,
    }
    torch.save(ckpt, out_file)
    LOGGER.info(f"Saved pretrained ADLite checkpoint to {out_file} ({out_file.stat().st_size / 1e6:.2f} MB)")
    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pretrained ADLite-YOLO26 weights via teacher alignment.")
    parser.add_argument("--teacher", type=str, default="yolo26s.pt", help="Official teacher weights (e.g. yolo26s.pt)")
    parser.add_argument("--student-cfg", type=str, default="yolo26s-adlite.yaml", help="Student ADLite YAML config")
    parser.add_argument("--out", type=str, default="yolo26s-adlite-pretrain.pt", help="Output .pt checkpoint path")
    parser.add_argument("--nc", type=int, default=3, help="Target number of classes for output pretrain.pt")
    parser.add_argument(
        "--img-dirs", type=str, nargs="*", default=None, help="Optional image directories for alignment"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Alignment image size")
    parser.add_argument("--epochs", type=int, default=12, help="Feature-alignment epochs (0 = analytical only)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial learning rate")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--max-images", type=int, default=0, help="Optional cap on dataset images (0 = all)")
    parser.add_argument("--device", type=str, default="", help="Device, e.g. '0' or 'cpu'")
    return parser.parse_args()


if __name__ == "__main__":
    opt = parse_args()
    build_pretrain(
        teacher_weights=opt.teacher,
        student_cfg=opt.student_cfg,
        output_path=opt.out,
        nc=opt.nc,
        img_dirs=opt.img_dirs,
        imgsz=opt.imgsz,
        epochs=opt.epochs,
        batch_size=opt.batch,
        lr=opt.lr,
        workers=opt.workers,
        max_images=opt.max_images,
        device=opt.device,
    )
