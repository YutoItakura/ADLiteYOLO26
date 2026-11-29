# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build a high-fidelity pretrained ADLite-YOLO26 checkpoint from official or domain-trained `yolo26*.pt` weights.

Pipeline:
1. 100% Tensor Initialization via `DetectionModel.load()`:
   - Bit-for-bit copy of Stem, P2/P3 C3k2, Downsample Convs, SPPF, C2PSA, Detect head, and all C3k2/Bottleneck BNs.
   - Sign-consistent Rank-1 Kronecker-SVD projection of every dense 3x3 `Bottleneck` into `cv1`, `cv2`, and all 4
     spatial depthwise branches (`dw_lk`, `dw_3x3`, `dw_h`, `dw_v`) of `ADLiteBottleneck`.
2. Forward BatchNorm Calibration Pass on real images prior to gradient updates.
3. Multi-Level Dense Distillation across all mid/deep stages (`C3k2_ADLite`, `SPPF`, `C2PSA`) combining:
   - Channel-Wise Softmax KL Distillation (CWD, ICCV 2021) for spatial activation map alignment,
   - Spatial Attention Map L2 alignment,
   - Scale-normalized SmoothL1 + Cosine feature alignment,
   - Dual-Head (`one2many` + `one2one`) classification & foreground-weighted box regression alignment.
4. Two-Stage Resolution Schedule (`imgsz=640` -> `high_imgsz=1024`) to calibrate 9x9 & strip kernels for high-res input.

Usage (Google Colab / CLI):
    python tools/build_pretrain.py --teacher yolo26s.pt --student-cfg yolo26s-adlite.yaml --out yolo26s-adlite-pretrain.pt --nc 3 --epochs 25 --batch 32
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ultralytics import YOLO
from ultralytics.nn.modules.block import C2PSA, SPPF, C3k2_ADLite
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.torch_utils import ModelEMA

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}


class UnlabeledImageDataset(Dataset):
    """Lightweight image dataset for label-free Teacher-Student distillation."""

    def __init__(self, img_dirs: list[Path], imgsz: int = 640, max_images: int = 0):
        self.files = []
        for d in img_dirs:
            if d.is_dir():
                self.files.extend(sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS))
        if max_images > 0:
            self.files = self.files[:max_images]
        if not self.files:
            raise FileNotFoundError(f"No images found in {img_dirs}")
        self.set_imgsz(imgsz)

    def set_imgsz(self, imgsz: int) -> None:
        """Update spatial crop resolution dynamically for progressive multi-scale distillation."""
        self.imgsz = imgsz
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


def dense_feature_distill_loss(s_feat: torch.Tensor, t_feat: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Combine SmoothL1, Cosine, Channel-Wise KL (CWD), and Spatial Attention alignment."""
    s_f = s_feat.float()
    t_f = t_feat.float().detach()

    # 1. Scale-normalized SmoothL1 + Cosine direction
    scale = t_f.std().clamp(min=0.1)
    l1 = F.smooth_l1_loss(s_f / scale, t_f / scale)
    cos = 1.0 - F.cosine_similarity(s_f, t_f, dim=1).mean()

    # 2. Channel-Wise Distillation (CWD): align spatial probability map per channel
    b, c, h, w = s_f.shape
    if h * w > 1:
        s_logp = F.log_softmax(s_f.view(b, c, -1) / tau, dim=-1)
        t_p = F.softmax(t_f.view(b, c, -1) / tau, dim=-1)
        cwd = F.kl_div(s_logp, t_p, reduction="batchmean") * (tau**2) / c
    else:
        cwd = s_f.new_zeros(())

    # 3. Spatial Attention Map alignment
    s_att = F.normalize(s_f.pow(2).mean(dim=1).view(b, -1), dim=-1)
    t_att = F.normalize(t_f.pow(2).mean(dim=1).view(b, -1), dim=-1)
    att = F.mse_loss(s_att, t_att) * (h * w)

    return l1 + 0.5 * cos + 0.5 * cwd + 0.25 * att


def dual_head_distill_loss(s_preds: dict, t_preds: dict) -> torch.Tensor:
    """Distill both `one2many` and `one2one` classification probabilities and foreground box regressions."""
    total = None
    branches = ("one2many", "one2one") if ("one2many" in s_preds and "one2many" in t_preds) else (None,)
    for br in branches:
        sp = s_preds[br] if br else s_preds
        tp = t_preds[br] if br else t_preds

        s_scores = sp["scores"].float()
        t_probs = tp["scores"].float().detach().sigmoid()
        focal_w = (t_probs - s_scores.detach().sigmoid()).abs().pow(1.5) + 0.05
        cls_l = (F.binary_cross_entropy_with_logits(s_scores, t_probs, reduction="none") * focal_w).mean() * 4.0

        fg_w = t_probs.amax(dim=1, keepdim=True)
        box_l = (F.smooth_l1_loss(sp["boxes"].float(), tp["boxes"].float().detach(), reduction="none") * fg_w).sum() / (
            fg_w.sum() * 4.0 + 1e-6
        )
        branch_loss = cls_l + box_l
        total = branch_loss if total is None else (total + 0.5 * branch_loss)
    return total


@torch.no_grad()
def calibrate_adlite_bn_stats(student: DetectionModel, loader: DataLoader, dev: torch.device, max_batches: int = 16) -> None:
    """Calibrate running_mean and running_var of newly decomposed `C3k2_ADLite` BN layers before optimization."""
    student.eval()
    for m in student.model:
        if isinstance(m, C3k2_ADLite):
            m.train(True)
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
    high_imgsz: int = 1024,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    workers: int = 2,
    max_images: int = 0,
    device: str = "",
) -> Path:
    """Create a pretrained `.pt` checkpoint for ADLite-YOLO26 via Kronecker-SVD transfer + multi-scale distillation."""
    dev = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    teacher_yolo = YOLO(teacher_weights)
    teacher, _ = load_checkpoint(teacher_yolo.ckpt_path or teacher_weights, device="cpu", fuse=False)
    teacher_nc = teacher.yaml["nc"]

    # Step 1: 100% tensor initialization via built-in Kronecker-SVD inside `DetectionModel.load()`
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

        # Step 2: Calibrate `C3k2_ADLite` BatchNorm statistics on real images before creating EMA
        calibrate_adlite_bn_stats(student, loader, dev, max_batches=min(16, len(loader)))
        ema = ModelEMA(student)

        # Hook every C3k2_ADLite, SPPF, and C2PSA stage for comprehensive mid/deep/neck alignment
        first_adlite = next(i for i, m in enumerate(student.model) if isinstance(m, C3k2_ADLite))
        align_indices = [
            i for i, m in enumerate(student.model) if i >= first_adlite and isinstance(m, (C3k2_ADLite, SPPF, C2PSA))
        ]
        head_inputs = set(student.model[-1].f) if isinstance(student.model[-1].f, list) else set()
        stage_weights = {k: (2.0 if k in head_inputs else 1.0) for k in align_indices}
        w_total = sum(stage_weights.values())

        t_feats: dict[int, torch.Tensor] = {}
        s_feats: dict[int, torch.Tensor] = {}
        hooks = []
        for idx in align_indices:
            hooks.append(teacher.model[idx].register_forward_hook(lambda m, inp, out, k=idx: t_feats.__setitem__(k, out)))
            hooks.append(student.model[idx].register_forward_hook(lambda m, inp, out, k=idx: s_feats.__setitem__(k, out)))

        # Phase 1 (first 75% epochs @ imgsz): train C3k2_ADLite blocks
        # Phase 2 (last 25% epochs @ high_imgsz): fine-tune mid/deep backbone & neck at high resolution
        phase1_epochs = max(int(epochs * 0.75), 1)
        student.eval()
        for m in student.model:
            req = isinstance(m, C3k2_ADLite)
            m.train(req)
            for p in m.parameters():
                p.requires_grad_(req)

        optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

        LOGGER.info(
            f"Distilling on {len(dataset)} images for {epochs} epochs on {dev} "
            f"(Phase1={imgsz}px, Phase2={high_imgsz}px, stages={align_indices})"
        )

        try:
            for epoch in range(epochs):
                if epoch == phase1_epochs and epochs > 1:
                    high_bs = max(batch_size // max((high_imgsz // imgsz) ** 2, 1), 1) if high_imgsz > imgsz else batch_size
                    if high_imgsz != imgsz:
                        dataset.set_imgsz(high_imgsz)
                        loader = DataLoader(
                            dataset,
                            batch_size=high_bs,
                            shuffle=True,
                            num_workers=workers,
                            pin_memory=(dev.type == "cuda"),
                            drop_last=(len(dataset) >= high_bs),
                        )
                    LOGGER.info(
                        f"Phase 2: High-res ({dataset.imgsz}px, batch={high_bs}) mid/deep alignment "
                        "(preserving exact early P1-P3 and Detect head)..."
                    )
                    for i, m in enumerate(student.model):
                        req = first_adlite <= i < len(student.model) - 1
                        m.train(req)
                        for p in m.parameters():
                            p.requires_grad_(req)
                    optimizer = torch.optim.AdamW(
                        [p for p in student.parameters() if p.requires_grad], lr=lr * 0.25, weight_decay=1e-4
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(epochs - epoch, 1), eta_min=lr * 0.02
                    )

                running_loss = 0.0
                for imgs in loader:
                    imgs = imgs.to(dev, non_blocking=True)
                    t_feats.clear()
                    s_feats.clear()

                    with torch.no_grad(), torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
                        t_out = teacher(imgs)
                        t_raw = t_out[1] if isinstance(t_out, tuple) else t_out

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
                        # Forward student; Detect head stays in eval() so it returns `(y, raw_dict)`; unpack cleanly
                        s_out = student(imgs)
                        s_raw = s_out[1] if isinstance(s_out, tuple) else s_out
                        feat_l = (
                            sum(
                                stage_weights[k] * dense_feature_distill_loss(s_feats[k], t_feats[k])
                                for k in align_indices
                            )
                            / w_total
                        )
                        head_l = dual_head_distill_loss(s_raw, t_raw)
                        loss = feat_l + 0.25 * head_l

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
                    scaler.step(optimizer)
                    scaler.update()
                    ema.update(student)
                    running_loss += loss.item()

                scheduler.step()
                avg_loss = running_loss / max(len(loader), 1)
                LOGGER.info(f"Epoch [{epoch + 1}/{epochs}] distill_loss={avg_loss:.4f}")
        finally:
            for h in hooks:
                h.remove()

        export_model = deepcopy(ema.ema).cpu()
    else:
        export_model = deepcopy(student).cpu()

    if nc != teacher_nc:
        target_model = DetectionModel(student_cfg, nc=nc, verbose=False)
        csd = export_model.float().state_dict()
        matched = {
            k: v for k, v in csd.items() if k in target_model.state_dict() and v.shape == target_model.state_dict()[k].shape
        }
        target_model.load_state_dict(matched, strict=False)
        target_model.model[-1].bias_init()
        LOGGER.info(
            f"Adapted pretrained checkpoint head from nc={teacher_nc} to nc={nc} "
            f"({len(matched)}/{len(target_model.state_dict())} tensors)."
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
    parser = argparse.ArgumentParser(description="Build pretrained ADLite-YOLO26 weights via Kronecker-SVD + CWD.")
    parser.add_argument("--teacher", type=str, default="yolo26s.pt", help="Teacher weights (yolo26s.pt or best.pt)")
    parser.add_argument("--student-cfg", type=str, default="yolo26s-adlite.yaml", help="Student ADLite YAML config")
    parser.add_argument("--out", type=str, default="yolo26s-adlite-pretrain.pt", help="Output .pt checkpoint path")
    parser.add_argument("--nc", type=int, default=3, help="Target number of classes for output pretrain.pt")
    parser.add_argument("--img-dirs", type=str, nargs="*", default=None, help="Optional image directories for alignment")
    parser.add_argument("--imgsz", type=int, default=640, help="Phase 1 alignment image size")
    parser.add_argument("--high-imgsz", type=int, default=1024, help="Phase 2 high-resolution alignment image size")
    parser.add_argument("--epochs", type=int, default=25, help="Number of distillation epochs (0 = SVD transfer only)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size for Phase 1")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate")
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
        high_imgsz=opt.high_imgsz,
        epochs=opt.epochs,
        batch_size=opt.batch,
        lr=opt.lr,
        workers=opt.workers,
        max_images=opt.max_images,
        device=opt.device,
    )
