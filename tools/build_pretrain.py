# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build a pretrained ADLite-YOLO26 checkpoint (e.g. `yolo26s-adlite-pretrain.pt`) from official `yolo26*.pt` weights.

Pipeline:
1. Exact weight transfer of all matching layers (Stem, Downsample Convs, SPPF, C2PSA, Detect head, C3k2 1x1 projections).
2. Analytical 2-layer 3x3 -> 5x5 impulse decomposition from each teacher `Bottleneck` into each student `ADLiteBottleneck`.
3. Self-supervised (label-free) Teacher-Student multi-stage feature + head alignment on natural images (COCO val2017
   5,000 images auto-downloaded, plus optional domain images) to recover COCO representation quality in ~5-10 minutes
   on a single GPU.

Usage (Google Colab / CLI):
    python tools/build_pretrain.py --teacher yolo26s.pt --student-cfg yolo26s-adlite.yaml --out yolo26s-adlite-pretrain.pt --epochs 12 --batch 32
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
from ultralytics.nn.modules.block import ADLiteBottleneck, ADLiteC3k, Bottleneck, C3k, C3k2, C3k2_ADLite
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.torch_utils import ModelEMA, fuse_conv_and_bn

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}


def decompose_bottleneck_to_adlite(t_bn: Bottleneck, s_bn: ADLiteBottleneck) -> None:
    """Transfer exact 1-to-1 channel projections (`cv1 -> pw1`, `cv2 -> pw2`) and spatial impulse into `ADLiteBottleneck`."""
    with torch.no_grad():
        w1 = t_bn.cv1.conv.weight.detach().cpu().float()  # (c_, c1, 3, 3)
        w2 = t_bn.cv2.conv.weight.detach().cpu().float()  # (c2, c_, 3, 3)

        if w1.shape[:2] != s_bn.pw1.conv.weight.shape[:2] or w2.shape[:2] != s_bn.pw2.conv.weight.shape[:2]:
            return

        # 1. Exact 1-to-1 channel basis transfer: sum 3x3 kernels into 1x1 `pw1`/`pw2` and copy exact pretrained BNs!
        w1_1x1 = w1.sum(dim=(2, 3), keepdim=True)
        w2_1x1 = w2.sum(dim=(2, 3), keepdim=True)
        s_bn.pw1.conv.weight.copy_(w1_1x1.to(s_bn.pw1.conv.weight.dtype))
        s_bn.pw1.bn.load_state_dict(t_bn.cv1.bn.state_dict())
        s_bn.pw2.conv.weight.copy_(w2_1x1.to(s_bn.pw2.conv.weight.dtype))
        s_bn.pw2.bn.load_state_dict(t_bn.cv2.bn.state_dict())

        # 2. Extract diagonal spatial filters from teacher 5x5 impulse into `dw_lk` & `cd_weight`
        # Keep Kaiming weights on `dw_h` and `dw_v` (scaled via BN gamma=0.15) so `running_var` NEVER collapses to 1e-6!
        c_ = w1.shape[0]
        c_sp = s_bn.c_sp
        sp_idx = torch.arange(c_sp)
        # Per-channel spatial template from cv1 & cv2 diagonal 3x3 filters convolved -> (c_sp, 1, 5, 5)
        d1 = w1[sp_idx, sp_idx % w1.shape[1]].unsqueeze(1)  # (c_sp, 1, 3, 3)
        d2 = w2[sp_idx % w2.shape[0], sp_idx].unsqueeze(1)  # (c_sp, 1, 3, 3)
        imp = torch.zeros(c_sp, c_sp, 9, 9)
        imp[sp_idx, sp_idx, 4, 4] = 1.0
        z1 = F.conv2d(imp, d1, padding=1, groups=c_sp)
        k_diag = F.conv2d(z1, d2, padding=1, groups=c_sp)[sp_idx, sp_idx].unsqueeze(1)[:, :, 2:7, 2:7]  # (c_sp, 1, 5, 5)

        target_std = s_bn.rep_dw.dw_lk.conv.weight.std()
        k_norm = k_diag * (target_std / (k_diag.std() + 1e-6))
        pad = (s_bn.rep_dw.k - 5) // 2
        if pad >= 0:
            s_bn.rep_dw.dw_lk.conv.weight[:, :, pad : pad + 5, pad : pad + 5].mul_(0.3).add_(
                (0.7 * k_norm).to(s_bn.rep_dw.dw_lk.conv.weight.dtype)
            )
        patch_3 = k_diag[:, :, 1:4, 1:4]
        norm_3 = patch_3 * (s_bn.rep_dw.dw_3x3.conv.weight.std() / (patch_3.std() + 1e-6))
        s_bn.rep_dw.dw_3x3.conv.weight.mul_(0.3).add_((0.7 * norm_3).to(s_bn.rep_dw.dw_3x3.conv.weight.dtype))

        # 3. Non-expansive ECA gate initialized smoothly at sigmoid(1.0) = 0.731
        s_bn.eca.conv.weight.zero_()
        if s_bn.eca.conv.bias is not None:
            s_bn.eca.conv.bias.fill_(1.0)


def apply_analytical_init(teacher: DetectionModel, student: DetectionModel) -> int:
    """Transfer exact weights and decompose all paired C3k2 -> C3k2_ADLite bottlenecks."""
    student.load(teacher, verbose=True)
    decomposed = 0
    for t_mod, s_mod in zip(teacher.model, student.model):
        if isinstance(t_mod, C3k2) and isinstance(s_mod, C3k2_ADLite):
            for t_blk, s_blk in zip(t_mod.m, s_mod.m):
                if isinstance(t_blk, Bottleneck) and isinstance(s_blk, ADLiteBottleneck):
                    decompose_bottleneck_to_adlite(t_blk, s_blk)
                    decomposed += 1
                elif isinstance(t_blk, C3k) and isinstance(s_blk, ADLiteC3k):
                    for tb, sb in zip(t_blk.m, s_blk.m):
                        if isinstance(tb, Bottleneck) and isinstance(sb, ADLiteBottleneck):
                            decompose_bottleneck_to_adlite(tb, sb)
                            decomposed += 1
                elif isinstance(t_blk, nn.Sequential) and isinstance(s_blk, nn.Sequential):
                    if isinstance(t_blk[0], Bottleneck) and isinstance(s_blk[0], ADLiteBottleneck):
                        decompose_bottleneck_to_adlite(t_blk[0], s_blk[0])
                        decomposed += 1
    LOGGER.info(f"Analytically initialized {decomposed} ADLiteBottleneck blocks from teacher.")
    return decomposed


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
    """Scale-normalized SmoothL1 + cosine feature alignment loss."""
    s_f = s_feat.float()
    t_f = t_feat.float()
    scale = t_f.detach().std().clamp(min=0.1)
    l1 = F.smooth_l1_loss(s_f / scale, t_f / scale)
    cos = 1.0 - F.cosine_similarity(s_f, t_f, dim=1).mean()
    return l1 + 0.5 * cos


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
    """Create a pretrained `.pt` checkpoint for ADLite-YOLO26 via analytical decomposition + feature distillation."""
    dev = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    # Load official teacher (auto-downloads if needed)
    teacher_yolo = YOLO(teacher_weights)
    teacher, _ = load_checkpoint(teacher_yolo.ckpt_path or teacher_weights, device="cpu", fuse=False)
    teacher_nc = teacher.yaml["nc"]

    # Build student with teacher_nc during alignment so Detect head projections also match teacher
    student = DetectionModel(student_cfg, nc=teacher_nc, verbose=False)
    student.names = deepcopy(teacher.names)
    apply_analytical_init(teacher, student)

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
        LOGGER.info(f"Distilling on {len(dataset)} images for {epochs} epochs on {dev} (imgsz={imgsz}, batch={batch_size})")

        teacher = teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student = student.to(dev).train()

        # Construct EMA BEFORE attaching forward hooks so `ema.ema` remains completely hook-free for pickling
        ema = ModelEMA(student)

        # Register hooks on every C3k2 / C3k2_ADLite stage
        align_indices = [i for i, m in enumerate(student.model) if isinstance(m, C3k2_ADLite)]
        t_feats: dict[int, torch.Tensor] = {}
        s_feats: dict[int, torch.Tensor] = {}
        hooks = []
        for idx in align_indices:
            hooks.append(teacher.model[idx].register_forward_hook(lambda m, inp, out, k=idx: t_feats.__setitem__(k, out)))
            hooks.append(student.model[idx].register_forward_hook(lambda m, inp, out, k=idx: s_feats.__setitem__(k, out)))

        # Emphasize final neck outputs (16, 19, 22) that feed directly into Detect head
        head_inputs = set(student.model[-1].f) if isinstance(student.model[-1].f, list) else set()
        stage_weights = {k: (2.0 if k in head_inputs else 1.0) for k in align_indices}
        w_total = sum(stage_weights.values())

        # Phase 1 (first 75% epochs): train only C3k2_ADLite blocks; Phase 2 (last 25%): fine-tune mid/deep student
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

        try:
            for epoch in range(epochs):
                if epoch == phase1_epochs:
                    LOGGER.info("Unfreezing mid/deep backbone and neck (preserving early P1-P3 and Detect head)...")
                    first_adlite = min(align_indices)
                    for i, m in enumerate(student.model):
                        # Keep early P1-P3 camera-invariant layers (< first_adlite) and final Detect head frozen & eval!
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
                for step, imgs in enumerate(loader):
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
        # Keep native nc=3 head channel layout while transferring all matching backbone/neck/head weights
        csd = export_model.float().state_dict()
        matched = {k: v for k, v in csd.items() if k in target_model.state_dict() and v.shape == target_model.state_dict()[k].shape}
        target_model.load_state_dict(matched, strict=False)
        target_model.model[-1].bias_init()
        LOGGER.info(f"Adapted pretrained checkpoint head from nc={teacher_nc} to nc={nc} ({len(matched)}/{len(target_model.state_dict())} tensors).")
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
    parser.add_argument("--img-dirs", type=str, nargs="*", default=None, help="Optional image directories for alignment")
    parser.add_argument("--imgsz", type=int, default=640, help="Alignment image size (640 is fast and scale-equivariant)")
    parser.add_argument("--epochs", type=int, default=12, help="Number of feature-alignment epochs (0 = analytical only)")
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
