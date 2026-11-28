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
    """Initialize an `ADLiteBottleneck` analytically from a pretrained teacher `Bottleneck` via impulse + SVD."""
    with torch.no_grad():
        cv1 = fuse_conv_and_bn(deepcopy(t_bn.cv1.conv).cpu().float(), deepcopy(t_bn.cv1.bn).cpu().float())
        cv2 = fuse_conv_and_bn(deepcopy(t_bn.cv2.conv).cpu().float(), deepcopy(t_bn.cv2.bn).cpu().float())

        c = s_bn.pw2.conv.out_channels
        c_mid = s_bn.pw1.conv.out_channels
        if cv1.in_channels != c or cv2.out_channels != c:
            return

        # Compute first-order 5x5 impulse response of Teacher: Conv2(SiLU(Conv1(x))) ~ 0.5 * Conv2(Conv1(x))
        imp = torch.zeros(c, c, 9, 9)
        idx = torch.arange(c)
        imp[idx, idx, 4, 4] = 1.0
        z1 = 0.5 * F.conv2d(imp, cv1.weight, bias=None, padding=1, groups=cv1.groups)
        k5 = F.conv2d(z1, cv2.weight, bias=None, padding=1, groups=cv2.groups)[:, :, 2:7, 2:7]  # (c_out, c_in, 5, 5)

        # 1. Diagonal 5x5 spatial impulse -> center of `dw_lk` and `cd_weight`
        c_sp = s_bn.c_sp
        sp_idx = torch.arange(c_sp)
        k_diag = k5[sp_idx, sp_idx].unsqueeze(1)  # (c_sp, 1, 5, 5)

        s_bn.rep_dw.dw_lk.conv.weight.zero_()
        pad = (s_bn.rep_dw.k - 5) // 2
        if pad >= 0:
            s_bn.rep_dw.dw_lk.conv.weight[:, :, pad : pad + 5, pad : pad + 5].copy_(
                k_diag.to(s_bn.rep_dw.dw_lk.conv.weight.dtype)
            )
        s_bn.rep_dw.cd_weight.copy_((0.25 * k_diag[:, :, 1:4, 1:4]).to(s_bn.rep_dw.cd_weight.dtype))
        s_bn.rep_dw.dw_h.conv.weight.normal_(0.0, 1e-3)
        s_bn.rep_dw.dw_v.conv.weight.normal_(0.0, 1e-3)

        # 2. Rank-`c_mid` SVD of cross-channel DC matrix -> `pw1` (c -> c_mid) and `pw2` (c_mid -> c)
        m_dc = k5.sum(dim=(2, 3))  # (c_out, c_in)
        u, s_vals, vh = torch.linalg.svd(m_dc, full_matrices=False)
        r_svd = min(c_mid, c)
        s_sqrt = s_vals[:r_svd].clamp(min=1e-6).sqrt()
        w1_svd = (s_sqrt.unsqueeze(1) * vh[:r_svd, :]).unsqueeze(-1).unsqueeze(-1)  # (r_svd, c, 1, 1)
        w2_svd = (u[:, :r_svd] * s_sqrt.unsqueeze(0)).unsqueeze(-1).unsqueeze(-1)  # (c, r_svd, 1, 1)

        s1 = s_bn.pw1.conv.weight[:r_svd].std() / (w1_svd.std() + 1e-6)
        s2 = s_bn.pw2.conv.weight[:, :r_svd].std() / (w2_svd.std() + 1e-6)
        s_bn.pw1.conv.weight[:r_svd].mul_(0.2).add_((0.8 * s1 * w1_svd).to(s_bn.pw1.conv.weight.dtype))
        s_bn.pw2.conv.weight[:, :r_svd].mul_(0.2).add_((0.8 * s2 * w2_svd).to(s_bn.pw2.conv.weight.dtype))

        # 3. Initialize SCGate for smooth channel pass-through + neutral spatial foreground mask
        s_bn.gate.ch_conv.weight.zero_()
        s_bn.gate.ch_conv.weight[0, 0, s_bn.gate.ch_conv.kernel_size[0] // 2] = 2.0
        s_bn.gate.sp_conv.weight.zero_()
        s_bn.gate.sp_conv.bias.fill_(1.0)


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


def head_distill_loss(s_preds: dict, t_preds: dict) -> torch.Tensor:
    """Calibrate student classification background suppression and foreground box regression against teacher head."""
    t_one2many = t_preds["one2many"] if "one2many" in t_preds else t_preds
    s_one2many = s_preds["one2many"] if "one2many" in s_preds else s_preds

    s_scores = s_one2many["scores"].float()
    t_probs = t_one2many["scores"].float().detach().sigmoid()
    # Focal-weighted BCE suppresses background false positives while emphasizing confident teacher detections
    weight = (t_probs - s_scores.detach().sigmoid()).abs().pow(1.5) + 0.05
    cls_loss = (F.binary_cross_entropy_with_logits(s_scores, t_probs, reduction="none") * weight).mean() * 10.0

    fg_weight = t_probs.amax(dim=1, keepdim=True)  # (B, 1, A)
    box_loss = (
        F.smooth_l1_loss(s_one2many["boxes"].float(), t_one2many["boxes"].float().detach(), reduction="none")
        * fg_weight
    ).sum() / (fg_weight.sum() * 4.0 + 1e-6)
    return cls_loss + box_loss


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

        # Phase 1 (first 75% epochs): train only C3k2_ADLite blocks; Phase 2 (last 25%): fine-tune full student
        phase1_epochs = max(int(epochs * 0.75), 1)
        for i, m in enumerate(student.model):
            req = isinstance(m, C3k2_ADLite)
            for p in m.parameters():
                p.requires_grad_(req)

        optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

        try:
            for epoch in range(epochs):
                if epoch == phase1_epochs:
                    LOGGER.info("Unfreezing full student backbone/neck for end-to-end alignment...")
                    for i, m in enumerate(student.model):
                        # Keep final Detect head frozen to preserve exact COCO box/cls calibration
                        req = i < len(student.model) - 1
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
                        t_out = teacher(imgs)
                        t_raw = t_out[1] if isinstance(t_out, tuple) else t_out

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, enabled=(dev.type == "cuda")):
                        s_raw = student(imgs)
                        feat_loss = sum(normalized_feat_loss(s_feats[k], t_feats[k]) for k in align_indices) / len(
                            align_indices
                        )
                        loss = feat_loss + 0.5 * head_distill_loss(s_raw, t_raw)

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
