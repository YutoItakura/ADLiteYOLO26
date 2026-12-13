# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Monkey patches to update/extend functionality of existing functions."""

from __future__ import annotations

import time
from contextlib import contextmanager
from copy import copy
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

# OpenCV Multilanguage-friendly functions ------------------------------------------------------------------------------
_imshow = cv2.imshow  # copy to avoid recursion errors
PIL_FALLBACK_SUFFIXES = (".avif", ".heic", ".heif")  # formats needing the lazy-PIL decode fallback


_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})


def _jpeg_shape(data: memoryview) -> tuple[int, int] | None:
    """Return raw stored `(height, width)` from a JPEG SOF header without decoding pixels, or None if unavailable."""
    n = len(data)
    if n < 12 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i = 2
    while i + 8 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            return None
        m = data[i]
        if m in {0xD9, 0xDA}:  # EOI or SOS (SOF always precedes SOS)
            return None
        if m == 0x01 or 0xD0 <= m <= 0xD8:  # standalone marker without length payload
            i += 1
            continue
        if i + 2 >= n:
            return None
        seg_len = (data[i + 1] << 8) | data[i + 2]
        if seg_len < 2:
            return None
        if m in _JPEG_SOF_MARKERS and i + 7 < n:
            h = (data[i + 4] << 8) | data[i + 5]
            w = (data[i + 6] << 8) | data[i + 7]
            return (h, w) if h > 0 and w > 0 else None
        i += 1 + seg_len
    return None


def _jpeg_exif_orientation(data: memoryview) -> int:
    """Return EXIF Orientation tag (1..8) from a JPEG APP1 segment without decoding pixels, or 1 if absent."""
    n = len(data)
    if n < 12 or data[0] != 0xFF or data[1] != 0xD8:
        return 1
    i = 2
    while i + 4 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            return 1
        m = data[i]
        if m in {0xD9, 0xDA}:
            return 1
        if m == 0x01 or 0xD0 <= m <= 0xD8:
            i += 1
            continue
        if i + 2 >= n:
            return 1
        seg_len = (data[i + 1] << 8) | data[i + 2]
        if seg_len < 2:
            return 1
        if m == 0xE1 and i + 17 < n and bytes(data[i + 3 : i + 9]) == b"Exif\x00\x00":
            tiff = i + 9
            end = min(n, i + 1 + seg_len)
            bo = bytes(data[tiff : tiff + 2])
            if bo not in {b"II", b"MM"} or tiff + 8 > end:
                return 1
            order = "little" if bo == b"II" else "big"
            ifd_off = int.from_bytes(data[tiff + 4 : tiff + 8], order)
            pos = tiff + ifd_off
            if pos + 2 > end:
                return 1
            num_entries = int.from_bytes(data[pos : pos + 2], order)
            pos += 2
            for _ in range(num_entries):
                if pos + 12 > end:
                    break
                if int.from_bytes(data[pos : pos + 2], order) == 0x0112:  # Orientation tag
                    val = int.from_bytes(data[pos + 8 : pos + 10], order)
                    return val if 1 <= val <= 8 else 1
                pos += 12
            return 1
        i += 1 + seg_len
    return 1


def _apply_exif_orient_chw(t: torch.Tensor, orient: int) -> torch.Tensor:
    """Apply EXIF orientation (1..8) to a `(C, H, W)` tensor on its current device."""
    if orient == 2:
        return t.flip(2)
    if orient == 3:
        return t.flip((1, 2))
    if orient == 4:
        return t.flip(1)
    if orient == 5:
        return t.transpose(1, 2)
    if orient == 6:
        return torch.rot90(t, -1, (1, 2))
    if orient == 7:
        return torch.rot90(t, 1, (1, 2)).flip(1)
    if orient == 8:
        return torch.rot90(t, 1, (1, 2))
    return t


def decode_gpu_letterbox(
    filename: str | Path,
    target_hw: tuple[int, int],
    pad_ltrb: tuple[int, int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    padding_value: int = 114,
) -> torch.Tensor:
    """Decode, EXIF-orient, antialiased-resize, letterbox-pad, and normalize an image on CUDA GPU with CPU fallback."""
    import torch.nn.functional as F

    filename = str(filename)
    left, right, top, bottom = pad_ltrb
    if filename.lower().endswith((".jpg", ".jpeg")) and device.type == "cuda":
        try:
            from torchvision.io import ImageReadMode, decode_jpeg

            raw = np.fromfile(filename, np.uint8)
            if raw.size >= 12 and raw[0] == 0xFF and raw[1] == 0xD8:
                orient = _jpeg_exif_orientation(memoryview(raw))
                img = decode_jpeg(torch.from_numpy(raw), mode=ImageReadMode.RGB, device=device)  # (3, H, W) uint8
                if orient != 1:
                    img = _apply_exif_orient_chw(img, orient)
                img = img.unsqueeze(0).float()
                if img.shape[2:] != target_hw:
                    img = F.interpolate(img, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
                if left or right or top or bottom:
                    img = F.pad(img, (left, right, top, bottom), value=float(padding_value))
                return img.squeeze(0).to(dtype).mul_(1.0 / 255.0)
        except Exception:
            pass

    # Seamless CPU fallback for non-JPEG (PNG/WebP/HEIC) or JPEGs unsupported by nvJPEG
    im = imread(filename, flags=cv2.IMREAD_COLOR, max_size=max(target_hw))
    if im is None:
        raise FileNotFoundError(f"Image Not Found {filename}")
    if im.shape[:2] != target_hw:
        im = cv2.resize(im, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    if left or right or top or bottom:
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(padding_value,) * 3)
    t = torch.from_numpy(im).to(device, non_blocking=device.type == "cuda")
    t = t.permute(2, 0, 1).contiguous().flip(0)
    return t.to(dtype).mul_(1.0 / 255.0)


def imread(
    filename: str | Path,
    flags: int = cv2.IMREAD_COLOR,
    max_size: int | None = None,
    return_orig_shape: bool = False,
) -> np.ndarray | None | tuple[np.ndarray | None, tuple[int, int] | None]:
    """Read an image from a file with multilanguage filename support and optional JPEG DCT reduced decoding.

    Args:
        filename (str | Path): Path to the file to read.
        flags (int, optional): Flag that can take values of cv2.IMREAD_*. Controls how the image is read.
        max_size (int, optional): Target maximum spatial size; enables 1/2, 1/4, or 1/8 DCT decoding for large JPEGs.
        return_orig_shape (bool, optional): Whether to also return the true upright `(height, width)` before reduction.

    Returns:
        (np.ndarray | None | tuple): The read image array (or None), paired with `orig_shape` if `return_orig_shape`.

    Examples:
        >>> img = imread("path/to/image.jpg")
        >>> img = imread("path/to/image.jpg", cv2.IMREAD_GRAYSCALE)

    Notes:
        - Images are returned upright, with EXIF orientation applied, for every format and flag, so labels and
          predictions share the frame viewers display.
        - Only cv2.IMREAD_UNCHANGED stacks the same-size pages of a multi-page grayscale TIFF as channels and keeps
          every band of a color TIFF, such as alpha or near-infrared. Other flags, and TIFFs with mixed page sizes such
          as Cloud Optimized GeoTIFFs, return the first page, so scanned documents read as one page.
        - 16-bit images keep their high byte as 8-bit, unless flags explicitly include cv2.IMREAD_ANYDEPTH.
          cv2.IMREAD_UNCHANGED preserves channels but still converts 16-bit images to 8-bit.
    """
    filename = str(filename)
    try:
        file_bytes = np.fromfile(filename, np.uint8)
    except (FileNotFoundError, OSError):
        return (None, None) if return_orig_shape else None
    if not file_bytes.size:  # empty file, cv2 decoders assert on an empty buffer
        return (None, None) if return_orig_shape else None
    im = None
    orig_shape = None
    if flags != cv2.IMREAD_GRAYSCALE and filename.lower().endswith((".tiff", ".tif")):
        success, frames = cv2.imdecodemulti(file_bytes, cv2.IMREAD_UNCHANGED)
        stack = flags == cv2.IMREAD_UNCHANGED and len(frames) > 1 and all(f.shape == frames[0].shape for f in frames)
        if success and (frames[0].ndim == 3 or stack):
            im = frames[0] if frames[0].ndim == 3 else np.stack(frames, axis=2)  # color pages keep the first page
            im = im if flags == cv2.IMREAD_UNCHANGED else im[..., :3]  # BGR, alpha dropped
    if im is None and filename.lower().endswith(PIL_FALLBACK_SUFFIXES):
        im = _imread_pil(filename, flags)  # EXIF-aware
    if im is None and max_size and max_size > 0 and flags == cv2.IMREAD_COLOR:
        view = memoryview(file_bytes)
        if raw_hw := _jpeg_shape(view):
            ratio = max(raw_hw) / max_size
            dec_flag, scale = (
                (cv2.IMREAD_REDUCED_COLOR_8, 8)
                if ratio >= 8
                else (cv2.IMREAD_REDUCED_COLOR_4, 4)
                if ratio >= 4
                else (cv2.IMREAD_REDUCED_COLOR_2, 2)
                if ratio >= 2
                else (flags, 1)
            )
            if scale > 1:
                im = cv2.imdecode(file_bytes, dec_flag)
                if im is not None:
                    h0, w0 = raw_hw
                    hr, wr = im.shape[:2]
                    if h0 == w0:
                        orig_shape = (h0, w0)
                    elif hr != wr:
                        orig_shape = (min(h0, w0), max(h0, w0)) if hr < wr else (max(h0, w0), min(h0, w0))
                    else:
                        try:
                            with _image_open(BytesIO(view)) as pil_im:
                                rot = pil_im.getexif().get(274, 1) in {5, 6, 7, 8}
                        except Exception:
                            rot = False
                        orig_shape = (w0, h0) if rot else (h0, w0)
    if im is None:
        # cv2 leaves an image as stored with IMREAD_UNCHANGED, and a WebP with any flag before 5.0
        stored = flags == cv2.IMREAD_UNCHANGED or bytes(file_bytes[8:12]) == b"WEBP"
        im = cv2.imdecode(file_bytes, flags | cv2.IMREAD_IGNORE_ORIENTATION if stored else flags)
        if stored and im is not None:
            im = _exif_transpose(im, memoryview(file_bytes))
    if im is not None and im.dtype == np.uint16 and (flags == cv2.IMREAD_UNCHANGED or not flags & cv2.IMREAD_ANYDEPTH):
        im = (im >> 8).astype(np.uint8)
    out = im[..., None] if im is not None and im.ndim == 2 else im  # Always ensure 3 dimensions
    if return_orig_shape:
        return out, (orig_shape or (out.shape[:2] if out is not None else None))
    return out


# PIL patches ---------------------------------------------------------------------------------------------------------
_image_open = Image.open  # copy to avoid recursion errors
_pil_plugins_registered = False


def image_open(filename, *args, **kwargs):
    """Open an image with PIL, lazily registering the HEIF plugin the first time Pillow cannot identify a file.

    This monkey-patches PIL.Image.open to add HEIC/HEIF support via pi-heif (lightweight, decode-only), avoiding the
    ~800ms startup cost of importing the package unless actually needed. Only `PIL.UnidentifiedImageError` triggers the
    plugin install and retry; other errors, such as a missing or unreadable file, are raised unchanged. AVIF is decoded
    natively by Pillow 11.3+ wheels and does not require a plugin.

    Args:
        filename (str | Path | IO[bytes]): Path to the image file or a binary file object.
        *args (Any): Additional positional arguments passed to PIL.Image.open.
        **kwargs (Any): Additional keyword arguments passed to PIL.Image.open.

    Returns:
        (PIL.Image.Image): The opened PIL image.
    """
    global _pil_plugins_registered
    if _pil_plugins_registered:
        return _image_open(filename, *args, **kwargs)
    try:
        return _image_open(filename, *args, **kwargs)
    except Image.UnidentifiedImageError:
        from ultralytics.utils.checks import check_requirements

        check_requirements("pi-heif")
        from pi_heif import register_heif_opener

        register_heif_opener()
        _pil_plugins_registered = True
        return _image_open(filename, *args, **kwargs)


Image.open = image_open  # apply patch


def _imread_pil(filename: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image using PIL as fallback for formats not supported by OpenCV.

    Args:
        filename (str): Path to the file to read.
        flags (int, optional): OpenCV imread flags (used to determine grayscale conversion).

    Returns:
        (np.ndarray | None): The read image array in BGR format, or None if reading fails.
    """
    try:
        with ImageOps.exif_transpose(Image.open(filename)) as img:  # upright, like cv2 JPEG decodes
            if flags == cv2.IMREAD_GRAYSCALE:
                return np.asarray(img.convert("L"))
            return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _exif_transpose(im: np.ndarray, data: memoryview) -> np.ndarray:
    """Return a decoded image upright by applying the EXIF orientation of its encoded bytes, as cv2 color reads do."""
    if data[:4] == b"\x89PNG":  # Pillow decodes a whole PNG to look for a late eXIf chunk, so walk its chunks first
        i = 8
        while i + 8 <= len(data) and data[i + 4 : i + 8] != b"eXIf":
            i += 12 + int.from_bytes(data[i : i + 4], "big")
        if i + 8 > len(data):
            return im
    elif data[:2] != b"\xff\xd8" and data[8:12] != b"WEBP":  # not JPEG or WebP: cv2 orients a TIFF itself
        return im
    try:
        with _image_open(BytesIO(data)) as img:
            orientation = img.getexif().get(274, 1)
    except Exception:
        return im
    if orientation in {5, 6, 7, 8}:  # transposed, then flipped as below
        im = im.swapaxes(0, 1)
    if orientation in {2, 3, 6, 7}:
        im = im[:, ::-1]
    if orientation in {3, 4, 7, 8}:
        im = im[::-1]
    return np.ascontiguousarray(im)


def imread_unicode(filename: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image with multilanguage filename support, preserving native cv2.imread behavior.

    This is intended as a Windows monkey-patch for cv2.imread. Decoding from bytes also reads EXIF-rotated TIFFs, which
    file-based cv2.imread returns as None on OpenCV >= 4.12. Unlike `imread`, it does not expand grayscale dimensions or
    handle TIFF/AVIF/HEIC fallback.

    Args:
        filename (str | Path): Path to the file to read.
        flags (int, optional): Flag that can take values of cv2.IMREAD_*.

    Returns:
        (np.ndarray | None): The read image array, or None if reading fails.
    """
    try:
        file_bytes = np.fromfile(filename, np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if not file_bytes.size:  # empty file, cv2 decoders assert on an empty buffer
        return None
    return cv2.imdecode(file_bytes, flags)


def imwrite(filename: str | Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """Write an image to a file with multilanguage filename support.

    Args:
        filename (str | Path): Path to the file to write.
        img (np.ndarray): Image to write.
        params (list[int], optional): Additional parameters for image encoding.

    Returns:
        (bool): True if the file was written successfully, False otherwise.

    Examples:
        >>> import numpy as np
        >>> img = np.zeros((100, 100, 3), dtype=np.uint8)  # Create a black image
        >>> success = imwrite("output.jpg", img)  # Write image to file
        >>> print(success)
        True
    """
    try:
        cv2.imencode(Path(filename).suffix, img, params)[1].tofile(filename)
        return True
    except Exception:
        return False


def imshow(winname: str, mat: np.ndarray) -> None:
    """Display an image in the specified window with multilanguage window name support.

    This function is a wrapper around OpenCV's imshow function that displays an image in a named window. It handles
    multilanguage window names by encoding them properly for OpenCV compatibility.

    Args:
        winname (str): Name of the window where the image will be displayed. If a window with this name already exists,
            the image will be displayed in that window.
        mat (np.ndarray): Image to be shown. Should be a valid numpy array representing an image.

    Examples:
        >>> import numpy as np
        >>> img = np.zeros((300, 300, 3), dtype=np.uint8)  # Create a black image
        >>> img[:100, :100] = [255, 0, 0]  # Add a blue square
        >>> imshow("Example Window", img)  # Display the image
    """
    _imshow(winname.encode("unicode_escape").decode(), mat)


# PyTorch functions ----------------------------------------------------------------------------------------------------
_torch_save = torch.save


def torch_load(*args, **kwargs):
    """Load a PyTorch object with `weights_only=False` by default so full checkpoints can be unpickled.

    This function wraps torch.load and adds the 'weights_only' argument for PyTorch 1.13.0+.

    Args:
        *args (Any): Variable length argument list to pass to torch.load.
        **kwargs (Any): Arbitrary keyword arguments to pass to torch.load.

    Returns:
        (Any): The loaded PyTorch object.

    Notes:
        For PyTorch versions 1.13 and above, this function automatically sets `weights_only=False` if the argument is
        not provided, since PyTorch 2.6+ defaults to `weights_only=True`, which rejects full model checkpoints, and
        PyTorch 2.4-2.5 emit a FutureWarning when the argument is omitted.
    """
    from ultralytics.utils.torch_utils import TORCH_1_13

    if TORCH_1_13:
        kwargs.setdefault("weights_only", False)
    else:
        kwargs.pop("weights_only", None)

    return torch.load(*args, **kwargs)


def torch_save(*args, **kwargs):
    """Save PyTorch objects with retry mechanism for robustness.

    This function wraps torch.save with 3 retries and exponential backoff in case of save failures, which can occur due
    to device flushing delays or antivirus scanning.

    Args:
        *args (Any): Positional arguments to pass to torch.save.
        **kwargs (Any): Keyword arguments to pass to torch.save.

    Examples:
        >>> model = torch.nn.Linear(10, 1)
        >>> torch_save(model.state_dict(), "model.pt")
    """
    for i in range(4):  # 3 retries
        try:
            return _torch_save(*args, **kwargs)
        except RuntimeError:  # Unable to save, possibly waiting for device to flush or antivirus scan
            if i == 3:
                raise
            time.sleep((2**i) / 2)  # Exponential backoff: 0.5s, 1.0s, 2.0s


@contextmanager
def arange_patch(dynamic: bool = False, quantize: int | str | None = None, fmt: str = ""):
    """Workaround for ONNX torch.arange incompatibility with FP16.

    Patches torch.arange only for dynamic FP16 ONNX exports, see https://github.com/pytorch/pytorch/issues/148041.

    Args:
        dynamic (bool): Whether the export uses dynamic input shapes.
        quantize (int | str | None): Export precision; the patch applies only when 16 (FP16).
        fmt (str): Export format; the patch applies only for 'onnx'.
    """
    if dynamic and quantize == 16 and fmt == "onnx":
        func = torch.arange

        def arange(*args, dtype=None, **kwargs):
            """Wrap torch.arange to cast dtype after creation instead of passing it directly."""
            return func(*args, **kwargs).to(dtype)  # cast to dtype instead of passing dtype

        torch.arange = arange  # patch
        try:
            yield
        finally:
            torch.arange = func  # unpatch
    else:
        yield


@contextmanager
def onnx_export_patch():
    """Workaround for ONNX export issues in PyTorch 2.9+ with Dynamo enabled."""
    from ultralytics.utils.torch_utils import TORCH_2_9

    if TORCH_2_9:
        func = torch.onnx.export

        def torch_export(*args, **kwargs):
            """Export model to ONNX format with Dynamo disabled for compatibility."""
            return func(*args, **kwargs, dynamo=False)

        torch.onnx.export = torch_export  # patch
        try:
            yield
        finally:
            torch.onnx.export = func  # unpatch
    else:
        yield


@contextmanager
def override_configs(args, overrides: dict[str, Any] | None = None):
    """Context manager to temporarily override configurations in args.

    Args:
        args (IterableSimpleNamespace): Original configuration arguments.
        overrides (dict[str, Any] | None): Dictionary of overrides to apply.

    Yields:
        (IterableSimpleNamespace): Configuration arguments with overrides applied.
    """
    if overrides:
        original_args = copy(args)
        for key, value in overrides.items():
            setattr(args, key, value)
        try:
            yield args
        finally:
            args.__dict__.update(original_args.__dict__)
    else:
        yield args
