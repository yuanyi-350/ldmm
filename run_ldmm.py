"""
Application layer for LDMM (ldmm.py).

Examples:
  python run_ldmm.py --input ./Set12 --task down8 --output ./out --patch-size 20 --max-iter 10
  python run_ldmm.py --input ./Set12 --task denoise_sigma100 --output ./out
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ldmm import LDMM


def collect_images(input_path: Path) -> List[Path]:
    IMG_EXTS = {".png", ".jpg", ".jpeg"}
    if input_path.is_file():
        if input_path.suffix.lower() not in IMG_EXTS:
            raise ValueError(f"Unsupported image file: {input_path}")
        return [input_path]

    if input_path.is_dir():
        files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        files.sort()
        return files

    raise FileNotFoundError(f"Input path not found: {input_path}")


def load_image_as_tensor(path: Path, device: torch.device) -> Tuple[torch.Tensor, str]:
    """
    Returns:
      tensor: (1, C, H, W), float32, range [0,255]
      mode: PIL mode ("L" or "RGB")
    """
    img = Image.open(path)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")

    mode = img.mode
    arr = np.array(img).astype(np.float32)

    if arr.ndim == 2:  # grayscale
        tensor = torch.from_numpy(arr)[None, None, :, :]  # (1,1,H,W)
    else:  # RGB
        tensor = torch.from_numpy(arr).permute(2, 0, 1)[None, :, :, :]  # (1,3,H,W)

    return tensor.to(device), mode


def save_tensor_as_image(t: torch.Tensor, path: Path, mode_hint: str) -> None:
    """
    Input tensor: (1,C,H,W) or (C,H,W), float, expected in [0,255]
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if t.ndim == 4:
        t = t[0]
    t = t.detach().cpu().clamp(0, 255).round().to(torch.uint8)

    if t.shape[0] == 1:
        arr = t[0].numpy()
        img = Image.fromarray(arr, mode="L")
    elif t.shape[0] == 3:
        arr = t.permute(1, 2, 0).numpy()
        img = Image.fromarray(arr, mode="RGB")
    else:
        arr = t[0].numpy()
        img = Image.fromarray(arr, mode="L")

    img.save(path)


def task_down8(x: torch.Tensor) -> torch.Tensor:
    """
    Downsample by 8, then upsample back to original size.
    """
    _, _, H, W = x.shape
    h2 = max(1, H // 8)
    w2 = max(1, W // 8)

    low = F.interpolate(x, size=(h2, w2), mode="area")
    up = F.interpolate(low, size=(H, W), mode="nearest")
    return up


def task_denoise_sigma100(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """
    Add Gaussian noise sigma=100 on [0,255] scale.
    """
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    noise = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * 100.0
    return (x + noise).clamp(0, 255)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LDMM application runner")
    parser.add_argument("--input", type=str, required=True, help="Input image file or directory")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["subsample10", "down8", "denoise_sigma100"],
        help="Degradation task"
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # LDMM hyper-parameters (match your core interface)
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument("--mu-bar", type=float, default=0.5)
    parser.add_argument("--lambda-reg", type=float, default=0.2)
    parser.add_argument("--max-iter", type=int, default=5)
    parser.add_argument("--k-neighbors", type=int, default=50)

    # Runtime
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_root = Path(args.output)
    noisy_dir = out_root / f"{args.task}_noisy"
    restored_dir = out_root / f"{args.task}_restored"
    noisy_dir.mkdir(parents=True, exist_ok=True)
    restored_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    files = collect_images(in_path)

    if not files:
        raise FileNotFoundError(f"[WARN] No images found under: {in_path}")

    print(f"[INFO] Found {len(files)} image(s).")
    print(f"[INFO] Task = {args.task}")
    print(f"[INFO] Device = {device}")

    ldmm = LDMM(
        patch_size=args.patch_size,
        mu_bar=args.mu_bar,
        lambda_reg=args.lambda_reg,
        max_iter=args.max_iter,
        k_neighbors=args.k_neighbors,
    )

    for idx, img_path in enumerate(files, start=1):
        print(f"\n[{idx}/{len(files)}] Processing: {img_path}")

        x, mode = load_image_as_tensor(img_path, device=device)  # (1,C,H,W), [0,255]

        if args.task == "down8":
            y= task_down8(x)
        elif args.task == "denoise_sigma100":
            y = task_denoise_sigma100(x, seed=args.seed)
        else:
            raise ValueError(f"Unknown task: {args.task}")

        with torch.no_grad():
            restored = ldmm.run(y)

        # Save files (preserve relative structure if input is a directory)
        if in_path.is_dir():
            rel = img_path.relative_to(in_path)
        else:
            rel = img_path.name
            rel = Path(rel)

        noisy_path = noisy_dir / rel
        restored_path = restored_dir / rel
        noisy_path.parent.mkdir(parents=True, exist_ok=True)
        restored_path.parent.mkdir(parents=True, exist_ok=True)

        save_tensor_as_image(y, noisy_path, mode)
        save_tensor_as_image(restored, restored_path, mode)

        print(f"  Saved noisy   -> {noisy_path}")
        print(f"  Saved restored-> {restored_path}")

    print("\n[INFO] Done.")


