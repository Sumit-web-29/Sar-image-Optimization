"""
Inference script — generate optical images from SAR using a trained BBDM checkpoint.

Usage:
    python inference.py \
        --checkpoint runs/bbdm/checkpoints/best.pt \
        --sar_dir    /path/to/s1 \
        --output_dir ./results \
        --steps      200          # DDIM-style fewer steps (not implemented here; full T used)
"""

import argparse
from pathlib import Path

import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sar_image_optimization.model.bbdm import ConditionalUNet, BrownianBridgeDiffusion


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = argparse.Namespace(**ckpt["args"])

    unet = ConditionalUNet(
        in_ch      = 3,
        cond_ch    = args.sar_channels,
        base_ch    = args.base_ch,
        ch_mult    = tuple(args.ch_mult),
        num_heads  = args.num_heads,
        time_dim   = args.time_dim,
        attn_type  = args.attn_type,
    ).to(device)

    bbdm = BrownianBridgeDiffusion(
        model      = unet,
        T          = args.T,
        sigma      = args.sigma,
        image_size = args.image_size,
        device     = str(device),
    ).to(device)

    # Try EMA weights first
    state = ckpt.get("ema", ckpt["model"])
    bbdm.model.load_state_dict(state)
    bbdm.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    return bbdm, args


def preprocess_sar(path, image_size=256, sar_channels=1):
    img = Image.open(path)
    img = img.convert("L") if sar_channels == 1 else img.convert("RGB")
    tf  = transforms.Compose([
        transforms.Resize((image_size, image_size),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * sar_channels, [0.5] * sar_channels),
    ])
    return tf(img).unsqueeze(0)   # (1, C, H, W)


def denorm(t):
    return (t * 0.5 + 0.5).clamp(0, 1)


@torch.no_grad()
def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bbdm, model_args = load_model(args.checkpoint, device)

    sar_dir    = Path(args.sar_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exts  = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = sorted(f for f in sar_dir.iterdir() if f.suffix.lower() in exts)
    print(f"Found {len(files)} SAR images in {sar_dir}")

    for fpath in files:
        sar = preprocess_sar(fpath, model_args.image_size,
                              model_args.sar_channels).to(device)
        pred = bbdm.sample(sar)   # (1, 3, H, W)

        stem = fpath.stem
        # Save predicted optical
        save_image(denorm(pred), output_dir / f"{stem}_pred.png")
        # Save input SAR for visual comparison
        save_image(denorm(sar.expand(-1, 3, -1, -1)), output_dir / f"{stem}_sar.png")
        print(f"  {stem} → saved")

    print(f"\nDone. Results in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sar_dir",    required=True)
    parser.add_argument("--output_dir", default="./results")
    args = parser.parse_args()
    run_inference(args)
