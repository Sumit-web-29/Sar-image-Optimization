"""
Training script for Conditional Brownian Bridge Diffusion Model
SAR (s1) → Optical (s2), 256×256

Usage:
    python train.py --data_root /path/to/dataset --epochs 200 --batch_size 8
"""

import argparse
import os
import math
import time
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torchvision.utils import save_image

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model.bbd import ConditionalUNet, BrownianBridgeDiffusion
from data.dataset import build_dataloaders


# ─────────────────────────────────────────────
# Exponential Moving Average (EMA)
# ─────────────────────────────────────────────
class EMA:
    def __init__(self, model, decay=0.9999):
        self.model  = deepcopy(model).eval()
        self.decay  = decay

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def state_dict(self):
        return self.model.state_dict()


# ─────────────────────────────────────────────
# Simple PSNR (no extra dependency)
# ─────────────────────────────────────────────
def psnr(pred, target, max_val=2.0):
    mse = ((pred - target) ** 2).mean()
    if mse == 0:
        return float("inf")
    return 20 * math.log10(max_val) - 10 * math.log10(mse.item())


# ─────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────
@torch.no_grad()
def validate(bbdm, val_dl, device, num_batches=20):
    bbdm.eval()
    total_psnr, total_loss, count = 0.0, 0.0, 0
    for i, batch in enumerate(val_dl):
        if i >= num_batches:
            break
        sar = batch["sar"].to(device)
        opt = batch["optical"].to(device)
        loss = bbdm.p_loss(opt, sar)
        total_loss += loss.item()
        count += 1
    bbdm.train()
    return total_loss / max(count, 1)


# ─────────────────────────────────────────────
# Sample & Save Grid
# ─────────────────────────────────────────────
@torch.no_grad()
def save_samples(bbdm_ema, val_dl, device, save_dir, epoch, n=4):
    bbdm_ema.eval()
    batch = next(iter(val_dl))
    sar = batch["sar"][:n].to(device)
    opt = batch["optical"][:n].to(device)

    pred = bbdm_ema.sample(sar)   # (n, 3, 256, 256) in [-1,1]

    # denorm to [0,1]
    def denorm(x): return (x * 0.5 + 0.5).clamp(0, 1)

    grid = torch.cat([
        denorm(sar.expand(-1, 3, -1, -1)),   # SAR (shown as RGB)
        denorm(opt),                           # Ground truth
        denorm(pred),                          # Prediction
    ], dim=0)

    save_path = Path(save_dir) / f"epoch_{epoch:04d}.png"
    save_image(grid, save_path, nrow=n)
    print(f"  [Sample] Saved → {save_path}")
    bbdm_ema.train()


# ─────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Dataloaders ──
    train_dl, val_dl, test_dl = build_dataloaders(
        root        = args.data_root,
        image_size  = args.image_size,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        sar_channels= args.sar_channels,
    )

    # ── Model ──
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

    ema = EMA(bbdm.model, decay=args.ema_decay)

    total_params = sum(p.numel() for p in unet.parameters()) / 1e6
    print(f"U-Net params: {total_params:.1f}M | Attention: {args.attn_type}")

    # ── Optimizer & Scheduler ──
    optimizer = optim.AdamW(bbdm.parameters(),
                            lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ── Dirs ──
    ckpt_dir   = Path(args.output_dir) / "checkpoints"
    sample_dir = Path(args.output_dir) / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # ── Resume ──
    start_epoch = 1
    best_val    = float("inf")
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        bbdm.load_state_dict(ckpt["model"])
        ema.model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt.get("best_val", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}")

    # ── Training ──
    for epoch in range(start_epoch, args.epochs + 1):
        bbdm.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_dl):
            sar = batch["sar"].to(device)
            opt = batch["optical"].to(device)

            optimizer.zero_grad()
            with autocast(enabled=(device.type == "cuda")):
                loss = bbdm.p_loss(opt, sar)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(bbdm.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ema.update(bbdm.model)
            epoch_loss += loss.item()

            if (step + 1) % args.log_every == 0:
                avg = epoch_loss / (step + 1)
                lr  = optimizer.param_groups[0]["lr"]
                print(f"  Ep {epoch:04d} | step {step+1:04d} "
                      f"| loss {avg:.4f} | lr {lr:.2e}")

        scheduler.step()
        elapsed = time.time() - t0
        avg_loss = epoch_loss / len(train_dl)

        # ── Validation ──
        val_loss = validate(bbdm, val_dl, device)
        print(f"[Epoch {epoch:04d}/{args.epochs}] "
              f"train={avg_loss:.4f} | val={val_loss:.4f} | "
              f"time={elapsed:.1f}s")

        # ── Samples ──
        if epoch % args.sample_every == 0:
            ema_bbdm = BrownianBridgeDiffusion(
                ema.model, T=args.T, sigma=args.sigma,
                image_size=args.image_size, device=str(device)
            ).to(device)
            save_samples(ema_bbdm, val_dl, device, sample_dir, epoch)

        # ── Checkpoint ──
        is_best = val_loss < best_val
        best_val = min(val_loss, best_val)

        ckpt = {
            "epoch":     epoch,
            "model":     bbdm.state_dict(),
            "ema":       ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val":  best_val,
            "args":      vars(args),
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if is_best:
            torch.save(ckpt, ckpt_dir / "best.pt")
            print(f"  ★ New best val loss: {best_val:.4f}")

    print("Training complete.")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BBDM SAR→Optical Trainer")

    # Data
    parser.add_argument("--data_root",   type=str,   required=True)
    parser.add_argument("--image_size",  type=int,   default=256)
    parser.add_argument("--sar_channels",type=int,   default=1,
                        help="1=greyscale SAR, 3=replicate to RGB")
    parser.add_argument("--batch_size",  type=int,   default=8)
    parser.add_argument("--num_workers", type=int,   default=4)

    # Model
    parser.add_argument("--base_ch",    type=int,   default=64)
    parser.add_argument("--ch_mult",    type=int,   nargs="+", default=[1, 2, 4, 8, 8])
    parser.add_argument("--num_heads",  type=int,   default=8)
    parser.add_argument("--time_dim",   type=int,   default=256)
    parser.add_argument("--attn_type",  type=str,   default="cross",
                        choices=["cross", "self"],
                        help="cross: MH-CrossAttn (SAR conditioning), "
                             "self: MH-SelfAttn (no explicit cross-attention)")

    # Diffusion
    parser.add_argument("--T",      type=int,   default=1000)
    parser.add_argument("--sigma",  type=float, default=1.0)

    # Training
    parser.add_argument("--epochs",       type=int,   default=200)
    parser.add_argument("--lr",           type=float, default=2e-4)
    parser.add_argument("--ema_decay",    type=float, default=0.9999)
    parser.add_argument("--log_every",    type=int,   default=50)
    parser.add_argument("--sample_every", type=int,   default=10)
    parser.add_argument("--output_dir",   type=str,   default="./runs/bbdm")
    parser.add_argument("--resume",       type=str,   default=None)

    args = parser.parse_args()
    train(args)
