"""
Conditional Brownian Bridge Diffusion Model (BBDM) for SAR-to-Optical Translation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def num_groups(channels):
    """Safe GroupNorm group count: largest divisor of channels <= 32."""
    for g in [32, 16, 8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        while channels % num_heads != 0:
            num_heads //= 2
        self.num_heads = num_heads
        self.head_dim  = channels // num_heads
        self.scale     = self.head_dim ** -0.5

        g = num_groups(channels)
        self.norm_x   = nn.GroupNorm(g, channels)
        self.norm_ctx = nn.GroupNorm(g, channels)
        self.to_q     = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_k     = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_v     = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_out   = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GroupNorm(g, channels),
        )

    def forward(self, x, context):
        B, C, H, W = x.shape
        if context.shape[-2:] != x.shape[-2:]:
            context = F.interpolate(context, size=(H, W), mode='bilinear', align_corners=False)
        x_n   = self.norm_x(x)
        ctx_n = self.norm_ctx(context)
        q = self.to_q(x_n)
        k = self.to_k(ctx_n)
        v = self.to_v(ctx_n)

        def split_heads(t):
            return t.view(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out  = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.to_out(out)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        while channels % num_heads != 0:
            num_heads //= 2
        self.num_heads = num_heads
        self.head_dim  = channels // num_heads
        self.scale     = self.head_dim ** -0.5

        g = num_groups(channels)
        self.norm   = nn.GroupNorm(g, channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x, context=None):
        B, C, H, W = x.shape
        xn  = self.norm(x)
        qkv = self.to_qkv(xn).chunk(3, dim=1)
        q, k, v = [t.view(B, self.num_heads, self.head_dim, H * W)
                    .permute(0, 1, 3, 2) for t in qkv]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out  = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.to_out(out)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch * 2))
        self.block1   = nn.Sequential(
            nn.GroupNorm(num_groups(in_ch), in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(num_groups(out_ch), out_ch), nn.SiLU(),
            nn.Dropout(dropout), nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.block1(x)
        scale, shift = self.time_mlp(t_emb).chunk(2, dim=-1)
        h = h * (scale[:, :, None, None] + 1) + shift[:, :, None, None]
        h = self.block2(h)
        return h + self.shortcut(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, num_heads=8, use_attn=True, attn_type="cross"):
        super().__init__()
        self.res1 = ResBlock(in_ch,  out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        if use_attn:
            Attn = MultiHeadCrossAttention if attn_type == "cross" else MultiHeadSelfAttention
            self.attn = Attn(out_ch, num_heads)
        else:
            self.attn = None
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x, t_emb, context=None):
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        if self.attn is not None:
            ctx = context if context is not None else x
            x = self.attn(x, ctx)
        skip = x
        x    = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, num_heads=8, use_attn=True, attn_type="cross"):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1)
        self.res1 = ResBlock(in_ch + out_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        if use_attn:
            Attn = MultiHeadCrossAttention if attn_type == "cross" else MultiHeadSelfAttention
            self.attn = Attn(out_ch, num_heads)
        else:
            self.attn = None

    def forward(self, x, skip, t_emb, context=None):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        if self.attn is not None:
            ctx = context if context is not None else x
            x = self.attn(x, ctx)
        return x


class Bottleneck(nn.Module):
    def __init__(self, channels, time_dim, num_heads=8, attn_type="cross"):
        super().__init__()
        self.res1 = ResBlock(channels, channels, time_dim)
        Attn = MultiHeadCrossAttention if attn_type == "cross" else MultiHeadSelfAttention
        self.attn = Attn(channels, num_heads)
        self.res2 = ResBlock(channels, channels, time_dim)

    def forward(self, x, t_emb, context=None):
        x   = self.res1(x, t_emb)
        ctx = context if context is not None else x
        x   = self.attn(x, ctx)
        x   = self.res2(x, t_emb)
        return x


class SAREncoder(nn.Module):
    def __init__(self, in_ch=1, base_ch=64):
        super().__init__()
        self.enc = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_ch,     base_ch,   3, padding=1),           nn.SiLU()),
            nn.Sequential(nn.Conv2d(base_ch,   base_ch*2, 3, stride=2, padding=1), nn.SiLU()),
            nn.Sequential(nn.Conv2d(base_ch*2, base_ch*4, 3, stride=2, padding=1), nn.SiLU()),
            nn.Sequential(nn.Conv2d(base_ch*4, base_ch*8, 3, stride=2, padding=1), nn.SiLU()),
            nn.Sequential(nn.Conv2d(base_ch*8, base_ch*8, 3, stride=2, padding=1), nn.SiLU()),
        ])

    def forward(self, sar):
        feats, x = [], sar
        for layer in self.enc:
            x = layer(x)
            feats.append(x)
        return feats   # 5 tensors: [256,128,64,32,16] spatial


class ConditionalUNet(nn.Module):
    def __init__(self, in_ch=3, cond_ch=1, base_ch=64,
                 ch_mult=(1, 2, 4, 8, 8), num_heads=8,
                 time_dim=256, attn_type="cross"):
        super().__init__()

        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.sar_encoder = SAREncoder(cond_ch, base_ch)

        sar_chs  = [base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*8]
        channels = [base_ch * m for m in ch_mult]

        self.input_proj = nn.Conv2d(in_ch + cond_ch, channels[0], 3, padding=1)

        # Project SAR encoder features to match U-Net channel widths
        self.ctx_proj = nn.ModuleList([
            nn.Conv2d(sar_chs[i], channels[min(i, len(channels)-1)], 1)
            for i in range(5)
        ])

        self.downs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.downs.append(
                DownBlock(channels[i], channels[i+1], time_dim,
                          num_heads, use_attn=(i >= 1), attn_type=attn_type)
            )

        self.bottleneck = Bottleneck(channels[-1], time_dim, num_heads, attn_type)

        self.ups = nn.ModuleList()
        rev = list(reversed(channels))
        for i in range(len(rev) - 1):
            self.ups.append(
                UpBlock(rev[i], rev[i+1], time_dim,
                        num_heads, use_attn=(i <= len(rev)-3), attn_type=attn_type)
            )

        self.out = nn.Sequential(
            nn.GroupNorm(num_groups(channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], in_ch, 3, padding=1),
        )

    def forward(self, x_t, t, sar):
        t_emb = self.time_emb(t)

        sar_feats = self.sar_encoder(sar)
        ctx_feats = [self.ctx_proj[i](sar_feats[i]) for i in range(5)]

        x = self.input_proj(torch.cat([x_t, sar], dim=1))

        skips = []
        for i, down in enumerate(self.downs):
            ctx = ctx_feats[i + 1] if (i + 1) < len(ctx_feats) else None
            x, skip = down(x, t_emb, ctx)
            skips.append(skip)

        x = self.bottleneck(x, t_emb, ctx_feats[-1])

        for i, up in enumerate(self.ups):
            skip    = skips[-(i + 1)]
            ctx_idx = len(self.downs) - 1 - i
            ctx     = ctx_feats[ctx_idx] if ctx_idx >= 0 else None
            x = up(x, skip, t_emb, ctx)

        return self.out(x)


class BrownianBridgeDiffusion(nn.Module):
    def __init__(self, model: ConditionalUNet, T=1000, sigma=1.0,
                 image_size=256, device="cuda"):
        super().__init__()
        self.model      = model
        self.T          = T
        self.sigma      = sigma
        self.image_size = image_size
        self.device     = device

        t_grid = torch.arange(1, T + 1, dtype=torch.float32) / T
        self.register_buffer("t_grid",  t_grid)
        var = t_grid * (1 - t_grid) * sigma ** 2
        self.register_buffer("var",     var)
        self.register_buffer("std",     var.sqrt())
        self.register_buffer("mean_x0", 1 - t_grid)
        self.register_buffer("mean_xT", t_grid)

    def q_sample(self, x0, xT, t_idx):
        mean  = self.mean_x0[t_idx, None, None, None] * x0 \
              + self.mean_xT[t_idx, None, None, None] * xT
        noise = torch.randn_like(x0)
        return mean + self.std[t_idx, None, None, None] * noise, noise

    def p_loss(self, x0, sar):
        B  = x0.size(0)
        xT = sar.expand_as(x0).clone()
        t_idx = torch.randint(0, self.T, (B,), device=x0.device)
        x_t, noise = self.q_sample(x0, xT, t_idx)
        t_norm = (t_idx.float() + 1) / self.T
        return F.mse_loss(self.model(x_t, t_norm, sar), noise)

    @torch.no_grad()
    def sample(self, sar, clip_denoised=True):
        B, _, H, W = sar.shape
        xT = sar.expand(B, 3, H, W).clone()
        x  = xT + self.sigma * torch.randn_like(xT)

        for i in reversed(range(self.T)):
            t_idx      = torch.full((B,), i, device=sar.device, dtype=torch.long)
            t_norm     = (t_idx.float() + 1) / self.T
            pred_noise = self.model(x, t_norm, sar)

            x0_hat = (x - self.mean_xT[i] * xT - self.std[i] * pred_noise) \
                     / self.mean_x0[i].clamp(min=1e-4)
            if clip_denoised:
                x0_hat = x0_hat.clamp(-1, 1)

            if i > 0:
                j = i - 1
                x = self.mean_x0[j] * x0_hat + self.mean_xT[j] * xT
                x = x + (self.std[j]**2 / self.std[i].clamp(min=1e-8)).sqrt() \
                      * torch.randn_like(x)
            else:
                x = x0_hat
        return x


if __name__ == "__main__":
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    unet    = ConditionalUNet(in_ch=3, cond_ch=1, base_ch=64,
                              ch_mult=(1,2,4,8,8), num_heads=8,
                              time_dim=256, attn_type="cross").to(device)
    bbdm    = BrownianBridgeDiffusion(unet, T=1000, sigma=1.0).to(device)
    sar     = torch.randn(2, 1, 256, 256).to(device)
    optical = torch.randn(2, 3, 256, 256).to(device)
    loss    = bbdm.p_loss(optical, sar)
    print(f"Loss : {loss.item():.4f}")
    print(f"Sample shape : {bbdm.sample(sar[:1]).shape}")
    print(f"Params: {sum(p.numel() for p in unet.parameters())/1e6:.1f}M")
