"""GPU compositing + film look (torch)."""
import math
import numpy as np
import torch
import torch.nn.functional as Fnn
from core import W, H

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

def to_t(a):
    return torch.from_numpy(a).to(DEV).float() / 255.0

def over(bg, layer_np):
    """bg (H,W,3) float tensor ; layer premult RGBA uint8 numpy"""
    L = to_t(layer_np)
    return bg * (1 - L[..., 3:4]) + L[..., :3]

def gblur(img, sigma):
    """img (H,W,C) -> blurred, separable gaussian via downsample for big sigmas"""
    x = img.permute(2, 0, 1)[None]
    f = 1
    while sigma / f > 12:
        f *= 2
    if f > 1:
        x = Fnn.avg_pool2d(x, f)
    s = sigma / f
    r = int(math.ceil(s * 3))
    k = torch.exp(-torch.arange(-r, r + 1, device=img.device).float() ** 2 / (2 * s * s)); k = k / k.sum()
    C = x.shape[1]
    x = Fnn.conv2d(Fnn.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = Fnn.conv2d(Fnn.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    if f > 1:
        x = Fnn.interpolate(x, size=(img.shape[0], img.shape[1]), mode='bilinear', align_corners=False)
    return x[0].permute(1, 2, 0)

def add_glow(img, glow_np, strength=1.0, sigma=18):
    if glow_np is None: return img
    G = to_t(glow_np)[..., :3]
    if float(G.max()) <= 0: return img
    b1 = gblur(G, sigma * 0.35); b2 = gblur(G, sigma)
    return img + (b1 * 0.8 + b2 * 1.4) * strength

_grain = {}
def film_look(img, t, seed=0, grain=0.035, vign=0.25, lift=0.025, bloom=0.0, flicker=0.012):
    Hh, Ww = img.shape[:2]
    key = (Hh, Ww)
    if key not in _grain:
        g = torch.Generator(device=DEV); g.manual_seed(7)
        _grain[key] = torch.randn(8, Hh // 2, Ww // 2, generator=g, device=DEV)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, Hh, device=DEV), torch.linspace(-1, 1, Ww, device=DEV), indexing='ij')
        _grain[('v',) + key] = (xx * xx * 0.8 + yy * yy)
    fi = int(t * 24) % 8
    gr = Fnn.interpolate(_grain[key][fi][None, None], size=(Hh, Ww), mode='bilinear', align_corners=False)[0, 0]
    if bloom > 0:
        img = img + gblur(torch.clamp(img - 0.75, 0), 24) * bloom
    v = _grain[('v',) + key]
    img = img * (1 - vign * v[..., None] ** 1.5)
    fl = 1 + flicker * math.sin(t * 37.0) * math.sin(t * 13.7 + 1)
    img = img * fl
    img = lift + img * (1 - lift * 1.6)
    lum = img.mean(-1, keepdim=True)
    img = img + gr[..., None] * grain * (0.35 + 0.65 * (1 - (lum - 0.5).abs() * 2).clamp(0, 1))
    return img.clamp(0, 1)

def to_u8(img):
    return (img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()

def solid(col):
    t = torch.zeros(H, W, 3, device=DEV)
    t[..., 0], t[..., 1], t[..., 2] = col[0], col[1], col[2]
    return t
