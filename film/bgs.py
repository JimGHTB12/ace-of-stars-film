"""Op-art backgrounds as per-pixel GPU functions (torch), supersampled."""
import math
import torch
import torch.nn.functional as Fnn
from core import W, H, PAL
from post import DEV

def col(name):
    c = PAL[name] if isinstance(name, str) else name
    return torch.tensor(c[:3], device=DEV).float()

_grids = {}
def grid(ss=2):
    if ss not in _grids:
        ys = (torch.arange(H * ss, device=DEV).float() + 0.5) / ss
        xs = (torch.arange(W * ss, device=DEV).float() + 0.5) / ss
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        _grids[ss] = (xx, yy)
    return _grids[ss]

def down(img, ss):
    if ss == 1: return img
    x = img.permute(2, 0, 1)[None]
    return Fnn.avg_pool2d(x, ss)[0].permute(1, 2, 0)

def mix(a, b, m):
    return a * (1 - m[..., None]) + b * m[..., None]

def paint_noise(xx, yy, scale=300.0, seed=0.0):
    """cheap low-freq mottling for 'painted cel background' feel"""
    return (torch.sin(xx / scale * 1.7 + seed) * torch.sin(yy / scale * 2.3 + seed * 1.3) +
            0.5 * torch.sin((xx + yy) / scale * 3.1 + seed * 2.1)) * 0.5

# ------------------------------------------------------------------ floors
def checker_floor(t, horizon=420.0, cam_h=1.0, f=900.0, sq=1.0, cx=960.0, z_off=0.0, x_off=0.0,
                  reveal=None, ss=2, sky='ink', c1='ivory', c2='ink', yaw=0.0, roll=0.0, warp=0.0, tint=None, view=None):
    """Perspective checkerboard. reveal=(wx, wz, radius) shows floor only inside radius (world units)."""
    xx, yy = grid(ss)
    if view is not None:
        xx = (xx - 960) / view[2] + view[0]; yy = (yy - 540) / view[2] + view[1]
    if roll:
        cr, sr = math.cos(roll), math.sin(roll)
        dx, dy = xx - cx, yy - 540
        xx2 = cx + dx * cr - dy * sr; yy2 = 540 + dx * sr + dy * cr
    else:
        xx2, yy2 = xx, yy
    dy = yy2 - horizon
    below = dy > 0.5
    z = cam_h * f / dy.clamp(min=0.5)
    xw = (xx2 - cx) * z / f
    if yaw:
        cyw, syw = math.cos(yaw), math.sin(yaw)
        xw, z = xw * cyw - z * syw, xw * syw + z * cyw
    xw = xw + x_off
    zw = z + z_off
    if warp:
        xw = xw + warp * torch.sin(zw * 0.8 + t * 3)
    chk = ((torch.floor(xw / sq) + torch.floor(zw / sq)) % 2)
    # anti-alias far away by fading to grey
    fade = (z / (40 * sq)).clamp(0, 1) ** 1.5
    A, B = col(c1), col(c2)
    base = mix(A[None, None].expand(*xx.shape, 3), B[None, None].expand(*xx.shape, 3), chk)
    base = mix(base, ((A + B) / 2)[None, None].expand(*xx.shape, 3), fade)
    if tint is not None:
        base = base * col(tint)
    skyc = col(sky)[None, None].expand(*xx.shape, 3)
    m = below.float()
    if reveal is not None:
        rx, rz, R = reveal
        d = torch.sqrt((xw - rx) ** 2 + (zw - rz) ** 2)
        m = m * (d < R).float()
        # bright rim at the unfolding edge
        rim = ((d > R - 0.25 * sq) & (d < R)).float() * m
        base = mix(base, col('gold')[None, None].expand(*xx.shape, 3), rim)
    out = mix(skyc, base, m)
    return down(out, ss)

def topdown_checker(t, scale=200.0, cx=960, cy=540, rot=0.0, ss=2, c1='ivory', c2='ink', persp=0.0):
    xx, yy = grid(ss)
    dx, dy = xx - cx, yy - cy
    if persp:
        k = 1.0 + persp * dy / 540
        dx = dx / k; dy = dy / k
    cr, sr = math.cos(rot), math.sin(rot)
    u = (dx * cr - dy * sr) / scale; v = (dx * sr + dy * cr) / scale
    chk = (torch.floor(u) + torch.floor(v)) % 2
    A, B = col(c1), col(c2)
    out = mix(A[None, None].expand(*xx.shape, 3), B[None, None].expand(*xx.shape, 3), chk)
    return down(out, ss)

# ------------------------------------------------------------------ tunnels
def square_tunnel(t, zoom=0.0, twist=0.0, cx=960, cy=540, ss=2, bands=7.0, aspect=1.0, c1='ivory', c2='back', c3='star',
                  pulse=0.0):
    """infinite zoom into concentric squares (the card-back motif). zoom increases -> fly inward."""
    xx, yy = grid(ss)
    dx, dy = (xx - cx), (yy - cy)
    r = torch.sqrt(dx * dx + dy * dy) + 1e-3
    lg = torch.log(r)
    ang = twist * (lg - 6.0)
    ca, sa = torch.cos(ang), torch.sin(ang)
    u = dx * ca - dy * sa; v = dx * sa + dy * ca
    d = torch.maximum(u.abs() / aspect, v.abs()) + 1e-3
    k = torch.log(d) * bands / math.log(2.0) + zoom
    band = torch.floor(k) % 2
    third = (torch.floor(k) % 7 == 0).float()
    A, B, C = col(c1), col(c2), col(c3)
    out = mix(A[None, None].expand(*xx.shape, 3), B[None, None].expand(*xx.shape, 3), band)
    out = mix(out, C[None, None].expand(*xx.shape, 3), third * band)
    # center darkness (infinite depth)
    depth = (d / 60).clamp(0, 1)
    out = out * depth[..., None] ** 0.6
    return down(out, ss)

def spiral_stair(t, rot=0.0, cx=960, cy=540, ss=2, R=1400.0):
    """top-down view of a spiral staircase: radial step lines, striped rails, dark core."""
    xx, yy = grid(ss)
    dx, dy = xx - cx, yy - cy
    r = torch.sqrt(dx * dx + dy * dy) + 1e-3
    a = torch.atan2(dy, dx) + rot
    lr = torch.log(r)
    # spiral coordinate: steps follow a log-spiral
    s = a / (2 * math.pi) * 1.0 + lr * 1.2
    steps = (torch.frac(a * 64 / (2 * math.pi) + lr * 9.0) < 0.1).float()
    ring = torch.frac(s)
    rail = ((ring > 0.86) & (ring < 0.98)).float()
    rail_chk = (torch.floor(a * 48 / (2 * math.pi) + lr * 0) % 2)
    base = col('paper')[None, None].expand(*xx.shape, 3).clone()
    base = mix(base, col('ink')[None, None].expand(*xx.shape, 3), steps * 0.85)
    railc = mix(col('ink')[None, None].expand(*xx.shape, 3), col('ivory')[None, None].expand(*xx.shape, 3), rail_chk)
    base = mix(base, railc, rail)
    # shading toward the core
    depth = (r / 220).clamp(0, 1)
    base = base * (0.15 + 0.85 * depth[..., None] ** 0.7)
    return down(base, ss)

# ------------------------------------------------------------------ walls
def stripe_wall(t, off=0.0, ss=2, period=120.0, duty=0.5, c1='ivory', c2='ink', y0=0, y1=H, under=None):
    xx, yy = grid(ss)
    u = (xx + off) / period
    m = (torch.frac(u) < duty).float()
    A, B = col(c1), col(c2)
    out = mix(A[None, None].expand(*xx.shape, 3), B[None, None].expand(*xx.shape, 3), m)
    if under is not None:
        inside = ((yy >= y0) & (yy < y1)).float()
        out = mix(under_up(under, ss), out, inside)
    return down(out, ss)

def under_up(img, ss):
    if ss == 1: return img
    return Fnn.interpolate(img.permute(2, 0, 1)[None], scale_factor=ss, mode='nearest')[0].permute(1, 2, 0)
