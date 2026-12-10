"""Core helpers for the film: timing, easing, splines, ribbons, cairo<->numpy, cards."""
import math, os
import numpy as np
import cairo

W, H = 1920, 1080
FPS = 24
BPM = 120
BEAT = 60.0 / BPM          # 0.5 s
BAR = 4 * BEAT             # 2 s

# ---------------------------------------------------------------- palette
def hexc(h, a=1.0):
    h = h.lstrip('#')
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)

PAL = dict(
    ink=hexc('15131c'), ivory=hexc('efe6cf'), paper=hexc('e4dccb'),
    robe=hexc('d23b2c'), robe_dk=hexc('9e2420'), robe_lt=hexc('ef6a3c'),
    lining=hexc('2b2a6b'), hat=hexc('2f2d78'), hat_dk=hexc('1e1c52'),
    skin=hexc('d6d0ea'), skin_dk=hexc('a9a0cc'), gold=hexc('f0bf3c'), gold_dk=hexc('b98614'),
    ruby=hexc('ff3d5a'), emerald=hexc('2fe08a'), sapphire=hexc('3d7bff'),
    beard=hexc('1b1830'), white=hexc('fbf6ea'), star=hexc('d8283a'),
    back=hexc('2b2a6b'), back2=hexc('efe6cf'), back3=hexc('d23b2c'),
)

# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

def lerp(a, b, t):
    return a + (b - a) * t

def smooth(t):
    t = clamp(t); return t * t * (3 - 2 * t)

def ease_io(t):
    t = clamp(t); return 4 * t * t * t if t < .5 else 1 - (-2 * t + 2) ** 3 / 2

def ease_out(t, p=3):
    t = clamp(t); return 1 - (1 - t) ** p

def ease_in(t, p=3):
    t = clamp(t); return t ** p

def back_out(t, s=1.7):
    t = clamp(t) - 1; return t * t * ((s + 1) * t + s) + 1

def back_in(t, s=1.7):
    t = clamp(t); return t * t * ((s + 1) * t - s)

def elastic_out(t, f=3.0, d=6.0):
    t = clamp(t)
    return 1 - math.exp(-d * t) * math.cos(f * 2 * math.pi * t)

def seg(t, t0, t1):
    """normalised progress of t within [t0,t1]"""
    if t1 <= t0: return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))

EASES = dict(lin=lambda x: clamp(x), smooth=smooth, io=ease_io, out=ease_out, inn=ease_in,
             back=back_out, backin=back_in, elastic=elastic_out, hold=lambda x: 0.0 if x < 1 else 1.0)

def key(t, keys):
    """keys: list of (time, value[, ease]) ; value scalar or tuple. ease applies to segment ending at that key."""
    if t <= keys[0][0]: return keys[0][1]
    for i in range(1, len(keys)):
        k0, k1 = keys[i - 1], keys[i]
        if t <= k1[0]:
            e = EASES[k1[2] if len(k1) > 2 else 'io']
            u = e(seg(t, k0[0], k1[0]))
            a, b = k0[1], k1[1]
            if isinstance(a, (tuple, list, np.ndarray)):
                return tuple(lerp(x, y, u) for x, y in zip(a, b))
            return lerp(a, b, u)
    return keys[-1][1]

def wob(t, f=1.0, ph=0.0):
    return math.sin(2 * math.pi * (f * t + ph))

def hashf(*a):
    x = math.sin(sum((i + 1) * 12.9898 * v for i, v in enumerate(a)) + 78.233) * 43758.5453
    return x - math.floor(x)

# ---------------------------------------------------------------- splines / ribbons
def catmull(pts, n=32):
    """Catmull-Rom through pts (list of xy). returns (N,2) array."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) == 2:
        u = np.linspace(0, 1, n)[:, None]
        return P[0] * (1 - u) + P[1] * u
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    segs = len(P) - 3
    per = max(2, n // segs)
    for i in range(segs):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        u = np.linspace(0, 1, per, endpoint=(i == segs - 1))[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.vstack(out)

def bez(p0, p1, p2, p3, n=24):
    u = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return ((1 - u) ** 3) * p0 + 3 * ((1 - u) ** 2) * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * p3

def normals(C):
    d = np.gradient(C, axis=0)
    L = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    d = d / L
    return np.stack([-d[:, 1], d[:, 0]], 1)

def ribbon_poly(C, widths, cap0=False, cap1=False):
    """Centerline C (N,2), widths (N,) full width -> polygon (M,2)."""
    Nn = normals(C)
    w = np.asarray(widths)[:, None] * 0.5
    L = C + Nn * w
    R = C - Nn * w
    parts = [L]
    if cap1:
        d = C[-1] - C[-2]; d /= (np.linalg.norm(d) + 1e-9)
        ang0 = math.atan2(Nn[-1, 1], Nn[-1, 0])
        a = np.linspace(ang0, ang0 - math.pi, 10)
        parts.append(C[-1] + np.stack([np.cos(a), np.sin(a)], 1) * w[-1])
    parts.append(R[::-1])
    if cap0:
        ang0 = math.atan2(-Nn[0, 1], -Nn[0, 0])
        a = np.linspace(ang0, ang0 - math.pi, 10)
        parts.append(C[0] + np.stack([np.cos(a), np.sin(a)], 1) * w[0])
    return np.vstack(parts)

def taper(n, w0, w1, wmid=None, p=1.0):
    u = np.linspace(0, 1, n)
    if wmid is None:
        return w0 + (w1 - w0) * u ** p
    return np.where(u < .5, w0 + (wmid - w0) * np.sin(u * math.pi) ** p, w1 + (wmid - w1) * np.sin(u * math.pi) ** p)

# ---------------------------------------------------------------- cairo helpers
def new_layer(w=W, h=H):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    c = cairo.Context(s)
    c.set_antialias(cairo.ANTIALIAS_BEST)
    return s, c

def layer_np(s):
    """premultiplied BGRA -> float32 RGBA premult (H,W,4)"""
    s.flush()
    a = np.ndarray((s.get_height(), s.get_width(), 4), np.uint8, s.get_data()).copy()
    return a[..., [2, 1, 0, 3]]

def poly(c, P, col=None, close=True):
    c.move_to(*P[0])
    for p in P[1:]:
        c.line_to(*p)
    if close: c.close_path()
    if col is not None:
        c.set_source_rgba(*col); c.fill()

def fill_ribbon(c, C, w, col, cap0=False, cap1=False):
    poly(c, ribbon_poly(C, w, cap0, cap1), col)

def stroke_path(c, P, col, lw, cap=cairo.LINE_CAP_ROUND):
    c.move_to(*P[0])
    for p in P[1:]:
        c.line_to(*p)
    c.set_source_rgba(*col); c.set_line_width(lw); c.set_line_cap(cap); c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke()

def circle(c, x, y, r, col):
    c.new_sub_path(); c.arc(x, y, max(r, 0.01), 0, 2 * math.pi); c.set_source_rgba(*col); c.fill()

def ellipse(c, x, y, rx, ry, ang, col):
    c.save(); c.translate(x, y); c.rotate(ang); c.scale(max(rx, .01), max(ry, .01))
    c.new_sub_path(); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
    c.set_source_rgba(*col); c.fill()

def star_path(c, x, y, r, r2=None, n=5, rot=-math.pi / 2):
    r2 = r * 0.45 if r2 is None else r2
    for i in range(2 * n):
        rr = r if i % 2 == 0 else r2
        a = rot + i * math.pi / n
        (c.move_to if i == 0 else c.line_to)(x + rr * math.cos(a), y + rr * math.sin(a))
    c.close_path()

def rrect(c, x, y, w, h, r):
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    c.close_path()
