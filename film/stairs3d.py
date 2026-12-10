"""A tiny 3D engine for one sequence: a staircase of giant playing cards that builds itself under the Ace's feet,
climbs into the void, loops the loop, and ends in a card-back pool.  Painter's algorithm, back-face culling,
affine-textured card treads, zebra-striped stringers.  World: x = run direction, y = up, z = away from camera."""
import math
import numpy as np
import cairo
from core import PAL, W, H, seg, ease_in, ease_out, ease_io, lerp, clamp
from cards import make_back, make_face, CW, CH

L = 1.0        # tread length along the run
SW = 1.4       # tread width (a card: 1 x 1.4)
RISE = 0.42
BOX = 1.0      # thickness of each step block (thick enough that the blocks read as one continuous stair)
NA = 24        # climbing steps
NB = 18        # loop planks
NC = 12        # run-out steps
R_LOOP = NB * L / (2 * math.pi) * 1.02
DRIFT = 2.1    # sideways shift over the loop so the exit passes beside the entry

def _frames():
    C, T, U = [], [], []
    for i in range(NA):
        C.append((i * L + L / 2, i * RISE, 0.0)); T.append((1, 0, 0)); U.append((0, 1, 0))
    x0, y0 = NA * L, (NA - 1) * RISE + RISE
    cen = np.array([x0, y0 + R_LOOP])
    for j in range(NB):
        th = -math.pi / 2 + 2 * math.pi * (j + 0.5) / NB
        p = cen + R_LOOP * np.array([math.cos(th), math.sin(th)])
        z = DRIFT * (j + 0.5) / NB
        C.append((p[0], p[1], z)); T.append((-math.sin(th), math.cos(th), 0)); U.append((-math.cos(th), -math.sin(th), 0))
    for k in range(NC):
        C.append((x0 + (k + 0.5) * L, y0 + RISE + k * RISE * 0.6, DRIFT)); T.append((1, 0, 0)); U.append((0, 1, 0))
    C, T, U = np.array(C, float), np.array(T, float), np.array(U, float)
    S = np.cross(T, U)
    return C, T, U, S

SC, ST, SU, SS = _frames()
N = len(SC)
LOOP_CEN = np.array([NA * L, NA * RISE + R_LOOP, DRIFT / 2])
END = SC[-1] + ST[-1] * (L / 2)
POOL = np.array([END[0] + 5.2, END[1] - 1.6, DRIFT])     # centre of the giant card lying flat
POOL_W, POOL_L = 7.0, 9.8                                 # along z (width) and x (length)

def course(u):
    """position on the walking surface at course coordinate u (in steps), plus frame (T, U)."""
    u = float(u)
    i = int(math.floor(clamp(u, 0, N - 1e-6)))
    f = u - i if 0 <= u < N else (u - (N - 1) if u >= N else u)
    if u >= N:
        i = N - 1; f = 0.5 + (u - (N - 0.5))
    elif u < 0:
        i = 0; f = u + 0.5
    p = SC[i] + ST[i] * (f - 0.5) * L
    return p, ST[i], SU[i], i

def loop_angle(u):
    """0 before the loop, rising to 2*pi across it"""
    return 2 * math.pi * clamp((u - NA) / NB, 0, 1)

# ----------------------------------------------------------------------------------- camera
class Cam:
    def __init__(self, pos, target, roll=0.0, F=1150.0, up=(0, 1, 0)):
        self.pos = np.array(pos, float); self.F = F
        f = np.array(target, float) - self.pos; f /= np.linalg.norm(f)
        up = np.array(up, float)
        r = np.cross(up, f)
        if np.linalg.norm(r) < 1e-6:
            r = np.array([1.0, 0, 0])
        r /= np.linalg.norm(r)
        u = np.cross(f, r)
        cr, sr = math.cos(roll), math.sin(roll)
        self.f, self.r, self.u = f, r * cr + u * sr, -r * sr + u * cr

    def proj(self, X):
        X = np.asarray(X, float)
        p = X - self.pos
        z = p @ self.f
        zc = np.maximum(z, 1e-3)
        x = W / 2 + self.F * (p @ self.r) / zc
        y = H / 2 - self.F * (p @ self.u) / zc
        return np.stack([x, y], -1), z

def orbit_cam(focus, yaw, pitch, dist, roll=0.0, F=1150.0, up=(0, 1, 0)):
    """camera on a sphere around focus. yaw 0 = side view from -z; yaw>0 swings behind the runner (towards -x)."""
    d = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    return Cam(np.asarray(focus) + d * dist, focus, roll, F, up)

# ----------------------------------------------------------------------------------- drawing helpers
def _poly(c, pts, col, alpha=1.0):
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()
    c.set_source_rgba(col[0], col[1], col[2], col[3] * alpha if len(col) > 3 else alpha)
    c.fill()

def textured_quad(c, q00, q10, q01, q11, tex, alpha=1.0, outline=None):
    """affine-map a card texture onto the projected quad (clip to the true quad)."""
    tw, th = tex.get_width(), tex.get_height()
    ax, ay = (q10 - q00) / tw
    bx, by = (q01 - q00) / th
    det = ax * by - ay * bx
    c.save()
    c.move_to(*q00); c.line_to(*q10); c.line_to(*q11); c.line_to(*q01); c.close_path()
    sa = math.hypot(ax, ay); sb = math.hypot(bx, by)
    # near edge-on or tiny: a flat fill (FILTER_GOOD builds huge kernels on degenerate maps -> cairo OOM)
    if abs(det) < 0.02 * max(sa * sb, 1e-9) or min(sa, sb) < 0.02:
        c.set_source_rgba(*PAL['ivory'][:3], alpha); c.fill(); c.restore(); return
    c.clip()
    c.transform(cairo.Matrix(ax, ay, bx, by, q00[0], q00[1]))
    c.set_source_surface(tex, 0, 0)
    c.get_source().set_filter(cairo.FILTER_GOOD if min(sa, sb) > 0.12 else cairo.FILTER_BILINEAR)
    try:
        c.paint_with_alpha(alpha)
    except cairo.Error:
        pass
    c.restore()

ZEBRA = [PAL['ink'], PAL['ivory']]

def box_items(cam, C, T, U, S, idx, alpha=1.0, tex=None, Ls=L, Ws=SW, D=BOX, top_col=None, side_cols=None):
    if NA <= idx < NA + NB:
        Ls = L * 1.12; D = 0.45
    """returns (depth, drawfn) for one step block"""
    hl, hw = Ls / 2, Ws / 2
    top = [C - T * hl - S * hw, C + T * hl - S * hw, C + T * hl + S * hw, C - T * hl + S * hw]
    bot = [p - U * D for p in top]
    V = np.array(top + bot)
    P2, Z = cam.proj(V)
    if Z.min() < 0.25:
        return None
    centre = C - U * D / 2
    faces = []
    # (vertex ids, outward normal, kind)
    faces.append(((0, 1, 2, 3), U, 'top'))
    faces.append(((7, 6, 5, 4), -U, 'bottom'))
    faces.append(((0, 3, 7, 4), -T, 'front'))
    faces.append(((1, 5, 6, 2), T, 'back'))
    faces.append(((0, 4, 5, 1), -S, 'sideA'))
    faces.append(((3, 2, 6, 7), S, 'sideB'))
    vis = []
    for ids, n, kind in faces:
        fc = V[list(ids)].mean(0)
        if np.dot(n, cam.pos - fc) > 0:
            vis.append((ids, kind))
    sc = side_cols or ZEBRA
    def draw(c, g=None):
        for ids, kind in vis:
            pts = [P2[k] for k in ids]
            if kind == 'top':
                if tex is not None:
                    # card back: texture u along S (card width), v along T (card length)
                    q00, q10, q01, q11 = P2[0], P2[3], P2[1], P2[2]
                    textured_quad(c, q00, q10, q01, q11, tex, alpha)
                else:
                    _poly(c, pts, top_col or PAL['ivory'], alpha)
            elif kind == 'bottom':
                _poly(c, pts, PAL['hat_dk'], alpha)
            elif kind in ('front', 'back'):
                _poly(c, pts, PAL['star'] if idx % 2 == 0 else PAL['robe_dk'], alpha)
            else:
                # zebra stringer: vertical stripes running continuously from block to block
                _poly(c, pts, PAL['ivory'], alpha)
                if kind == 'sideA':
                    t0_, b0_, b1_, t1_ = pts[0], pts[1], pts[2], pts[3]     # (0,4,5,1)
                else:
                    t0_, t1_, b1_, b0_ = pts[0], pts[1], pts[2], pts[3]     # (3,2,6,7)
                ns = 4
                for k in range(ns):
                    if (k + idx * ns) % 2: continue
                    u0, u1 = k / ns, (k + 1) / ns
                    q = [t0_ + (t1_ - t0_) * u0, t0_ + (t1_ - t0_) * u1, b0_ + (b1_ - b0_) * u1, b0_ + (b1_ - b0_) * u0]
                    _poly(c, q, PAL['ink'], alpha)
    return (float(cam.proj(centre[None])[1][0]), draw)

def sprite_basis(cam, foot, U, T):
    """screen foot point, rotation (rad, cairo convention), pixels per world unit at the foot, facing (+1/-1), depth"""
    P2, Z = cam.proj(np.array([foot, foot + U * 1.0, foot + T * 0.5]))
    f2, u2, t2 = P2
    up = u2 - f2
    ang = math.atan2(up[0], -up[1])
    ppu = cam.F / max(float(Z[0]), 1e-3)
    tv = t2 - f2
    face = 1 if (tv[0] * math.cos(ang) + tv[1] * math.sin(ang)) >= 0 else -1
    return f2, ang, ppu, face, float(Z[0])
