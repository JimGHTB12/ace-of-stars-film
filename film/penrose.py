"""Penrose (endless) staircase drawn in isometric with cairo.
Flights +x:9, +y:9, -x:3, -y:3 cells; each step rises h=0.25 cell.  Total rise 6 == the (6,6)
horizontal offset, which is invisible in isometric projection, so the loop closes on screen."""
import math
import numpy as np
from core import *

C30, S30 = math.cos(math.pi / 6), 0.5
FLIGHTS = [((1, 0), 9), ((0, 1), 9), ((-1, 0), 3), ((0, -1), 3)]
H_STEP = 0.25

def cells():
    out = []
    x, y = 0, 0
    k = 0
    for (dx, dy), n in FLIGHTS:
        for i in range(n):
            out.append(dict(k=k, x=x, y=y, z=k * H_STEP, dir=(dx, dy)))
            x += dx; y += dy; k += 1
    return out

CELLS = cells()
NCELL = len(CELLS)

class Iso:
    def __init__(self, ox, oy, K):
        self.ox, self.oy, self.K = ox, oy, K
    def p(self, x, y, z):
        return (self.ox + (x - y) * C30 * self.K, self.oy + ((x + y) * S30 - z) * self.K)

def path_point(u):
    """continuous position along the loop (u in cells, wraps). returns x,y,z(top, stepped), dir, k"""
    u = u % NCELL
    k = int(math.floor(u)); f = u - k
    c = CELLS[k]
    dx, dy = c['dir']
    x = c['x'] + dx * f + 0.5 * 0 ; y = c['y'] + dy * f
    # walk the centre of the tread
    x += 0.5; y += 0.5
    x -= dx * 0.5; y -= dy * 0.5
    x += dx * 0.5 * 0; y += dy * 0.5 * 0
    z = c['z'] + H_STEP * smooth(clamp((f - 0.75) / 0.25)) * 0
    # equivalent loop: subtract the global offset so positions wrap continuously on screen
    return x, y, z, (dx, dy), k

SEAM = 22

def center(k):
    kk = k % NCELL; wrap = (k - kk) // NCELL
    c = CELLS[kk]
    return np.array([c['x'] + 0.5 + 6 * wrap, c['y'] + 0.5 + 6 * wrap, c['z'] + 6 * wrap])

def walk(u):
    """position on the loop at parameter u (cells): footprint x,y, height z, screen-direction sign, depth key"""
    k = int(math.floor(u)); f = u - k
    a, b = center(k), center(k + 1)
    pos = a + (b - a) * f
    pos[2] = a[2] + (b[2] - a[2]) * smooth(clamp((f - 0.35) / 0.3))
    # bring back to the canonical lap so depth/screen stay consistent
    lap = math.floor(u / NCELL)
    pos = pos - 6 * lap
    d = b - a
    sdir = 1 if (d[0] - d[1]) >= 0 else -1
    kk = (k + 1) % NCELL
    cc = CELLS[kk]
    key = depth_of(kk, cc['x'], cc['y'], cc['z']) + 0.5
    return pos, sdir, key
def depth_of(k, x, y, z):
    return x + y + z - (18.0 if k >= SEAM else 0.0)

def draw_stairs(c, iso, depth_cut=None, below=1.0, t=0.0, hl=None):
    """Draw the whole structure in painter's order. depth_cut: list of (sortkey, callback) to interleave sprites."""
    items = []
    for cdat in CELLS:
        x, y, z = cdat['x'], cdat['y'], cdat['z']
        items.append((depth_of(cdat['k'], x, y, z), 0, cdat))
    if depth_cut:
        for key_, cb in depth_cut:
            items.append((key_, 1, cb))
    items.sort(key=lambda it: (it[0], it[1]))
    for key_, kind, obj in items:
        if kind == 1:
            obj(c); continue
        _draw_cell(c, iso, obj, below, t)

def _draw_cell(c, iso, cd, below, t):
    x, y, z = cd['x'], cd['y'], cd['z']
    k = cd['k']
    p = iso.p
    top = [p(x, y, z), p(x + 1, y, z), p(x + 1, y + 1, z), p(x, y + 1, z)]
    # +x face (right-front) and +y face (left-front) going down
    zb = z - below
    fx = [p(x + 1, y, z), p(x + 1, y + 1, z), p(x + 1, y + 1, zb), p(x + 1, y, zb)]
    fy = [p(x, y + 1, z), p(x + 1, y + 1, z), p(x + 1, y + 1, zb), p(x, y + 1, zb)]
    for face, (a, b) in ((fx, ((x + 1, y), (x + 1, y + 1))), (fy, ((x, y + 1), (x + 1, y + 1)))):
        poly(c, np.array(face), PAL['ivory'])
        n = 4
        for j in range(n):
            if j % 2 == 0:
                u0, u1 = j / n, (j + 1) / n
                pa = (a[0] + (b[0] - a[0]) * u0, a[1] + (b[1] - a[1]) * u0)
                pb = (a[0] + (b[0] - a[0]) * u1, a[1] + (b[1] - a[1]) * u1)
                q = [p(pa[0], pa[1], z), p(pb[0], pb[1], z), p(pb[0], pb[1], zb), p(pa[0], pa[1], zb)]
                poly(c, np.array(q), PAL['ink'])
        # band along the top of the wall
        q = [p(a[0], a[1], z), p(b[0], b[1], z), p(b[0], b[1], z - 0.18), p(a[0], a[1], z - 0.18)]
        poly(c, np.array(q), PAL['star'] if face is fx else PAL['back'])
    poly(c, np.array(top), PAL['ivory'])
    # tread nose line (ink) on the front edge
    d = cd['dir']
    if d == (1, 0):
        e = [p(x, y, z), p(x, y + 1, z)]
    elif d == (0, 1):
        e = [p(x, y, z), p(x + 1, y, z)]
    elif d == (-1, 0):
        e = [p(x + 1, y, z), p(x + 1, y + 1, z)]
    else:
        e = [p(x, y + 1, z), p(x + 1, y + 1, z)]
    stroke_path(c, e, PAL['ink'], 3.0)
    # checker inlay on tread
    m = 0.18
    inl = [p(x + m, y + m, z), p(x + 1 - m, y + m, z), p(x + 1 - m, y + 1 - m, z), p(x + m, y + 1 - m, z)]
    if k % 3 == 0:
        poly(c, np.array(inl), PAL['paper'])
