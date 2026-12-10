"""grip.py -- 3D contact geometry for the hands (v11): what the hand is made of in hand space, the plane a card can
be pinched in, where a deck rests on a palm, and exact penetration depths of cards into fingers, thumb and palm.

Hand space (unscaled hand units): x along the hand (wrist -> knuckles), y across (+ = thumb side), z out of the back
of the hand.  Everything here works on a HandGeom from hand.hand_geom.
"""
import math
import numpy as np
import hand as HD
from core import clamp

# ------------------------------------------------------------------ the hand as primitives (hand space)
def to_hs(G, p3):
    """screen-local 3D (relative to the wrist, as G.a3/b3) -> hand space"""
    q = (np.asarray(p3, float) @ G.R) / G.scale
    q[..., 1] *= G.my
    return q

def from_hs(G, q):
    q = np.array(q, float); q[..., 1] *= G.my
    return (q * G.scale) @ G.R.T

def capsules(G):
    """[(a, b, ra, rb, fi, k)] in hand space for every phalanx of the four fingers (fi 0..3) and the thumb (fi 4)"""
    out = []
    for s in G.segs3:
        out.append((to_hs(G, s['a3']), to_hs(G, s['b3']), s['r3a'] / G.scale, s['r3b'] / G.scale, s['fi'], s['k']))
    return out

PALM_OUT = [(0.0, -0.30), (0.10, -0.40), (0.42, -0.50), (HD.KN_X[3] / HD.PALM_L, HD.KN_Y[3] / HD.PALM_W - 0.12),
            (HD.KN_X[2] / HD.PALM_L + 0.04, HD.KN_Y[2] / HD.PALM_W), (HD.KN_X[1] / HD.PALM_L + 0.05, HD.KN_Y[1] / HD.PALM_W),
            (HD.KN_X[0] / HD.PALM_L + 0.03, HD.KN_Y[0] / HD.PALM_W + 0.1), (0.55, 0.50), (0.30, 0.52), (0.10, 0.42), (0.0, 0.30)]

def _bulge(u, v):
    th = 13.0 * np.exp(-((u - 0.22) / 0.22) ** 2 - ((v - 0.32) / 0.22) ** 2)
    hy = 8.0 * np.exp(-((u - 0.30) / 0.30) ** 2 - ((v + 0.34) / 0.2) ** 2)
    return th + hy + 4.0 * (1 - u)

def _in_poly(px, py, poly):
    poly = np.asarray(poly, float)
    inside = np.zeros(np.shape(px), bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]
        cond = ((y0 > py) != (y1 > py))
        xint = x0 + (py - y0) * (x1 - x0) / ((y1 - y0) + 1e-12)
        inside ^= cond & (px < xint)
    return inside

def palm_depth(hs_pts, cup):
    """signed penetration of hand-space points into the palm slab (>0 = inside, in hand units), using the same
    outline, cup and thenar/heel bulge as hand.hand_geom"""
    p = np.atleast_2d(hs_pts)
    u = p[:, 0] / HD.PALM_L; v = p[:, 1] / HD.PALM_W
    zc = -cup * 14.0 * (2 * v) ** 2
    top = HD.PALM_T / 2 + zc
    bot = -HD.PALM_T / 2 - _bulge(u, v) + zc
    ins = _in_poly(u, v, PALM_OUT)
    # distance to the outline (in hand units), for points inside
    d_out = _poly_dist(u * HD.PALM_L, v * HD.PALM_W, np.array(PALM_OUT) * [HD.PALM_L, HD.PALM_W])
    pen = np.minimum(np.minimum(top - p[:, 2], p[:, 2] - bot), d_out)
    return np.where(ins, pen, -np.inf)

def _poly_dist(px, py, poly):
    d = np.full(np.shape(px), np.inf)
    n = len(poly)
    for i in range(n):
        a = poly[i]; b = poly[(i + 1) % n]
        ab = b - a; L2 = ab @ ab + 1e-12
        t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / L2, 0, 1)
        dx = px - (a[0] + t * ab[0]); dy = py - (a[1] + t * ab[1])
        d = np.minimum(d, np.sqrt(dx * dx + dy * dy))
    return d

def cap_depth(pts, caps):
    """penetration of points (N,3) into each capsule: (N, ncaps) array, >0 = inside (hand units)"""
    pts = np.atleast_2d(pts)
    A = np.array([c[0] for c in caps]); B = np.array([c[1] for c in caps])
    ra = np.array([c[2] for c in caps]); rb = np.array([c[3] for c in caps])
    AB = B - A; L2 = (AB * AB).sum(-1) + 1e-12
    AP = pts[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(-1) / L2[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(pts[:, None, :] - Q, axis=-1)
    r = ra[None] + (rb - ra)[None] * t
    return r - d

def palm_points(G, n=7, side='palm'):
    """sample points on the palm surface (hand space): side='palm' (the palm face, -z) or 'back'"""
    cup = G.cup if hasattr(G, 'cup') else 0.15
    out = []
    for u in np.linspace(0.02, 0.98, n):
        for v in np.linspace(-0.5, 0.5, n):
            if not _in_poly(np.array([u]), np.array([v]), PALM_OUT)[0]: continue
            zc = -cup * 14.0 * (2 * v) ** 2
            z = (-HD.PALM_T / 2 - _bulge(u, v) + zc) if side == 'palm' else (HD.PALM_T / 2 + zc)
            out.append((u * HD.PALM_L, v * HD.PALM_W, z))
    return np.array(out)

# ------------------------------------------------------------------ pinch plane
def _fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)

_DIRS = _fib(3000)

def _cap_samples(caps, sel, nper=6):
    P, R = [], []
    for (a, b, ra, rb, fi, k) in caps:
        if not sel(fi, k): continue
        for t in np.linspace(0, 1, nper):
            P.append(a + (b - a) * t); R.append(ra + (rb - ra) * t)
    return np.array(P).reshape(-1, 3), np.array(R)

def pinch_plane(G, thumb_from=1, others=(0, 1, 2, 3), palm=True, prefer=None):
    """the plane that best separates the thumb (phalanges >= thumb_from) from the other fingers (+ palm face):
    returns (n, d, margin) in hand space; the thumb is on the +n side; margin = half the free gap."""
    caps = capsules(G)
    A, ra = _cap_samples(caps, lambda fi, k: fi == 4 and k >= thumb_from)
    B, rb = _cap_samples(caps, lambda fi, k: fi in others)
    if palm:
        Pp = palm_points(G, 6, 'palm')
        B = np.vstack([B, Pp]); rb = np.r_[rb, np.zeros(len(Pp))]
    D = _DIRS
    a = (A @ D.T) - ra[:, None]          # (Na, nd)
    b = (B @ D.T) + rb[:, None]
    m = (a.min(0) - b.max(0)) / 2
    if prefer is not None:
        m = m + 0.02 * (D @ np.asarray(prefer, float))
    j = int(np.argmax(m))
    n = D[j]
    # local refinement
    best = (m[j], n)
    rng = np.random.default_rng(1)
    step = 0.05
    for it in range(200):
        cand = best[1] + rng.normal(0, step, 3); cand /= np.linalg.norm(cand)
        mm = ((A @ cand - ra).min() - (B @ cand + rb).max()) / 2
        if prefer is not None: mm += 0.02 * cand @ np.asarray(prefer, float)
        if mm > best[0]: best = (mm, cand)
        if it % 50 == 49: step *= 0.5
    n = best[1]
    margin = ((A @ n - ra).min() - (B @ n + rb).max()) / 2
    d = ((A @ n - ra).min() + (B @ n + rb).max()) / 2
    return n, d, margin

def thumb_contact(G):
    """the thumb pad (hand space): a point on the thumb's last phalanx, slightly back from the tip"""
    caps = [c for c in capsules(G) if c[4] == 4]
    a, b = caps[2][0], caps[2][1]
    return a + (b - a) * 0.6

def plane_frame(n, along):
    """orthonormal (e1, e2) in the plane with normal n, e2 as close as possible to `along`"""
    n = np.asarray(n, float) / np.linalg.norm(n)
    e2 = np.asarray(along, float) - n * (np.asarray(along, float) @ n)
    e2 /= np.linalg.norm(e2) + 1e-12
    e1 = np.cross(e2, n)
    return e1, e2

# ------------------------------------------------------------------ resting a slab (a deck) on the hand
def rest_height(G, frame_o, e1, e2, n, hw, hh, exclude=()):
    """a rectangle (centre o, axes e1/e2 with half sizes hw/hh) slides along +n: the smallest offset at which nothing
    of the hand below it (fingers, thumb, palm face) pokes through.  Returns the offset to add along n."""
    caps = capsules(G)
    pts, rr = [], []
    for (a, b, ra, rb, fi, k) in caps:
        if (fi, k) in exclude or fi in exclude: continue
        for t in np.linspace(0, 1, 9):
            pts.append(a + (b - a) * t); rr.append(ra + (rb - ra) * t)
    Pp = palm_points(G, 9, 'palm'); Pb = palm_points(G, 9, 'back')
    pts = np.vstack([np.array(pts), Pp, Pb]); rr = np.r_[np.array(rr), np.zeros(len(Pp) + len(Pb))]
    rel = pts - frame_o
    x = rel @ e1; y = rel @ e2; z = rel @ n
    inside = (np.abs(x) <= hw + rr) & (np.abs(y) <= hh + rr)
    if not inside.any(): return 0.0
    return float((z + rr)[inside].max())

# ------------------------------------------------------------------ a card (or slab) vs the hand
def card_samples(C, U, V, nu=13, nv=17):
    """points on a card (hand space): centre C, half-axes U (width) V (height)"""
    uu, vv = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv))
    return C + uu.reshape(-1, 1) * U + vv.reshape(-1, 1) * V

def penetration(G, pts, caps=None, cup=None):
    """max penetration (hand units) of points into the hand; (value, where)"""
    caps = caps or capsules(G)
    cd = cap_depth(pts, caps)
    j = np.unravel_index(int(np.argmax(cd)), cd.shape)
    best = (float(cd[j]), ('cap', caps[j[1]][4], caps[j[1]][5]))
    pd = palm_depth(pts, G.cup if cup is None else cup)
    if np.isfinite(pd).any():
        k = int(np.nanargmax(np.where(np.isfinite(pd), pd, -1e9)))
        if pd[k] > best[0]:
            best = (float(pd[k]), ('palm',))
    return best


# ------------------------------------------------------------------ the display grip: a card (or deck) pressed flat
# against the palm side of the fingers by the thumb.  The card plane is chosen first (normal n0 toward the palm
# side, tilted a little so it lies along the fingers), the card rests on whatever of the hand is under its
# footprint, and the thumb is solved (explicit joint directions) so its pad lands on the card's front face.
def _rect_support(G, o, e1, e2, n, hw, hh, which='hand'):
    return rest_height(G, o, e1, e2, n, hw, hh, exclude=(4,))

def thumb_ik(tb, plane_n, d_front, pad_ab, e_a, e_b, eps=0.6, curl=0.25, hand_w=None):
    """thumb joint directions so the pad (60% along the distal phalanx) sits on the card's front face at in-plane
    coordinates pad_ab, the proximal and distal phalanges lying just clear of the face.  Returns tdirs (3,3)."""
    n = np.asarray(plane_n, float)
    L = HD.THUMB_L
    r_end = [HD.THUMB_W[1] / 2, HD.THUMB_W[2] / 2, HD.THUMB_W[2] * 0.55 / 2]
    hM, hI, hT = r_end[0] + eps, r_end[1] + eps, r_end[2] + eps
    h_tb = float(n @ tb) - d_front
    tb_ab = np.array([tb @ e_a, tb @ e_b])
    rho0 = math.sqrt(max(L[0] ** 2 - (hM - h_tb) ** 2, 1.0))
    rho1 = math.sqrt(max(L[1] ** 2 - (hI - hM) ** 2, 1.0))
    rho2 = math.sqrt(max(L[2] ** 2 - (hT - hI) ** 2, 1.0))
    pad = np.asarray(pad_ab, float)
    best = None
    for f0 in np.linspace(-math.pi, math.pi, 721):
        M = tb_ab + rho0 * np.array([math.cos(f0), math.sin(f0)])
        # IP then pad: phi2 = phi1 - curl ; pad = M + rho1 u(phi1) + 0.6 rho2 u(phi1 - curl)
        # solve |pad - M| for phi1 analytically: the two vectors have a fixed angle between them
        v = pad - M
        a1, a2 = rho1, 0.6 * rho2
        R = math.sqrt(a1 * a1 + a2 * a2 + 2 * a1 * a2 * math.cos(curl))
        err = abs(np.linalg.norm(v) - R)
        if best is None or err < best[0]:
            ang_v = math.atan2(v[1], v[0])
            off = math.atan2(-a2 * math.sin(curl), a1 + a2 * math.cos(curl))
            best = (err, f0, ang_v - off)
    _, f0, f1 = best
    f2 = f1 - curl
    def P3(ab, h):
        return e_a * ab[0] + e_b * ab[1] + n * (d_front + h)
    M = tb_ab + rho0 * np.array([math.cos(f0), math.sin(f0)])
    I = M + rho1 * np.array([math.cos(f1), math.sin(f1)])
    T = I + rho2 * np.array([math.cos(f2), math.sin(f2)])
    J = [np.asarray(tb, float), P3(M, hM), P3(I, hI), P3(T, hT)]
    # the base joint is fixed in the rig, so the first direction comes from the real base
    D = [(J[k + 1] - J[k]) / np.linalg.norm(J[k + 1] - J[k]) for k in range(3)]
    return np.array(D), best[0]

THUMB_BASE = np.array([0.10 * HD.PALM_L, 0.36 * HD.PALM_W, -HD.PALM_T * 0.35])

def display_grip(f, spread=0.35, cup=0.08, tilt=0.08, card_c=(105.0, 0.0), card_hw=50.0, card_hh=70.0, card_rot=0.0,
                 thick=1.0, pad_ab=(62.0, 12.0), curl=0.25, eps=0.6, base=None):
    """build a hand shape that holds a card / deck in the display grip.
    card_c: card centre (x, y) in hand space; card_hw/hh: half width (across) / half height (along the hand);
    card_rot: in-plane rotation of the card (radians, from the hand's long axis); thick: stack thickness.
    Returns (hs, frame) with frame = dict(n, e_a, e_b, d_back, d_front, C (back-face centre), U, V)."""
    hs = HD._hs(f, spread, 0.5, 0.3, (0.2, 0.1, 0.1), cup) if base is None else dict(base)
    G0 = HD.hand_geom((0, 0), 0.0, hs, side=1)
    n = np.array([tilt, 0.0, -1.0]); n /= np.linalg.norm(n)
    e_b = np.array([0.0, 1.0, 0.0])
    e_a = np.cross(e_b, n); e_a /= np.linalg.norm(e_a)
    if e_a[0] < 0: e_a = -e_a
    e_b = np.cross(n, e_a)
    ca, sa = math.cos(card_rot), math.sin(card_rot)
    V = (e_a * ca + e_b * sa)          # card long axis (unit)
    U = (-e_a * sa + e_b * ca)         # card across (unit)
    o = e_a * card_c[0] + e_b * card_c[1]
    # rest the card's back face on what is under its footprint (fingers + palm; the thumb is solved after)
    h = rest_height(G0, o, U, V, n, card_hw, card_hh, exclude=(4,))
    d_back = float(o @ n) + h + eps
    d_front = d_back + thick
    td, err = thumb_ik(THUMB_BASE, n, d_front, pad_ab, e_a, e_b, eps=eps, curl=curl)
    hs = dict(hs); hs['tdirs'] = td; hs['tw'] = 1.0
    C = o + n * (d_back - float(o @ n))
    return hs, dict(n=n, e_a=e_a, e_b=e_b, d_back=d_back, d_front=d_front, C=C, U=U * card_hw, V=V * card_hh, ik_err=err)
