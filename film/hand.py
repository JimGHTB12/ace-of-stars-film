"""hand.py -- the Conjurer's hands: a 3D skeletal hand projected onto the cel plane.

Why 3D: the reference hands turn every few frames -- palm, edge, back, pointing at the lens -- and the fingers
overlap each other as planks.  Drawing a 2D rake cannot do that; a small 3D skeleton projected with a weak
perspective does it for free, and the drawing stays flat cel shapes (ribbons + self-colour separation lines).

Hand space (character-local units, s=1):  x along the hand (wrist -> knuckles), y across the palm (+y = thumb side
of a RIGHT hand), z out of the BACK of the hand.  Screen space: x right, y down, z toward the viewer.
Orientation R = Rz(theta) . Ry(pitch) . Rx(roll):  roll=0 shows the back of the hand, roll=pi the palm,
roll=+-pi/2 the edge; pitch>0 tips the fingers toward the lens.
"""
import math
import numpy as np
from core import PAL, clamp, lerp, smooth

# ------------------------------------------------------------------ proportions (long, bony, elegant)
PALM_L = 80.0
PALM_W = 68.0
PALM_T = 15.0                                     # slab thickness
FING_L = np.array([110.0, 122.0, 114.0, 90.0])    # index, middle, ring, pinky
SEG_F = np.array([0.45, 0.31, 0.24])
FING_W = np.array([17.0, 17.5, 16.5, 14.0])
KN_X = np.array([0.97, 1.0, 0.95, 0.85]) * PALM_L
KN_Y = np.array([1.48, 0.50, -0.50, -1.42]) * PALM_W * 0.25
KN_Z = np.array([1.5, 3.0, 2.0, -0.5])
SPLAY = np.array([0.16, 0.04, -0.08, -0.22])      # fan-out per unit spread
THUMB_L = np.array([40.0, 38.0, 34.0])
THUMB_W = np.array([21.0, 18.0, 14.0])
RINGS = {0: 'ruby', 2: 'emerald', 3: 'sapphire'}

# ------------------------------------------------------------------ colours
def _mix(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3)) + (1.0,)

SKIN = PAL['skin']
PALM_C = (0.80, 0.73, 0.87, 1.0)
LINE_C = _mix(PAL['skin_dk'], PAL['ink'], 0.22)
NAIL_C = _mix(PAL['skin'], PAL['white'], 0.55)
SIL_C = (0.05, 0.04, 0.10, 1.0)
SIL_LINE = (0.30, 0.26, 0.45, 1.0)
RIM_C = (1.0, 0.80, 0.48)          # the gold light of the cards, rimming a silhouette hand in the dark

# ------------------------------------------------------------------ hand shapes
# per finger: (mcp, pip, dip) flexion in radians (negative = bent back); 'spread' fans the fingers;
# thumb: 'topp' opposition 0..1, 'tspread' abduction, 'tflex' (cmc, mcp, ip); 'cup' arches the palm.
def _hs(f, spread=0.6, topp=0.3, tspread=0.3, tflex=(0.15, 0.2, 0.2), cup=0.15):
    return dict(f=np.array(f, float), spread=spread, topp=topp, tspread=tspread, tflex=np.array(tflex, float), cup=cup)

SHAPES = {
    'relax':   _hs([(0.25, 0.35, 0.2), (0.30, 0.42, 0.25), (0.36, 0.48, 0.3), (0.42, 0.55, 0.35)], 0.45, 0.25, 0.25, (0.1, 0.2, 0.25), 0.2),
    'open':    _hs([(0.02, 0.06, 0.04), (0.0, 0.05, 0.03), (0.03, 0.06, 0.04), (0.06, 0.1, 0.06)], 0.85, 0.1, 0.55, (0.0, 0.05, 0.05), 0.05),
    'splay':   _hs([(-0.32, -0.1, -0.2), (-0.30, -0.08, -0.18), (-0.28, -0.08, -0.2), (-0.30, -0.1, -0.22)], 1.75, 0.0, 1.0, (-0.1, -0.15, -0.3), -0.05),
    'elegant': _hs([(0.10, 0.18, 0.1), (0.22, 0.34, 0.2), (0.34, 0.48, 0.3), (0.12, 0.08, 0.05)], 0.75, 0.35, 0.35, (0.1, 0.25, 0.3), 0.15),
    'present': _hs([(0.08, 0.14, 0.1), (0.14, 0.22, 0.14), (0.20, 0.30, 0.2), (0.28, 0.36, 0.25)], 1.05, 0.05, 0.75, (0.0, 0.1, 0.1), 0.2),
    'fist':    _hs([(1.45, 1.55, 0.9), (1.5, 1.6, 0.95), (1.5, 1.6, 0.95), (1.45, 1.55, 0.9)], 0.0, 0.75, 0.0, (0.35, 0.55, 0.45), 0.35),
    'point':   _hs([(0.0, 0.03, 0.02), (1.4, 1.55, 0.9), (1.45, 1.6, 0.95), (1.4, 1.55, 0.9)], 0.2, 0.65, 0.05, (0.3, 0.5, 0.4), 0.3),
    'claw':    _hs([(0.15, 1.05, 0.75), (0.12, 1.1, 0.8), (0.12, 1.1, 0.8), (0.15, 1.05, 0.75)], 1.2, 0.3, 0.6, (0.2, 0.6, 0.6), 0.25),
    'pinch':   _hs([(0.55, 0.55, 0.35), (0.35, 0.3, 0.2), (0.5, 0.55, 0.35), (0.7, 0.75, 0.5)], 0.7, 0.85, 0.25, (0.35, 0.3, 0.3), 0.25),
    'okay':    _hs([(0.75, 0.9, 0.6), (0.12, 0.12, 0.08), (0.1, 0.1, 0.06), (0.06, 0.06, 0.04)], 0.95, 0.9, 0.2, (0.4, 0.35, 0.35), 0.2),
    'hold':    _hs([(0.40, 0.42, 0.25), (0.42, 0.45, 0.28), (0.45, 0.48, 0.3), (0.5, 0.55, 0.35)], 0.25, 0.75, 0.15, (0.35, 0.15, 0.1), 0.3),
    'grip':    _hs([(0.95, 0.85, 0.5), (1.0, 0.9, 0.55), (1.0, 0.9, 0.55), (0.95, 0.85, 0.5)], 0.1, 0.8, 0.05, (0.4, 0.3, 0.25), 0.4),
    'snap0':   _hs([(0.6, 0.7, 0.45), (0.45, 0.5, 0.3), (0.95, 1.1, 0.7), (1.05, 1.2, 0.75)], 0.3, 0.95, 0.1, (0.35, 0.25, 0.25), 0.3),
    'snap1':   _hs([(0.65, 0.75, 0.45), (1.45, 1.4, 0.8), (1.0, 1.15, 0.7), (1.1, 1.25, 0.75)], 0.3, 0.2, 0.55, (0.0, -0.1, -0.15), 0.3),
    'flat':    _hs([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], 0.0, 0.05, 0.05, (0.0, 0.0, 0.0), 0.0),
    'beckon':  _hs([(0.1, 1.2, 0.9), (0.35, 0.6, 0.4), (0.5, 0.75, 0.5), (0.6, 0.85, 0.55)], 0.5, 0.4, 0.3, (0.2, 0.3, 0.3), 0.2),
    'horns':   _hs([(0.0, 0.05, 0.03), (1.4, 1.5, 0.9), (1.4, 1.5, 0.9), (0.0, 0.05, 0.03)], 0.9, 0.8, 0.1, (0.3, 0.45, 0.4), 0.25),
}

def shape(name):
    return SHAPES[name]

def blend(a, b, t):
    """blend two shape dicts (or names)"""
    if isinstance(a, str): a = SHAPES[a]
    if isinstance(b, str): b = SHAPES[b]
    t = float(t)
    out = dict(f=a['f'] * (1 - t) + b['f'] * t, spread=lerp(a['spread'], b['spread'], t),
               topp=lerp(a['topp'], b['topp'], t), tspread=lerp(a['tspread'], b['tspread'], t),
               tflex=a['tflex'] * (1 - t) + b['tflex'] * t, cup=lerp(a['cup'], b['cup'], t))
    # explicit thumb directions (v11): blended in by weight 'tw'
    ta, tb = a.get('tdirs'), b.get('tdirs')
    if ta is not None or tb is not None:
        if ta is None: td = np.asarray(tb, float)
        elif tb is None: td = np.asarray(ta, float)
        else: td = np.asarray(ta, float) * (1 - t) + np.asarray(tb, float) * t
        out['tdirs'] = td
        out['tw'] = lerp(a.get('tw', 0.0) if ta is not None else 0.0, b.get('tw', 0.0) if tb is not None else 0.0, t)
    for k_ in ('lat',):
        if k_ in a or k_ in b:
            out[k_] = np.asarray(a.get(k_, np.zeros(4)), float) * (1 - t) + np.asarray(b.get(k_, np.zeros(4)), float) * t
    return out

def from_curl(curl, spread=1.0):
    """legacy (curl, spread) -> shape: curl 0 = open, ~1 = closed"""
    c = float(curl)
    if c <= 0:
        s = blend('open', 'splay', min(1.0, -c * 3))
    elif c < 0.5:
        s = blend('open', 'relax', c / 0.5)
    else:
        s = blend('relax', 'fist', min(1.0, (c - 0.5) / 0.6))
    s = dict(s); s['spread'] = s['spread'] * (0.55 + 0.45 * spread)
    return s

def add_finger_offsets(hs, offs):
    """offs: (4,) extra flexion per finger, spread over the three joints"""
    hs = dict(hs); f = hs['f'].copy()
    o = np.asarray(offs, float)[:, None] * np.array([0.45, 0.35, 0.2])[None, :] * 2.0
    f = f + o
    hs['f'] = f
    return hs

# ------------------------------------------------------------------ geometry
def _rot(theta, pitch, roll):
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Rz = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx

def _rodrigues(v, axis, ang):
    k = axis / (np.linalg.norm(axis) + 1e-12)
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * np.dot(k, v) * (1 - math.cos(ang))

class HandGeom:
    pass

def hand_geom(wrist, theta, hs, side=1, roll=0.0, pitch=0.0, scale=1.0, F=700.0, wrist_z=0.0):
    """wrist: (x,y) in the drawing frame; theta: screen angle of the hand's long axis.
    side=+1 right hand (thumb +y), -1 left hand (mirrored). Returns HandGeom with parts and anchors."""
    R = _rot(theta, pitch, roll)
    my = 1.0 if side > 0 else -1.0
    sc = scale
    W0 = np.array([wrist[0], wrist[1]], float)

    def to3(p):          # hand-space -> screen-local 3D (relative to wrist)
        q = np.array([p[0], p[1] * my, p[2]]) * sc
        return R @ q

    def proj(P):         # 3D (relative) -> 2D screen + perspective factor
        k = F / max(F - P[2] - wrist_z, 60.0)
        return W0 + P[:2] * k, k

    cup = hs['cup']
    lat = hs.get('lat')
    if lat is None: lat = np.zeros(4)
    spread = hs['spread']
    parts = []           # (sortz, group, kind, data)
    nrm = R @ np.array([0.0, 0.0, 1.0])          # back-of-hand normal in screen 3D
    back_facing = nrm[2]
    G = HandGeom()
    G.normal = nrm
    G.R = R
    G.scale = sc
    G.my = my
    G.F = F
    G.wrist_z = wrist_z
    G.to3 = to3
    G.proj = proj
    G.cup = hs['cup']
    G.hs = hs
    # ---- palm slab
    pl = [(0.0, -0.30), (0.10, -0.40), (0.42, -0.50), (KN_X[3] / PALM_L, KN_Y[3] / PALM_W - 0.12),
          (KN_X[2] / PALM_L + 0.04, KN_Y[2] / PALM_W), (KN_X[1] / PALM_L + 0.05, KN_Y[1] / PALM_W),
          (KN_X[0] / PALM_L + 0.03, KN_Y[0] / PALM_W + 0.1), (0.55, 0.50), (0.30, 0.52), (0.10, 0.42), (0.0, 0.30)]
    pts3 = []
    def bulge(u, v):
        # thenar (thumb ball) and heel make the palm side thick, so the hand never goes paper-thin edge-on
        th = 13.0 * math.exp(-((u - 0.22) / 0.22) ** 2 - ((v - 0.32) / 0.22) ** 2)
        hy = 8.0 * math.exp(-((u - 0.30) / 0.30) ** 2 - ((v + 0.34) / 0.2) ** 2)
        return th + hy + 4.0 * (1 - u)
    for (u, v) in pl:
        zc = -cup * 14.0 * (2 * v) ** 2
        pts3.append(to3((u * PALM_L, v * PALM_W, PALM_T / 2 + zc)))
        pts3.append(to3((u * PALM_L, v * PALM_W, -PALM_T / 2 - bulge(u, v) + zc)))
    for (u, v) in ((0.22, 0.32), (0.3, -0.34), (0.15, 0.0)):
        pts3.append(to3((u * PALM_L, v * PALM_W, -PALM_T / 2 - bulge(u, v))))
    P2 = np.array([proj(p)[0] for p in pts3])
    G.palm3 = np.array(pts3)
    G.palm2 = P2
    hull = _hull(P2)
    face_side = PALM_T / 2 if back_facing > 0 else -PALM_T / 2
    face = []
    for (u, v) in pl:
        zc = -cup * 14.0 * (2 * v) ** 2
        face.append(proj(to3((u * PALM_L, v * PALM_W, face_side + zc)))[0])
    pc3 = to3((0.5 * PALM_L, 0.0, 0.0))
    palm_z = pc3[2]
    G.palm_center = proj(pc3)[0]
    G.palm_hull = hull
    parts.append((palm_z, 1, 'palm', dict(hull=hull, face=np.array(face), facing=back_facing)))
    # ---- fingers
    tips = []
    fing_pts = []
    for i in range(4):
        fl = hs['f'][i]
        conv = (fl[0] + fl[1]) / 3.2                       # fingers converge when they close
        a = SPLAY[i] * spread * (1 - 0.6 * clamp(conv)) - (KN_Y[i] / PALM_W) * 0.25 * clamp(conv) + lat[i]
        base = np.array([KN_X[i], KN_Y[i], KN_Z[i] - cup * 14.0 * (2 * KN_Y[i] / PALM_W) ** 2])
        d_spread = np.array([math.cos(a), math.sin(a), 0.0])
        down = np.array([0.0, 0.0, -1.0])
        # cup tilts the finger plane slightly toward the palm centre
        Phi = 0.0
        joints = [base]
        L = FING_L[i]
        for k in range(3):
            Phi += fl[k]
            d = d_spread * math.cos(Phi) + down * math.sin(Phi)
            joints.append(joints[-1] + d * L * SEG_F[k])
        J3 = [to3(j) for j in joints]
        J2 = [proj(j) for j in J3]
        fing_pts.append(J2)
        widths = [FING_W[i], FING_W[i] * 0.9, FING_W[i] * 0.8, FING_W[i] * 0.55]
        Phi = 0.0
        for k in range(3):
            Phi += fl[k]
            # segment back-normal (hand space): rotate z by the flexion around the finger's across axis
            nb = np.array([math.sin(Phi) * d_spread[0], math.sin(Phi) * d_spread[1], math.cos(Phi)])
            nbw = to3(nb) / sc
            p0, k0 = J2[k]; p1, k1 = J2[k + 1]
            mid3 = (J3[k] + J3[k + 1]) / 2
            dpl = np.dot(mid3 - pc3, nrm)
            front = (dpl * back_facing > -2.0 * sc) if abs(back_facing) > 0.08 else True
            if k == 0 and back_facing > 0.0:
                front = True          # knuckles ride on top of the back of the hand
            parts.append((mid3[2], 2 if front else 0, 'seg',
                          dict(p0=p0, p1=p1, w0=widths[k] * sc * k0, w1=widths[k + 1] * sc * k1, facing=nbw[2],
                               tip=(k == 2), nail=(k == 2), knuckle=(k == 0), fi=i, k=k, jz=(J3[k][2], J3[k + 1][2]),
                               zh=float(joints[k][2] + joints[k + 1][2]) * 0.5,
                               a3=J3[k], b3=J3[k + 1], r3a=widths[k] * sc * 0.5, r3b=widths[k + 1] * sc * 0.5)))
            if k == 0 and i in RINGS:
                # ring band at 55% of the proximal phalanx, jewel on the back of the finger
                u = 0.5
                rc3 = J3[0] * (1 - u) + J3[1] * u
                rc2, kr = proj(rc3)
                dd = p1 - p0; dl = np.linalg.norm(dd) + 1e-9
                jew3 = rc3 + nbw * sc * (widths[0] * 0.5 + 2.0)
                jew2, kj = proj(jew3)
                parts.append((mid3[2] + 0.5, 2 if front else 0, 'ring',
                              dict(c=rc2, d=dd / dl, w=widths[0] * sc * kr * 1.12, th=6.5 * sc * kr, foreshort=dl / (L * SEG_F[0] * sc * kr + 1e-9), fi=i,
                                   c3=rc3, r3=widths[0] * sc * 0.56 + 1.5)))
                parts.append((jew3[2], 2 if (nbw[2] > 0 and (front or back_facing > 0)) else 0, 'jewel',
                              dict(c=jew2, r=6.2 * sc * kj, col=PAL[RINGS[i]], vis=nbw[2], fi=i, c3=jew3)))
        tips.append(J2[3][0])
    # ---- thumb
    tb = np.array([0.10 * PALM_L, 0.36 * PALM_W, -PALM_T * 0.35])
    d_rest = np.array([0.62, 0.70, -0.36]); d_rest /= np.linalg.norm(d_rest)
    d_opp = np.array([0.55, -0.25, -0.80]); d_opp /= np.linalg.norm(d_opp)
    topp = clamp(hs['topp'])
    d = d_rest * (1 - topp) + d_opp * topp; d /= np.linalg.norm(d)
    # abduction away from the palm
    d = _rodrigues(d, np.array([0.0, 0.0, 1.0]), hs['tspread'] * 0.45)
    tgt = np.array([0.45, -0.75, -0.48]); tgt /= np.linalg.norm(tgt)
    tj = [tb]
    tdirs = []
    for k in range(3):
        ax = np.cross(d, tgt)
        if np.linalg.norm(ax) > 1e-6:
            d = _rodrigues(d, ax, hs['tflex'][k])
        tdirs.append(d.copy())
    tw_ = float(hs.get('tw', 0.0)) if hs.get('tdirs') is not None else 0.0
    if tw_ > 0:
        TD = np.asarray(hs['tdirs'], float)
        for k in range(3):
            v = tdirs[k] * (1 - tw_) + TD[k] / (np.linalg.norm(TD[k]) + 1e-9) * tw_
            tdirs[k] = v / (np.linalg.norm(v) + 1e-9)
    for k in range(3):
        tj.append(tj[-1] + tdirs[k] * THUMB_L[k])
    T3 = [to3(j) for j in tj]
    T2 = [proj(j) for j in T3]
    tw = [THUMB_W[0], THUMB_W[1], THUMB_W[2], THUMB_W[2] * 0.55]
    for k in range(3):
        p0, k0 = T2[k]; p1, k1 = T2[k + 1]
        mid3 = (T3[k] + T3[k + 1]) / 2
        dpl = np.dot(mid3 - pc3, nrm)
        front = (dpl * back_facing > -1.0 * sc) if abs(back_facing) > 0.08 else (mid3[2] > palm_z)
        nb = np.cross(tdirs[k], np.array([0.0, 1.0, 0.0])); nb = nb / (np.linalg.norm(nb) + 1e-9)
        if nb[2] < 0: nb = -nb
        nbw = to3(nb) / sc
        parts.append((mid3[2], 2 if front else 0, 'seg',
                      dict(p0=p0, p1=p1, w0=tw[k] * sc * k0, w1=tw[k + 1] * sc * k1, facing=nbw[2] if k == 2 else back_facing * 0.6,
                           tip=(k == 2), nail=(k == 2), knuckle=False, fi=4, k=k, jz=(T3[k][2], T3[k + 1][2]),
                           zh=float(tj[k][2] + tj[k + 1][2]) * 0.5,
                           a3=T3[k], b3=T3[k + 1], r3a=tw[k] * sc * 0.5, r3b=tw[k + 1] * sc * 0.5)))
    G.parts = _runs(parts)
    G.segs3 = [D for (_, _, kind, D) in parts if kind == 'seg']
    G.pc3 = pc3
    G.tips = tips
    G.thumb_tip = T2[3][0]
    G.fingers = fing_pts
    G.wrist = W0
    G.back_facing = back_facing
    # a point between thumb pad and finger pads: where held things sit
    G.grip = (np.mean([fing_pts[i][2][0] for i in range(4)], axis=0) * 0.5 + T2[2][0] * 0.5)
    G.knuckles = [fing_pts[i][0][0] for i in range(4)]
    return G

def _runs(parts):
    """merge each finger's consecutive segments that share a depth group into one 'run' (drawn as one plank
    with a single outline); rings and jewels ride with the run that holds the proximal segment."""
    out, segs, extras = [], {}, {}
    for (z, grp, kind, D) in parts:
        if kind == 'seg':
            segs.setdefault(D['fi'], []).append((z, grp, D))
        elif kind in ('ring', 'jewel'):
            extras.setdefault(D['fi'], []).append((kind, D))
        else:
            out.append((z, grp, kind, D))
    for fi, L in segs.items():
        L.sort(key=lambda q: q[2]['k'])
        def flush(run):
            ex = extras.get(fi, []) if any(q[2]['k'] == 0 for q in run) else []
            out.append((float(np.mean([q[0] for q in run])), run[0][1], 'run',
                        dict(segs=[q[2] for q in run], fi=fi, extras=ex)))
        run = [L[0]]
        for q in L[1:]:
            if q[1] == run[-1][1]:
                run.append(q)
            else:
                flush(run); run = [q]
        flush(run)
    return out

def _hull(P):
    P = sorted(map(tuple, P))
    if len(P) <= 2: return np.array(P)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])

# ------------------------------------------------------------------ drawing
def _capsule(c, p0, p1, w0, w1, tip=False):
    """tapered capsule from p0 (width w0) to p1 (width w1); rounded ends; a slightly pointed tip if tip."""
    d = p1 - p0; L = math.hypot(d[0], d[1])
    r0, r1 = max(w0 / 2, 0.3), max(w1 / 2, 0.3)
    if L < 1e-3:
        c.new_sub_path(); c.arc(p0[0], p0[1], max(r0, r1), 0, 2 * math.pi); return
    a = math.atan2(d[1], d[0])
    # tangent offset angle for unequal radii
    s = clamp((r0 - r1) / L, -0.95, 0.95)
    phi = math.asin(s)
    c.new_sub_path()
    c.arc(p1[0], p1[1], r1, a - math.pi / 2 - phi, a + math.pi / 2 + phi)
    c.arc(p0[0], p0[1], r0, a + math.pi / 2 + phi, a + 3 * math.pi / 2 - phi)
    c.close_path()

def _poly(c, P):
    c.move_to(*P[0])
    for p in P[1:]: c.line_to(*p)
    c.close_path()

def draw_hand3d(c, g, G, lw=1.6, glow_on=True, silhouette=0.0, alpha=1.0, jewel_glow=1.0, only=None, rim=0.0):
    """draw back-to-front: group 0 (behind the palm) -> palm -> group 2 (in front).
    only: None = everything, or dict(fingers={0..4}, kmin=0, palm=False) to re-draw a subset on top of a prop."""
    items = sorted(G.parts, key=lambda q: (q[1], q[0]))
    sil = clamp(silhouette)
    def col(cc):
        if sil <= 0: return cc[:3] + (alpha,)
        return tuple(cc[i] * (1 - sil) + SIL_C[i] * sil for i in range(3)) + (alpha,)
    lc = col(LINE_C) if sil < 0.5 else tuple(SIL_LINE[i] * sil + LINE_C[i] * (1 - sil) for i in range(3)) + (alpha,)
    rim = clamp(rim)
    if rim > 0:
        lc = tuple(lc[i] * (1 - rim) + RIM_C[i] * rim for i in range(3)) + (alpha,)
    grim = rim > 0 and glow_on and g is not None
    c.set_line_join(1)
    for (z, grp, kind, D) in items:
        if kind == 'palm':
            if only is not None and not only.get('palm', False): continue
            if only is not None and 'zh_lt' in only and not (0.0 < only['zh_lt']): continue
            _poly(c, D['hull']); c.set_source_rgba(*col(SKIN)); c.fill_preserve()
            c.set_source_rgba(*lc); c.set_line_width(lw); c.stroke()
            if grim:
                _poly(g, D['hull']); g.set_source_rgba(*RIM_C, 0.5 * rim * alpha); g.set_line_width(6 * lw); g.set_line_join(1); g.stroke()
            f = D['facing']
            if f < -0.15 and sil < 0.9:
                fc = D['face']
                c.save(); _poly(c, D['hull']); c.clip()
                _poly(c, fc); c.set_source_rgba(*col(PALM_C)); c.fill()
                m = fc
                a0, a1 = m[2] * 0.55 + m[8] * 0.45, m[5] * 0.6 + m[8] * 0.4
                c.move_to(*(m[1] * 0.5 + m[9] * 0.5)); c.curve_to(*(m[2] * 0.6 + m[9] * 0.4), *(a0), *(m[6] * 0.55 + m[3] * 0.45))
                c.set_source_rgba(*lc[:3], 0.7 * alpha); c.set_line_width(lw * 0.9); c.stroke()
                c.move_to(*(m[3] * 0.62 + m[7] * 0.38)); c.curve_to(*(m[4] * 0.6 + m[7] * 0.4), *(a1), *(m[7] * 0.85 + m[5] * 0.15))
                c.stroke()
                c.restore()
            elif f > 0.25 and sil < 0.9:
                c.save(); _poly(c, D['hull']); c.clip()
                c.set_source_rgba(*(lc[:3] + (0.3 * alpha,))); c.set_line_width(lw * 0.8)
                fc = D['face']
                w0 = (fc[0] + fc[-1]) / 2
                for k in (4, 5, 6):
                    q = fc[k]
                    c.move_to(*(w0 * 0.8 + q * 0.2)); c.line_to(*(w0 * 0.25 + q * 0.75)); c.stroke()
                c.restore()
        elif kind == 'run':
            segs = D['segs']
            if only is not None:
                if D['fi'] not in only.get('fingers', ()): continue
                segs = [s for s in segs if s['k'] >= only.get('kmin', 0)]
                # depth split against a held card's plane (hand space z, the palm side is negative)
                if 'zh_lt' in only: segs = [s for s in segs if s['zh'] < only['zh_lt']]
                if 'zh_gt' in only: segs = [s for s in segs if s['zh'] >= only['zh_gt']]
                if not segs: continue
            # one plank: outline the union, then fill each phalanx (palm-side phalanges a shade warmer)
            c.new_path()
            for s in segs: _capsule(c, s['p0'], s['p1'], s['w0'], s['w1'])
            c.set_source_rgba(*lc); c.set_line_width(2.0 * lw); c.stroke()
            if grim:
                g.new_path()
                for s_ in segs: _capsule(g, s_['p0'], s_['p1'], s_['w0'], s_['w1'])
                g.set_source_rgba(*RIM_C, 0.5 * rim * alpha); g.set_line_width(6 * lw); g.stroke()
            for s in segs:
                t = smooth((s['facing'] + 0.35) / 0.7)
                fill = tuple(PALM_C[i] * (1 - t) + SKIN[i] * t for i in range(3)) + (1,)
                c.new_path(); _capsule(c, s['p0'], s['p1'], s['w0'], s['w1'])
                c.set_source_rgba(*col(fill)); c.fill()
            for s in segs:
                f = s['facing']
                if s['nail'] and f > 0.15 and sil < 0.9:
                    p0, p1 = s['p0'], s['p1']
                    d = p1 - p0; L = math.hypot(*d) + 1e-9
                    u = d / L
                    q = p1 - u * min(L * 0.3, s['w0'] * 0.5)
                    c.save(); c.translate(q[0], q[1]); c.rotate(math.atan2(d[1], d[0]))
                    c.scale(max(min(L * 0.28, s['w0'] * 0.48), 0.5), max(s['w1'] * 0.7 * min(1, f * 1.6), 0.4))
                    c.new_sub_path(); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
                    c.set_source_rgba(*col(NAIL_C)); c.fill()
                if s['knuckle'] and f > 0.4 and sil < 0.9:
                    p0, p1 = s['p0'], s['p1']
                    d = p1 - p0; L = math.hypot(*d) + 1e-9
                    if L > s['w0'] * 0.8:
                        u = d / L; n = np.array([-u[1], u[0]])
                        q = p1 - u * s['w1'] * 0.1
                        c.move_to(*(q + n * s['w1'] * 0.26)); c.line_to(*(q - n * s['w1'] * 0.26))
                        c.set_source_rgba(*(lc[:3] + (0.5 * alpha,))); c.set_line_width(lw * 0.85); c.stroke()
            if only is not None and (not only.get('rings', True) or not any(s_['k'] == 0 for s_ in segs)):
                continue
            for (ek, E) in D['extras']:
                if ek == 'ring':
                    cc, d, w, th = E['c'], E['d'], E['w'], E['th']
                    n = np.array([-d[1], d[0]])
                    q0, q1 = cc - n * w / 2, cc + n * w / 2
                    c.set_line_cap(1)
                    c.move_to(*q0); c.line_to(*q1)
                    c.set_source_rgba(*col(PAL['gold_dk'])); c.set_line_width(th + lw * 1.2); c.stroke()
                    c.move_to(*q0); c.line_to(*q1)
                    c.set_source_rgba(*col(PAL['gold'])); c.set_line_width(th); c.stroke()
                    c.set_line_cap(0)
                else:
                    if E['vis'] < -0.05: continue
                    cc, r = E['c'], E['r'] * (0.55 + 0.45 * clamp(E['vis'] * 2))
                    c.new_sub_path(); c.arc(cc[0], cc[1], r + 2.2 * lw, 0, 2 * math.pi); c.set_source_rgba(*col(PAL['gold'])); c.fill()
                    jc = E['col']
                    if sil > 0:
                        jc = tuple(min(1.0, x * 1.25) for x in jc[:3]) + (1,)
                    c.new_sub_path(); c.arc(cc[0], cc[1], r, 0, 2 * math.pi); c.set_source_rgba(*jc[:3], alpha); c.fill()
                    c.new_sub_path(); c.arc(cc[0] - r * 0.3, cc[1] - r * 0.35, r * 0.3, 0, 2 * math.pi); c.set_source_rgba(1, 1, 1, 0.9 * alpha); c.fill()
                    if glow_on and g is not None:
                        g.new_sub_path(); g.arc(cc[0], cc[1], r * 1.5, 0, 2 * math.pi)
                        g.set_source_rgba(*jc[:3], 0.9 * jewel_glow * alpha); g.fill()


# ------------------------------------------------------------------ depth: part-ID footprint for the z-buffer
def _plane_fit(P2, z):
    A = np.c_[np.asarray(P2, float), np.ones(len(P2))]
    coef, *_ = np.linalg.lstsq(A, np.asarray(z, float), rcond=None)
    return coef

def draw_hand3d_ids(ci, G, lw=1.6, only=None, start=1, models=None):
    """Paint exactly the footprint draw_hand3d paints (same painter order, same strokes), one flat colour per
    part and no antialiasing: the frontmost part at every pixel.  Returns the depth model of each id, in the
    hand's local drawing frame: depth = 3D z toward the viewer (incl. wrist_z), local units."""
    if models is None: models = []
    items = sorted(G.parts, key=lambda q: (q[1], q[0]))
    wz = G.wrist_z

    def new(model):
        models.append(model)
        i = start + len(models) - 1
        ci.set_source_rgb(((i >> 16) & 255) / 255.0, ((i >> 8) & 255) / 255.0, (i & 255) / 255.0)
        return i

    def cap_model(s):
        return dict(kind=0, p0=s['p0'], p1=s['p1'], z0=s['a3'][2] + wz, z1=s['b3'][2] + wz,
                    w0=s['w0'] * 0.5, w1=s['w1'] * 0.5, r0=s['r3a'], r1=s['r3b'])
    ci.set_line_join(1)
    for (z, grp, kind, D) in items:
        if kind == 'palm':
            if only is not None and not only.get('palm', False): continue
            if only is not None and 'zh_lt' in only and not (0.0 < only['zh_lt']): continue
            P2, P3 = G.palm2, G.palm3
            idx_b = list(range(0, 22, 2)); idx_p = list(range(1, 22, 2)) + [22, 23, 24]
            pb = _plane_fit(P2[idx_b], P3[idx_b, 2]); pp = _plane_fit(P2[idx_p], P3[idx_p, 2])
            new(dict(kind=1, pb=pb + np.array([0, 0, wz]), pp=pp + np.array([0, 0, wz]),
                     zmin=float(P3[:, 2].min()) + wz, zmax=float(P3[:, 2].max()) + wz))
            _poly(ci, D['hull']); ci.fill_preserve(); ci.set_line_width(lw); ci.stroke()
        elif kind == 'run':
            segs = D['segs']
            if only is not None:
                if D['fi'] not in only.get('fingers', ()): continue
                segs = [s for s in segs if s['k'] >= only.get('kmin', 0)]
                if 'zh_lt' in only: segs = [s for s in segs if s['zh'] < only['zh_lt']]
                if 'zh_gt' in only: segs = [s for s in segs if s['zh'] >= only['zh_gt']]
                if not segs: continue
            for s in segs:
                new(cap_model(s))
                ci.new_path(); _capsule(ci, s['p0'], s['p1'], s['w0'], s['w1'])
                ci.fill_preserve(); ci.set_line_width(2.0 * lw); ci.stroke()
            if only is not None and (not only.get('rings', True) or not any(s_['k'] == 0 for s_ in segs)):
                continue
            for (ek, E) in D['extras']:
                if ek == 'ring':
                    cc, d, w, th = E['c'], E['d'], E['w'], E['th']
                    n = np.array([-d[1], d[0]])
                    q0, q1 = cc - n * w / 2, cc + n * w / 2
                    zr = E['c3'][2] + wz + E['r3'] * 0.85
                    new(dict(kind=2, zc=zr))
                    ci.set_line_cap(1); ci.move_to(*q0); ci.line_to(*q1); ci.set_line_width(th + lw * 1.2); ci.stroke(); ci.set_line_cap(0)
                else:
                    if E['vis'] < -0.05: continue
                    cc, r = E['c'], E['r'] * (0.55 + 0.45 * clamp(E['vis'] * 2))
                    new(dict(kind=2, zc=E['c3'][2] + wz + 1.0))
                    ci.new_sub_path(); ci.arc(cc[0], cc[1], r + 2.2 * lw, 0, 2 * math.pi); ci.fill()
    return models
