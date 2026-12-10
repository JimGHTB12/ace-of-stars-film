"""act.py -- acting helpers for the Conjurer: hand-shape keys and the dynamics layer.

dynamics(): every frame is a pure function of time, so overlapping action is computed by re-evaluating the pose
over the last ~0.8 s and running damped springs along that history:
  * wrist drag      -- the hand trails the forearm like a flag, then whips through (hand_dyn)
  * finger breaking -- each finger is a slightly slower spring than the hand: the wave runs index -> pinky,
                       decomposed into flexion and fan for the hand's current 3D turn (fo / lat)
  * sleeve tails    -- the hanging tail of each sleeve swings and settles (sleeve_dyn)
  * hat and beard   -- follow the head (hat_lag, beard_lag)
  * idle life       -- fingers ripple in a wave while the hand holds a pose (ripL / ripR amplitude)
"""
import math
import numpy as np
from core import clamp, lerp, EASES, seg, FPS
import hand as HD
from conjurer import arm_geom, head_point, local_to_screen, hand_state, _nearest, cuff_index

# ------------------------------------------------------------------ hand-shape keys
def hkey(t, keys):
    """keys: [(time, shape, ease?)] where shape is a name, a dict, or (a, b, mix). Returns a shape dict."""
    def S(v):
        if isinstance(v, str): return HD.SHAPES[v]
        if isinstance(v, tuple): return HD.blend(*v)
        return v
    if t <= keys[0][0]: return S(keys[0][1])
    for i in range(1, len(keys)):
        k0, k1 = keys[i - 1], keys[i]
        if t <= k1[0]:
            e = EASES[k1[2] if len(k1) > 2 else 'io']
            return HD.blend(S(k0[1]), S(k1[1]), e(seg(t, k0[0], k1[0])))
    return S(keys[-1][1])

def wave(t, amp, f=0.8, ph=0.75, n=4):
    """a ripple running across the fingers"""
    return np.array([amp * math.sin(2 * math.pi * f * t - ph * i) for i in range(n)])

# ------------------------------------------------------------------ springs
def _angle(v):
    return math.atan2(v[1], v[0])

def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def _track(A, dt, f, z, air=0.0, sub=3):
    """follower of anchor path A (M,2) sampled every dt; starts riding the anchor; returns final position."""
    w = 2 * math.pi * f; k = w * w; cr = 2 * z * w
    x = A[0].copy()
    va0 = (A[1] - A[0]) / dt
    v = va0.copy()
    h = dt / sub
    for j in range(1, len(A)):
        a0, a1 = A[j - 1], A[j]
        va = (a1 - a0) / dt
        for s in range(sub):
            a = a0 + (a1 - a0) * ((s + 1) / sub)
            acc = k * (a - x) - cr * (v - va) - air * v
            v = v + acc * h
            x = x + v * h
    return x

FING_F = (3.1, 2.75, 2.45, 2.2)

def dynamics(pfn, lt, P, hat=1.0, sleeve=1.0, beard=1.0, hands=1.0, W=0.8, dt=1.0 / 40):
    """add overlapping action to pose P (the pose at lt). pfn(t) -> pose (or tuple (pose, ...), or None)."""
    M = int(round(W / dt)) + 1
    s0 = max(P['s'], 1e-3)
    hist = []
    last = P
    for j in range(M):
        tau = lt - (M - 1 - j) * dt
        if j == M - 1:
            Q = P
        else:
            Q = pfn(tau)
            if isinstance(Q, tuple): Q = Q[0]
            if Q is None or Q['s'] < 0.01: Q = last
        last = Q
        hist.append(Q)
    def stage(Q, p):
        return local_to_screen(Q, p) / s0
    # ---- anchors along the history
    HT, CH = [], []
    T_ = {-1: [], 1: []}; F_ = {-1: [], 1: []}; K_ = {-1: []}; K_[1] = []
    for Q in hist:
        HT.append(head_point(Q, (0, -160)) / s0)
        CH.append(head_point(Q, (44, 60)) / s0)
        for sd in (-1, 1):
            sh, E, T, C, ha = arm_geom(Q, sd)
            T_[sd].append(stage(Q, T))
            Lh = 190.0
            F_[sd].append(stage(Q, T + np.array([math.cos(ha), math.sin(ha)]) * Lh))
            ke, kc = cuff_index(Q, sd, C, E, T)
            K_[sd].append(stage(Q, C[kc]))
    HT = np.array(HT); CH = np.array(CH)
    f = P['face']; r = P['rot']
    cr_, sr_ = math.cos(-r), math.sin(-r)
    def loc(v):
        x, y = v[0] * cr_ - v[1] * sr_, v[0] * sr_ + v[1] * cr_
        return np.array([x * f, y]) * (s0 / max(P['s'], 1e-3))
    # ---- hat + beard
    if hat > 0:
        d = _track(HT, dt, 1.7, 0.28, air=3.0) - HT[-1]
        lh = np.clip(loc(d) * 1.25 * hat, -170, 170)
        P['hat_lag'] = (P['hat_lag'][0] + lh[0], P['hat_lag'][1] + lh[1] * 0.6)
    if beard > 0:
        d = _track(CH, dt, 2.4, 0.32, air=2.0) - CH[-1]
        lb = np.clip(loc(d) * 0.9 * beard, -90, 90)
        P['beard_lag'] = (P['beard_lag'][0] + lb[0], P['beard_lag'][1] + lb[1] * 0.6)
    for sd in (-1, 1):
        k = 'L' if sd < 0 else 'R'
        # ---- sleeve tail
        if sleeve > 0:
            K = np.array(K_[sd])
            d = _track(K, dt, 1.55, 0.24, air=3.5) - K[-1]
            ls = np.clip(loc(d) * 1.15 * sleeve, -150, 150)
            q = P.get('sleeve_dyn' + k, (0.0, 0.0))
            P['sleeve_dyn' + k] = (q[0] + ls[0], q[1] + ls[1])
        if hands <= 0:
            continue
        # ---- wrist drag and finger succession
        T = np.array(T_[sd]); F = np.array(F_[sd])
        Tn = T[-1]
        base = _angle(F[-1] - Tn)
        xh = _track(F, dt, 3.2, 0.42, air=14.0)
        dh = _wrap(_angle(xh - Tn) - base)
        dh = clamp(dh * hands * P.get('drag' + k, 1.0), -1.15, 1.15)
        P['hand_dyn' + k] = P.get('hand_dyn' + k, 0.0) + dh * f
        rel = []
        for i in range(4):
            xi = _track(F, dt, FING_F[i], 0.33, air=17.0)
            di = _wrap(_angle(xi - Tn) - base)
            rel.append(clamp((di * hands * P.get('drag' + k, 1.0) - dh) * 1.6, -1.0, 1.0) * f)
        rel = np.array(rel)
        # decompose an in-plane finger rotation into flexion / fan for the hand's current turn
        sh, E, Tl, C, ha = arm_geom(P, sd)
        hs, roll, pitch = hand_state(P, sd)
        R = HD._rot(ha, pitch, roll)
        my = 1.0 if sd > 0 else -1.0
        perp = np.array([-math.sin(ha), math.cos(ha)])
        pd = (R @ np.array([0.0, 0.0, -1.0]))[:2]
        ad = (R @ np.array([0.0, my, 0.0]))[:2]
        flex = rel * float(perp @ pd)
        lat = rel * float(perp @ ad)
        rip = P.get('rip' + k, 0.0)
        if rip:
            rf = P.get('ripf' + k, P.get('ripf', 0.85))
            flex = flex + wave(lt, rip, f=rf)
            lat = lat + wave(lt + 0.4, rip * 0.35, f=rf * 0.7)
        fo = P.get('fo' + k)
        P['fo' + k] = np.clip((np.zeros(4) if fo is None else np.asarray(fo, float)) + flex, -1.2, 1.4)
        la = P.get('lat' + k)
        P['lat' + k] = np.clip((np.zeros(4) if la is None else np.asarray(la, float)) + lat, -0.45, 0.45)
    return P

# ------------------------------------------------------------------ authoring helpers
def palm_roll(theta, n, pitch=0.0):
    """roll that turns the palm toward direction n=(x, y, z) (local drawing frame, y down, z toward the viewer)
    for a hand whose long axis points at screen angle theta."""
    n = np.asarray(n, float); n = n / (np.linalg.norm(n) + 1e-9)
    ct, st = math.cos(-theta), math.sin(-theta)
    nx, ny, nz = ct * n[0] - st * n[1], st * n[0] + ct * n[1], n[2]
    cp, sp = math.cos(-pitch), math.sin(-pitch)
    nx, nz = cp * nx - sp * nz, sp * nx + cp * nz
    return math.atan2(ny, -nz)

def hand_angle(P, side):
    return arm_geom(P, side)[4]

def unwrap_to(a, ref):
    """pick the representative of angle a closest to ref (so keyed rolls never spin the long way round)"""
    return ref + _wrap(a - ref)

def aim(P, side, ang):
    """set the wrist bend so the hand's long axis points at local screen angle ang"""
    k = 'L' if side < 0 else 'R'
    P['hand' + k] = 0.0
    base = arm_geom(P, side)[4] - P.get('hand_dyn' + k, 0.0)
    P['hand' + k] = _wrap(ang - base)
    return base

def turn(P, side, n, pitch=None):
    """turn the palm toward direction n (local frame), keeping the current long-axis angle"""
    k = 'L' if side < 0 else 'R'
    if pitch is not None: P['pitch' + k] = pitch
    P['roll' + k] = palm_roll(arm_geom(P, side)[4], n, P.get('pitch' + k, 0.0) or 0.0)

def nkey(t, keys):
    """key a palm-normal direction (normalised after interpolation)"""
    from core import key
    v = np.array(key(t, keys), float)
    return v / (np.linalg.norm(v) + 1e-9)

def succession(t, t0, dur, amt, step=1.0 / 24, order=(0, 1, 2, 3)):
    """finger-by-finger lag on a close/open: finger j reaches the shape `step*j` later (offsets in flexion)"""
    out = np.zeros(4)
    for j, i in enumerate(order):
        a = seg(t, t0, t0 + dur)
        b = seg(t, t0 + step * j, t0 + dur + step * j)
        out[i] = amt * (a - b)
    return out


def pose_mix(Pa, Pb, w):
    """in-between two pose dicts: numbers and numeric tuples interpolate, anything else (hand shapes, flags)
    switches at the middle.  Keys only one side has are kept from that side."""
    if w <= 0.0: return dict(Pa)
    if w >= 1.0: return dict(Pb)
    out = dict(Pb)
    for k_, a in Pa.items():
        if k_ not in Pb:
            out[k_] = a; continue
        b = Pb[k_]
        if isinstance(a, bool) or isinstance(b, bool):
            out[k_] = a if w < 0.5 else b
        elif isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
            out[k_] = a + (b - a) * w
        elif isinstance(a, (tuple, list, np.ndarray)) and isinstance(b, (tuple, list, np.ndarray)) and len(a) == len(b) \
                and all(isinstance(q, (int, float, np.floating)) for q in a) and all(isinstance(q, (int, float, np.floating)) for q in b):
            v = np.array(a, float) + (np.array(b, float) - np.array(a, float)) * w
            out[k_] = v if isinstance(b, np.ndarray) else tuple(v)
        else:
            out[k_] = a if w < 0.5 else b
    return out
