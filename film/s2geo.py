"""s2geo.py -- S2 (the flourish) in true 3D  (v11)

Every card of the flourish has a 3D pose (4 corners: world x, y and depth, stage px) every frame, and every hand
contact is solved in that hand's own 3D space:

  waterfall   two packets lie on palm-up hands (resting on whatever of the hand is under them); the stream peels off
              one packet along its palm normal, arcs up and toward the lens over his head, and settles onto the other
  wheel       the cards fly up into a disc that spins like a plate on the tip of his right forefinger: the finger
              touches the underside of the bottom card at the hub, the disc is square to the finger
  helix       the disc unspools into a helix around his body (far cards behind him, near cards in front)
  snake       the cards come round the front of his body into a ribbon whose end cards are pinched by the outer edge
              (thumb behind, fingers in front); the ribbon bows toward the lens so it passes in front of his head
  clap        the hands let go, turn palm to palm and squeeze the ribbon into a deck between flat palms
  blizzard    the deck bursts toward the lens, sliding out between the palms before it spreads
  home        each card flies back in an arc in front of him and lands on a deck lying on his left palm (dropping
              onto it along the palm normal); the right forefinger taps the top card.
"""
import math
import numpy as np
from core import seg, clamp, lerp, key, ease_io, ease_in, ease_out, back_out, smooth
import hand as HD
import grip as GR
import zbuf as ZB
import conjurer as CJ
from cards import CW, CH

NC = 40
SC = 0.74                    # card draw scale in S2
DLW = 0.45                   # one card's thickness in a packet/deck (stage px)
FS = [(0.02, 0.03, 0.02), (0.03, 0.04, 0.02), (0.05, 0.06, 0.03), (0.08, 0.08, 0.04)]

# ------------------------------------------------------------------ hand shapes of the flourish
# the tray: a palm-up hand that a packet can lie on (fingers almost straight, a little cupped)
TRAY = HD._hs([(0.10, 0.12, 0.06), (0.08, 0.10, 0.05), (0.10, 0.12, 0.06), (0.14, 0.15, 0.08)], 0.35, 0.2, 0.45, (0.05, 0.1, 0.1), 0.1)
# the snake's end-card pinch: the card's outer edge flat against the palm side of the fingers, thumb on its back
SNAKE_HW, SNAKE_HH = CW * SC * 1.25 / 2 / SC, CH * SC * 1.25 / 2 / SC       # hand units at hand scale 1 (= 62.5, 87.5)
SNK_HS, SNK = GR.display_grip(FS, tilt=0.04, pad_ab=(55.0, 8.0), thick=0.8, card_c=(100.0, -42.0),
                              card_hw=SNAKE_HW, card_hh=SNAKE_HH)
def _thumb(base, F, pad, lift):
    td, _ = GR.thumb_ik(GR.THUMB_BASE, F['n'], F['d_front'] + lift, pad, F['e_a'], F['e_b'])
    hs = dict(base); hs['tdirs'] = td; hs['tw'] = 1.0
    return hs
SNK_OPEN = _thumb(SNK_HS, SNK, (60.0, 16.0), 22.0)                         # thumb held open for the card to slide in
SNK_OPEN['f'] = SNK_HS['f'] - 0.05
FLAT = HD.SHAPES['flat']

# ------------------------------------------------------------------ small 3D helpers
def hand_pt(P, G, p3):
    """screen-local 3D point relative to the wrist (G's a3/b3 space) -> world (x, y, depth)"""
    q, _ = G.proj(np.asarray(p3, float))
    xy = CJ.local_to_screen(P, q)
    return np.array([xy[0], xy[1], (p3[2] + G.wrist_z) * P['s']])

def hand_dir(P, G, p3, d3):
    a = hand_pt(P, G, p3); b = hand_pt(P, G, np.asarray(p3, float) + np.asarray(d3, float) * 5.0)
    v = b - a
    return v / (np.linalg.norm(v) + 1e-12)

def unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)

def frame_pose(C, U, V):
    return ZB.pose_from_frame(C, U, V)

def pose_center(ps):
    return ps['Q'].mean(0)

def translate(ps, d):
    return dict(Q=ps['Q'] + np.asarray(d, float)[None])

def rot_axis(v, k, a):
    k = unit(k)
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1 - math.cos(a))

def card_frame(ps):
    """(C, e1, e2, n, hu, hv) of a pose"""
    C, R, hu, hv = ZB._fit(ps['Q'])
    return C, R[:, 0], R[:, 1], R[:, 2], hu, hv

# ------------------------------------------------------------------ a deck lying on a hand
def deck_frame(P, side, G=None, center=(80.0, 0.0), rot=0.0, scale=SC):
    """frame (hand space) of a deck lying on the palm side of a hand, resting on what is under it"""
    G = G or ZB.hand_geom(P, side)
    u = G.scale * P['s']
    hw, hh = CW * scale / 2 / u, CH * scale / 2 / u
    n = np.array([0.0, 0.0, -1.0])
    ca, sa = math.cos(rot), math.sin(rot)
    e2 = np.array([ca, sa, 0.0]); e1 = np.array([-sa, ca, 0.0])
    o = np.array([center[0], center[1], 0.0])
    h = GR.rest_height(G, o, e1, e2, n, hw, hh)
    return dict(G=G, side=side, o=o + n * (h + 0.6), e1=e1, e2=e2, n=n, hw=hw, hh=hh, u=u)

def deck_card(P, F, k, lift=0.0, dl=DLW):
    """card k (0 = bottom) of a deck in frame F, face up; lift in stage px along the palm normal"""
    C = F['o'] + F['n'] * ((k * dl + lift) / F['u'])
    return ZB.pose_hand(P, F['G'], C, F['e1'] * F['hw'], F['e2'] * F['hh'], face_dir=F['n'])

def deck_normal_world(P, F):
    return hand_dir(P, F['G'], GR.from_hs(F['G'], F['o']), GR.from_hs(F['G'], F['n']))

def align_to(ps, T):
    """the same card turned 180 degrees in its own plane if its width axis points against T (faces stay faces)"""
    Q = ps['Q']
    U = (Q[1] + Q[2] - Q[0] - Q[3])
    if U @ np.asarray(T, float) < 0:
        return dict(Q=Q[[2, 3, 0, 1]])
    return ps

# ------------------------------------------------------------------ waterfall
def stream_path(TA, TB, nA, nB, lift=330.0, bulge=120.0):
    """3D cubic from the top of packet A to the top of packet B: leaves along A's palm normal, comes down along B's"""
    a, b = pose_center(TA), pose_center(TB)
    side = unit(np.array([b[0] - a[0], b[1] - a[1], 0.0]))
    q0 = a; q3 = b
    q1 = a + nA * lift + side * 70 + np.array([0, 0, bulge])
    q2 = b + nB * lift - side * 70 + np.array([0, 0, bulge])
    return q0, q1, q2, q3

def bez(q, u):
    q0, q1, q2, q3 = q
    p = (1 - u) ** 3 * q0 + 3 * (1 - u) ** 2 * u * q1 + 3 * (1 - u) * u * u * q2 + u ** 3 * q3
    d = 3 * (1 - u) ** 2 * (q1 - q0) + 6 * (1 - u) * u * (q2 - q1) + 3 * u * u * (q3 - q2)
    return p, d

def stream_card(q, u, TA, TB, sc=SC):
    p, d = bez(q, u)
    V = unit(d)
    U0 = np.cross(np.array([0.0, 0.0, 1.0]), V)
    if np.linalg.norm(U0) < 1e-6: U0 = np.array([1.0, 0.0, 0.0])
    U0 = unit(U0)
    r = u * 2 * math.pi
    U = U0 * math.cos(r) + np.cross(V, U0) * math.sin(r)
    hw, hh = CW * sc / 2, CH * sc / 2
    ps = frame_pose(p, U * hw, V * hh)
    # at the packets the card lies flat on the packet: it lifts off along the palm normal before it turns
    wA = 1 - smooth(clamp((u - 0.02) / 0.13))
    wB = smooth(clamp((u - 0.85) / 0.13))
    if wA > 0:
        TAo = translate(TA, p - pose_center(TA))
        ps = ZB.pose_blend(ps, TAo, wA)
    if wB > 0:
        TBo = translate(TB, p - pose_center(TB))
        ps = ZB.pose_blend(ps, TBo, wB)
    return ps

# ------------------------------------------------------------------ the plate-spin wheel
def index_tip(P, G):
    """the right forefinger's tip: world point at the very end of the finger, and the finger's world direction"""
    s = [d for d in G.segs3 if d['fi'] == 0 and d['k'] == 2][0]
    a3, b3 = np.asarray(s['a3'], float), np.asarray(s['b3'], float)
    dl = unit(b3 - a3)
    tip3 = b3 + dl * s['r3b']
    return hand_pt(P, G, tip3), hand_dir(P, G, b3, dl), s['r3b'] * P['s']

def disc_frame(P, G=None):
    G = G or ZB.hand_geom(P, 1)
    tip, N, r = index_tip(P, G)
    e1 = np.cross(N, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(e1) < 1e-6: e1 = np.array([1.0, 0.0, 0.0])
    e1 = unit(e1); e2 = np.cross(N, e1)
    hub = tip + N * 0.6
    # the plate rests on whatever of the hand is highest under it (while the other fingers are still curling away
    # from the forefinger, a knuckle can be up there with the tip)
    caps = GR.capsules(G)
    pts, rr = [], []
    for (a, b, ra, rb, fi, k) in caps:
        if fi == 0 and k == 2: continue
        for t_ in np.linspace(0, 1, 6):
            pts.append(a + (b - a) * t_); rr.append(ra + (rb - ra) * t_)
    xy, z = ZB.hand_to_world(P, G, np.array(pts))
    Wp = np.c_[xy, z] - hub
    h = Wp @ N + np.array(rr) * G.scale * P['s']
    rad = np.linalg.norm(Wp - np.outer(Wp @ N, N), axis=1)
    sel = rad < 170.0
    if sel.any():
        hub = hub + N * max(0.0, float(h[sel].max()) + 0.6)
    return dict(hub=hub, N=N, e1=e1, e2=e2)

def disc_card(D, i, op, rot, sc=SC, dh=0.42):
    a = 2 * math.pi * i / NC * op + rot
    rh = D['e1'] * math.cos(a) + D['e2'] * math.sin(a)
    th = -D['e1'] * math.sin(a) + D['e2'] * math.cos(a)
    sw = sc * (1.0 + 0.5 * clamp(op))
    r = CH * sw * 0.4 * clamp(op, 0.0, 1.2)
    C = D['hub'] + rh * r + D['N'] * (i * dh)
    return frame_pose(C, th * CW * sw / 2, rh * CH * sw / 2)

# ------------------------------------------------------------------ helix (6-8)
HELIX_RD = 300.0             # depth radius of the helix (stage px)

def helix_th(i, lt):
    return i / NC * 4 * math.pi + (lt - 6.0) * 3.2

def helix_y(i, lt):
    u0 = i / NC
    return 130 + u0 * 800 + 18 * math.sin(lt * 4 + u0 * 6)

def helix_R(i):
    return 425 - 60 * abs(i / NC - 0.5)

def helix_card(P, i, lt, th=None, sc=SC, yy=None):
    th = helix_th(i, lt) if th is None else th
    cx = P['x'] + 10
    yy = helix_y(i, lt) if yy is None else yy
    R = helix_R(i)
    z = math.sin(th)
    x = cx + R * math.cos(th)
    return ZB.pose_card(x, yy, -0.25 * math.sin(th), sc * (1 + 0.22 * z), flip=th + math.pi / 2, z=HELIX_RD * z)

# ------------------------------------------------------------------ the curtain (7.3-8.7): the helix unwinds to the front
CURTAIN_W = 640.0

def curtain_th(P, i):
    """the front angle of the helix's cylinder where card i's place in the curtain is"""
    uu = i / (NC - 1)
    ca = clamp((uu - 0.5) * CURTAIN_W / helix_R(i), -0.97, 0.97)
    return math.acos(ca)                       # sin > 0: the near side

def curtain_y(i, lt):
    uu = i / (NC - 1)
    return 268 - 46 * math.sin(math.pi * uu) + 12 * math.sin(lt * 5.0 + uu * 6.0)

def curtain_card(P, i, lt, sc=SC):
    """card i standing in the curtain in front of him: on the near side of the helix's cylinder, upright, facing us"""
    th = curtain_th(P, i)
    cx = P['x'] + 10
    R = helix_R(i)
    z = math.sin(th)
    uu = i / (NC - 1)
    return ZB.pose_card(cx + R * math.cos(th), curtain_y(i, lt), (uu - 0.5) * 0.35 + 0.04 * math.sin(lt * 3 + uu * 5),
                        sc * (1 + 0.22 * z), flip=math.pi, z=HELIX_RD * z)

# ------------------------------------------------------------------ snake ribbon (8-10)
def snake_end_pose(P, side, G=None, slide=0.0):
    """the ribbon's end card in a hand's edge pinch (hand space -> world); slide: toward the ribbon (stage px)"""
    G = G or ZB.hand_geom(P, side)
    u = G.scale * P['s']
    n, ea, eb = SNK['n'], SNK['e_a'], SNK['e_b']
    # the card's size is fixed on stage: convert to this hand's units
    hw = CW * SC * 1.25 / 2 / u; hh = CH * SC * 1.25 / 2 / u
    C = SNK['C'] + (-eb) * (slide / u) + eb * (SNAKE_HW - hw)       # keep the pinched (thumb-side) edge in place
    C = C + ea * 7.0                     # seated a little up the fingers: its lower corner clears the ball of the thumb
    U = eb * hw; V = -ea * hh
    h = GR.rest_height(G, C, unit(U), unit(V), n, hw, hh, exclude=(4,))
    if h > -0.6:
        C = C + n * (h + 0.6)
    return ZB.pose_hand(P, G, C, U, V, face_dir=-n)

def _ribbon_c(uu, lt, a, b, amp, bow, zb=(None, None), ylim=None, hh=0.0):
    """centre of the ribbon at uu: the straight line between the end cards and the travelling wave (quiet near the
    ends).  Depth: near each end the ribbon runs behind the arm that holds it (zb: the depth it must stay behind),
    then bows toward the lens through the middle.  Height: past the ends it is kept above the arms (ylim(x) -> the
    highest arm surface under x), so it never crosses an arm's depth where it overlaps the arm."""
    base = a + (b - a) * uu
    ph = 2 * math.pi * (1.25 * uu - 1.15 * (lt - 8.0))
    env = math.sin(math.pi * uu) ** 1.5
    y = base[1] + amp * env * math.sin(ph)
    m = min(uu, 1 - uu)
    zt = base[2] - 10.0
    z_end = zb[0] if uu < 0.5 else zb[1]
    if z_end is not None: zt = min(zt, z_end)
    w = smooth(clamp((m - 0.12) / 0.09))
    z = zt * (1 - w) + max(bow * math.sin(math.pi * uu), zt) * w
    if ylim is not None:
        # only while the ribbon is crossing the arm's depth (behind the hand -> in front of the arms) must it stay
        # above the arm on screen; once it is in front it may pass over the arm
        wc = smooth(clamp((m - 0.04) / 0.05)) * (1 - smooth(clamp((m - 0.17) / 0.06)))
        if wc > 0:
            yl = ylim(base[0]) - hh - 6.0
            if y > yl: y = y - wc * (y - yl)
    return np.array([base[0], y, z]), ph

def snake_card(i, lt, EL, ER, amp_t=None, bow=90.0, zb=(None, None), ylim=None):
    """card i of the ribbon between the end-card poses EL and ER (world)"""
    uu = i / (NC - 1)
    a, b = pose_center(EL), pose_center(ER)
    span = float(np.linalg.norm((b - a)[:2]))
    amp = min(170.0, span * 0.12) * seg(lt, 8.1, 8.5) if amp_t is None else amp_t
    hw, hh = CW * SC * 1.25 / 2, CH * SC * 1.25 / 2
    rc = lambda q: _ribbon_c(q, lt, a, b, amp, bow, zb, ylim, hh)
    C, ph = rc(uu)
    C1, _ = rc(min(uu + 0.01, 1.0)); C0, _ = rc(max(uu - 0.01, 0.0))
    T = C1 - C0
    T = unit(T) if np.linalg.norm(T) > 1e-6 else np.array([1.0, 0.0, 0.0])
    # upright card, its width along the ribbon, rolled about its long axis by the wave (flat near the hands)
    Vd = unit(np.cross(T, np.array([0.0, 0.0, 1.0])))
    if Vd[1] < 0: Vd = -Vd
    m = min(uu, 1 - uu)
    fl = 0.4 * math.sin(ph * 0.5) * smooth(clamp((m - 0.08) / 0.15))
    U = rot_axis(T, Vd, fl)
    ps = frame_pose(C, U * hw, Vd * hh)
    # the cards next to the ends lean into the end cards' orientation
    wl = 1 - smooth(clamp(uu / 0.08)); wr = smooth(clamp((uu - 0.92) / 0.08))
    if wl > 0: ps = ZB.pose_blend(ps, translate(EL, C - pose_center(EL)), wl)
    if wr > 0: ps = ZB.pose_blend(ps, translate(ER, C - pose_center(ER)), wr)
    return ps

def arm_top(P, sides=(-1, 1)):
    """ylim(x): the highest (smallest y) surface of the arms under screen x (stage px), for the ribbon to clear"""
    X, Y = [], []
    for sd in sides:
        pts, hw, z, kc, S = CJ.arm_axis(P, sd)
        sp = np.array([CJ.local_to_screen(P, q) for q in pts])
        d = np.gradient(sp, axis=0)
        k = np.sqrt(1 + (d[:, 1] / np.maximum(np.abs(d[:, 0]), 1e-3)) ** 2)
        k = np.minimum(k, 3.0)
        X.append(sp[:, 0]); Y.append(sp[:, 1] - hw * P['s'] * k)
    X = np.concatenate(X); Y = np.concatenate(Y)
    hwc = CW * SC * 1.25 / 2 + 8.0
    def ylim(x):
        sel = np.abs(X - x) < hwc + 30.0
        return float(Y[sel].min()) if sel.any() else 1e9
    return ylim

# ------------------------------------------------------------------ arms and hands as colliders (world)
def colliders(P, sides=(-1, 1), hands=True, arms=True):
    """[(a, b, ra, rb)] world capsules (x, y, depth; stage px) of the drawn arms (sleeve tube and forearm) and of the
    finger/thumb phalanges and the palm"""
    out = []
    for sd in sides:
        if arms:
            pts, hw, z, kc, S = CJ.arm_axis(P, sd)
            sp = np.array([CJ.local_to_screen(P, q) for q in pts])
            for j in range(len(pts) - 1):
                out.append((np.r_[sp[j], z[j] * P['s']], np.r_[sp[j + 1], z[j + 1] * P['s']], hw[j] * P['s'], hw[j + 1] * P['s']))
        if hands:
            G = ZB.hand_geom(P, sd)
            u = G.scale * P['s']
            caps = GR.capsules(G)
            pts = np.array([c[0] for c in caps] + [c[1] for c in caps])
            xy, z = ZB.hand_to_world(P, G, pts)
            W = np.c_[xy, z]; n = len(caps)
            for j, c in enumerate(caps):
                out.append((W[j], W[n + j], c[2] * u, c[3] * u))
            # the palm as two fat capsules through its slab
            pc = GR.palm_points(G, 5, 'palm'); pb = GR.palm_points(G, 5, 'back')
            mid = (pc.mean(0) + pb.mean(0)) / 2
            for (p, q) in (((8.0, 14.0, 0.0), (70.0, 14.0, 0.0)), ((8.0, -14.0, 0.0), (70.0, -14.0, 0.0))):
                xy2, z2 = ZB.hand_to_world(P, G, np.array([p, q]) + np.array([0.0, 0.0, mid[2]]))
                out.append((np.r_[xy2[0], z2[0]], np.r_[xy2[1], z2[1]], 18.0 * u, 18.0 * u))
    return out

def _cap_pen_pts(pts, caps):
    A = np.array([c[0] for c in caps]); B = np.array([c[1] for c in caps])
    ra = np.array([c[2] for c in caps]); rb = np.array([c[3] for c in caps])
    AB = B - A; L2 = (AB * AB).sum(-1) + 1e-12
    t = np.clip(((pts[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None], 0, 1)
    Qp = A[None] + t[..., None] * AB[None]
    dv = pts[:, None, :] - Qp
    d = np.linalg.norm(dv, axis=-1)
    return (ra[None] + (rb - ra)[None] * t) - d, dv / np.maximum(d, 1e-9)[..., None]

def push_out(ps, caps, margin=1.5, iters=5):
    """a free card touched by an arm or a hand is pushed aside (never through it)"""
    if not caps: return ps
    Q = ps['Q']
    uu, vv = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 9))
    uu = uu.ravel(); vv = vv.ravel()
    off = np.zeros(3)
    for _ in range(iters):
        pts = ((1 - uu) * (1 - vv))[:, None] * Q[0] + (uu * (1 - vv))[:, None] * Q[1] + (uu * vv)[:, None] * Q[2] + ((1 - uu) * vv)[:, None] * Q[3] + off
        pen, nd = _cap_pen_pts(pts, caps)
        j = np.unravel_index(int(np.argmax(pen)), pen.shape)
        if pen[j] < -margin: break
        off = off + nd[j] * (pen[j] + margin + 0.25)
    if not off.any(): return ps
    return dict(Q=Q + off[None])

def _pose_pen(Q, caps, off, n=(9, 11)):
    uu, vv = np.meshgrid(np.linspace(0, 1, n[0]), np.linspace(0, 1, n[1]))
    uu = uu.ravel(); vv = vv.ravel()
    pts = ((1 - uu) * (1 - vv))[:, None] * Q[0] + (uu * (1 - vv))[:, None] * Q[1] + (uu * vv)[:, None] * Q[2] + ((1 - uu) * vv)[:, None] * Q[3] + off
    pen, _ = _cap_pen_pts(pts, caps)
    return float(pen.max())

def push_dir(ps, caps, d, margin=2.0, smax=260.0):
    """the least shift along d that takes the card clear of every collider (d points away from them all)"""
    if not caps: return ps
    Q = ps['Q']; d = unit(np.asarray(d, float))
    if _pose_pen(Q, caps, 0.0) < -margin: return ps
    lo, hi = 0.0, smax
    if _pose_pen(Q, caps, d * hi) >= -margin: return dict(Q=Q + d * hi)
    for _ in range(14):
        mid = (lo + hi) / 2
        if _pose_pen(Q, caps, d * mid) < -margin: hi = mid
        else: lo = mid
    return dict(Q=Q + d * hi)

# ------------------------------------------------------------------ the clap deck and the burst
def clap_deck_card(i, ctr, dz, tilt=0.0, sc=SC * 1.25):
    """card i of the deck squeezed between the palms: face to us, held by its long edges, stacked in depth"""
    C = np.array([ctr[0], ctr[1], ctr[2] + (i - (NC - 1) / 2) * dz])
    U = np.array([1.0, 0.0, 0.0]) * (CW * sc / 2)
    V = np.array([math.sin(tilt), math.cos(tilt), 0.0]) * (CH * sc / 2)
    return frame_pose(C, U, V)

def _bz(i_):
    r_ = (i_ * 0.6180339887) % 1.0; q_ = (i_ * 0.7548776662) % 1.0; w_ = (i_ * 0.5698402910) % 1.0
    th_ = r_ * 2 * math.pi
    sp_ = 1500 + 1400 * q_
    vz_ = 300 + 2600 * w_ ** 1.3
    return np.array([math.cos(th_) * sp_, math.sin(th_) * sp_ * 0.8 - 500, vz_]), 9 * (q_ - 0.5), 14 * (r_ - 0.5)

def project_pose(ps, z0=0.0, f_=1500.0):
    """true 3D pose (x, y, Z) -> the blizzard's camera-like projection about the frame centre (Z relative to z0)"""
    Q = ps['Q'].copy()
    den = f_ - (Q[:, 2] - z0)
    m = f_ / np.maximum(den, 160.0)
    Q[:, 0] = 960 + (Q[:, 0] - 960) * m
    Q[:, 1] = 540 + (Q[:, 1] - 540) * m
    return dict(Q=Q), float(np.min(den))

def burst_card(i, tau, D0):
    """card i, tau seconds after the clap: starts as clap-deck card D0 (true 3D), slides out toward the lens between
    the palms (no sideways motion for the first instants), then flies"""
    v, wa, wf = _bz(i)
    kd = 2.2
    dmp = (1 - math.exp(-kd * tau)) / kd
    ramp = smooth(clamp(tau / 0.14))
    C0 = pose_center(D0)
    C = C0 + np.array([v[0] * dmp * ramp, v[1] * dmp * ramp + 380 * tau * tau * ramp, v[2] * dmp])
    Cc, e1, e2, n, hu, hv = card_frame(D0)
    a1 = wa * tau; a2 = wf * tau
    e1 = rot_axis(e1, np.array([0.0, 0.0, 1.0]), a1); e2 = rot_axis(e2, np.array([0.0, 0.0, 1.0]), a1)
    e1 = rot_axis(e1, e2, a2)
    return frame_pose(C, e1 * hu, e2 * hv)
