"""s3geo.py -- v11: the deck shot (S3) in true 3D.

The deck is a stack of real card quads held in the right hand's display grip (fingers flat behind it, the thumb on
its face, solved by grip.py); the rising card slides inside the stack; the left hand's contacts -- the forefinger on
the rising card's top edge, the flat hand pressing it home, the slam on the deck, the drum of fingertips -- are solved
against the cards' exact 3D edges with the checker's own measure; the cards squirted out by the slam leave the stack
sideways, inside its thickness, then tumble toward the lens; the Ace (a drawn character) has a 3D proxy (its card and
its legs) that is lifted clear of any hand it stands on.
"""
import math
import numpy as np
from core import clamp, seg, smooth, ease_io, lerp
import hand as HD
import grip as GR
import conjurer as CJ
import zbuf as ZB
from cards import CW, CH
from act import aim, turn
import s2geo as S2G

# ---- the deck in the right hand
DN = 7                                            # cards in the deck
DL = 1.1                                          # one card's thickness (hand units)
HW, HH = 47.6, 66.6                               # the deck's half sizes in hand units (DECK_SC on stage at s = 1.45)
# the deck sits high in the hand so no fingertip stands above its top edge (only the long middle finger's tip, curled
# at its last two joints, peeks a few px over it); the thumb lies across the face just above the bottom edge
FS = [(0.04, 0.05, 0.03), (-0.05, 0.25, 0.25), (0.07, 0.08, 0.04), (0.10, 0.10, 0.05)]
PAD = (64.0, 22.0); CC = (126.0, 2.0)
GRIP_HS, GRIP = GR.display_grip(FS, tilt=0.04, pad_ab=PAD, thick=DN * DL, card_c=CC, card_hw=HW, card_hh=HH)
RISE_J = DN - 1.5                                 # the rising card slides between the front card and the next


def u2px(P, G):
    return G.scale * P['s']


def card_hs(j, rise=0.0):
    """card j of the deck (0 = back ... DN-1 = front) in hand space: centre, U, V (the card's top edge toward the
    fingertips), and the face direction (the faces look back at the palm: the audience sees the backs)"""
    n, ea = GRIP['n'], GRIP['e_a']
    C = GRIP['C'] + n * ((j + 0.5) * DL) + ea * rise
    return C, GRIP['U'], -GRIP['V'], -n


def deck_centre(P, G):
    C = GRIP['C'] + GRIP['n'] * (DN * DL / 2)
    xy, z = ZB.hand_to_world(P, G, np.array([C]))
    return np.asarray(xy[0], float), float(z[0])


def deck_pose(P, G, j, rise_px=0.0):
    C, U, V, fd = card_hs(j, rise_px / u2px(P, G))
    return ZB.pose_hand(P, G, C, U, V, face_dir=fd)


def place_deck_hand(P, lt, deck_pt, iters=4):
    """the right wrist is set so the deck's centre lands on deck_pt (screen), the hand aimed up and turned palm-out"""
    P['hsR'] = GRIP_HS
    P['elbR'] = 1.0
    P['armR'] = CJ.arm_target_for_screen(P, 1, np.asarray(deck_pt, float) + np.array([-58.0, 118.0]))
    for _ in range(iters):
        aim(P, 1, -1.32 + 0.05 * math.sin(lt * 1.7))
        turn(P, 1, (-0.25, 0.1, 1.0))
        G = ZB.hand_geom(P, 1)
        c, _ = deck_centre(P, G)
        d = np.asarray(deck_pt, float) - c
        if float(np.hypot(*d)) < 0.03: break
        dl = CJ.screen_to_local(P, d) - CJ.screen_to_local(P, np.zeros(2))
        P['armR'] = tuple(np.asarray(P['armR'], float) + dl)
    return ZB.hand_geom(P, 1)


def top_edge(ps):
    """midpoint of a card pose's top edge (Q0-Q1 is the top edge for poses built here) and the card's up direction"""
    Q = ps['Q']
    mid = (Q[0] + Q[1]) / 2
    up = mid - (Q[2] + Q[3]) / 2
    return mid, up / (np.linalg.norm(up) + 1e-9)


# ---- the left hand's contacts
def _shift_left(P, d_screen, dz=0.0):
    dl = CJ.screen_to_local(P, np.asarray(d_screen, float)) - CJ.screen_to_local(P, np.zeros(2))
    P['armL'] = tuple(np.asarray(P['armL'], float) + dl)
    if dz: P['zL'] = P.get('zL', 0.0) + dz / P['s']


def index_onto(P, target, orient, iters=4):
    """move the left wrist (screen and depth) so the forefinger's tip rests on target (world point) from above"""
    for _ in range(iters):
        orient(P)
        G = ZB.hand_geom(P, -1)
        tip, N, r = S2G.index_tip(P, G)
        c = np.asarray(tip, float) - np.asarray(N, float) * r           # the fingertip's ball
        want = np.asarray(target, float) + np.array([0.0, -(r + 0.8), 0.0])
        e = want - c
        if np.linalg.norm(e) < 0.05: break
        _shift_left(P, e[:2], e[2])
    orient(P)


def hand_lines(P, side=1):
    """a hand's finger and thumb phalanges as obstacles for the other hand: [(degenerate quad along the bone (4,3)
    world, radius px)]"""
    G = ZB.hand_geom(P, side); c = GR.capsules(G); u = G.scale * P['s']
    A, za = ZB.hand_to_world(P, G, np.array([q[0] for q in c]))
    B, zb = ZB.hand_to_world(P, G, np.array([q[1] for q in c]))
    out = []
    for i in range(len(c)):
        a = np.r_[A[i], za[i]]; b = np.r_[B[i], zb[i]]
        out.append((np.array([a, b, b, a]), max(c[i][2], c[i][3]) * u))
    return out


def rest_on(P, poses, orient, mode='touch', margin=0.7, span=160.0, extra=()):
    """move the left hand straight up/down (screen) until it rests on the cards: 'touch' finds the height where the
    hand just meets them; 'lift' only takes it out of them (never down)"""
    import zcheck as ZC
    base = tuple(P['armL'])
    other = ZC.Body(P, 1, arm=False) if extra else None      # the deck hand: the left fingers must stay out of it too
    def pen_at(dy):
        P['armL'] = base
        _shift_left(P, (0.0, -dy))
        orient(P)
        b = ZC.Body(P, -1, arm=False)
        own = [other.pen(Q[:, :2], Q[:, 2]) + r for Q, r in hand_lines(P, -1)] if other is not None else []
        return max([b.pen(ps['Q'][:, :2], ps['Q'][:, 2]) for ps in poses] +
                   [b.pen(Q[:, :2], Q[:, 2]) + r for Q, r in extra] + own)
    p0 = pen_at(0.0)
    if p0 > -margin:
        lo, hi = 0.0, span                      # lift: penetrating at lo, clear at hi
        if pen_at(hi) > -margin:
            pen_at(0.0); return 0.0
        for _ in range(16):
            mid = (lo + hi) / 2
            if pen_at(mid) > -margin: lo = mid
            else: hi = mid
        pen_at(hi); return hi
    if mode == 'lift':
        pen_at(0.0); return 0.0
    lo, hi = -span, 0.0                         # lower: penetrating at lo (if it ever touches), clear at hi
    if pen_at(lo) <= -margin:
        pen_at(0.0); return 0.0
    for _ in range(16):
        mid = (lo + hi) / 2
        if pen_at(mid) > -margin: lo = mid
        else: hi = mid
    pen_at(hi); return hi


def depth_to(P, z_world, along=55.0):
    """set the left wrist's depth so the middle of the hand is at world depth z_world"""
    G = ZB.hand_geom(P, -1)
    _, z = ZB.hand_to_world(P, G, np.array([[along, 0.0, 0.0]]))
    P['zL'] = P.get('zL', 0.0) + (z_world - float(z[0])) / P['s']


# ---- the slam's squirted cards
def squirt_pose(P, G, j, tt):
    """card j squirted out by the slam, tt s after it: slides out of the stack's side edge inside its thickness, then
    tumbles toward the lens"""
    rr = np.random.default_rng(300 + j)
    # every card leaves by the deck's right side, away from the slamming hand's wrist and forearm, fanning up and down
    vx = rr.uniform(450, 1250); vy = rr.uniform(-1000, 250); vz = rr.uniform(380, 720)
    w1 = rr.uniform(8, 16) * (-1 if j % 2 else 1); w2 = rr.uniform(-12, 12)
    jj = 1 + (j % (DN - 2))                       # it leaves from between two cards of the stack
    D = deck_pose(P, G, jj + 0.5)
    C0, e1, e2, n, hu, hv = S2G.card_frame(D)
    sd = 1 if e1[0] >= 0 else -1                  # the side of the stack on screen right
    ts = 0.05
    k = clamp(tt / ts)
    out = C0 + e1 * sd * hu * 2.05 * smooth(k)
    if tt <= ts:
        return S2G.frame_pose(out, e1 * hu * 0.95, e2 * hv * 0.95)
    tau = tt - ts
    C = out + np.array([vx * tau, vy * tau + 1800 * tau * tau, vz * tau])
    a1 = w1 * tau; a2 = w2 * tau
    zax = np.array([0.0, 0.0, 1.0])
    f1 = S2G.rot_axis(e1, zax, a1); f2 = S2G.rot_axis(e2, zax, a1)
    f1 = S2G.rot_axis(f1, f2, a2)
    return S2G.frame_pose(C, f1 * hu * 0.95, f2 * hv * 0.95)


# ---- the Ace's 3D stand-in (card + legs), lifted clear of the hands it stands on
def ace_proxy(A, z):
    """the drawn Ace as a 3D quad: its card (turned by flip about its long axis) stretched down to its feet"""
    s = A['s']
    cf, sf = math.cos(A['flip']), math.sin(A['flip'])
    hw = CW / 2 * s * A['sx']
    top = -CH / 2 * s * A['sy']
    bot = CH / 2 * s * A['sy']
    if A.get('limbs', 0) > 0:
        legs = max(abs(A['legL'][1]), abs(A['legR'][1])) * s
        bot = max(bot, bot + (legs - CH / 2 * s) * A['limbs'])
    ca, sa = math.cos(A['ang']), math.sin(A['ang'])
    ex = np.array([ca, sa, 0.0]); ey = np.array([-sa, ca, 0.0])
    U = ex * hw * max(abs(cf), 0.03) * (1 if cf >= 0 else -1) + np.array([0.0, 0.0, sf * hw])
    c = np.array([A['x'], A['y'], z]) + ey * (top + bot) / 2
    V = ey * (bot - top) / 2
    return S2G.frame_pose(c, U, V)


def ace_clear(A, bodies, z, margin=1.0, span=200.0):
    """lift the Ace (screen up) the least amount that takes its stand-in out of every hand; returns the lift"""
    def pen(dy):
        ps = ace_proxy(dict(A, y=A['y'] - dy), z)
        return max([b.pen(ps['Q'][:, :2], ps['Q'][:, 2]) for b in bodies] or [-1e9])
    if pen(0.0) <= -margin: return 0.0
    lo, hi = 0.0, span
    if pen(hi) > -margin: return 0.0
    for _ in range(16):
        mid = (lo + hi) / 2
        if pen(mid) > -margin: lo = mid
        else: hi = mid
    return hi


def ace_clear_depth(A, bodies, z0, margin=1.0, span=400.0):
    """the nearest depth at or in front of z0 where the Ace's stand-in is clear of every hand (it is drawn over them)"""
    def pen(z):
        ps = ace_proxy(A, z)
        return max([b.pen(ps['Q'][:, :2], ps['Q'][:, 2]) for b in bodies] or [-1e9])
    if pen(z0) <= -margin: return z0
    lo, hi = z0, z0 + span
    if pen(hi) > -margin: return hi
    for _ in range(16):
        mid = (lo + hi) / 2
        if pen(mid) > -margin: lo = mid
        else: hi = mid
    return hi
