"""All shots of the film. frame(t) -> dict(bg=tensor, draw=[fn(c,g)], glow=, look=, shake=)."""
import math
import numpy as np
import torch
from core import *
from cards import draw_card, CW, CH, make_back, face_for
import act
import hand as HD
from conjurer import (pose, draw_conjurer, palm, arm_target_for_screen, head_point, arm_curve_screen,
                      local_to_screen, draw_head, skeleton, hand_anchor, draw_hand_subset, draw_hands_only,
                      draw_hand_grip, draw_arm)
from act import hkey, aim, turn, nkey, succession, wave, _wrap, pose_mix
from ace import apose, draw_ace, run_cycle
import post, bgs
import grip as GR
import zbuf as ZB
import s2geo as S2G
import s3geo as S3G
import cairo
from conjurer import skeleton

SHOTS = []
EV = []
def ev(t, type_, **kw):
    d = dict(t=round(t, 3), type=type_); d.update(kw); EV.append(d)
def shot(t0, t1):
    def deco(fn):
        SHOTS.append((t0, t1, fn)); return fn
    return deco

def frame(t):
    for (t0, t1, fn) in SHOTS:
        if t0 <= t < t1:
            return fn(t, t - t0)
    t0, t1, fn = SHOTS[-1]
    return fn(t, t - t0)

_pool = {}
def black(cx=960, cy=560, r=900, amt=1.0):
    key_ = (int(cx), int(cy), int(r), round(amt, 2))
    if key_ not in _pool:
        xx, yy = bgs.grid(1)
        d = torch.sqrt(((xx - cx) / 1.25) ** 2 + (yy - cy) ** 2) / r
        m = (1 - d).clamp(0, 1) ** 2 * amt
        base = post.solid(PAL['ink'])
        glow = torch.tensor([0.16, 0.13, 0.30], device=post.DEV)
        _pool[key_] = base * (1 - m[..., None]) + glow * m[..., None]
        if len(_pool) > 64: _pool.pop(next(iter(_pool)))
    return _pool[key_].clone()

def shadow(c, x, y, w, alpha=0.35):
    c.save(); c.translate(x, y); c.scale(w, w * 0.18)
    c.new_sub_path(); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
    c.set_source_rgba(0.05, 0.03, 0.1, alpha); c.fill()

def beat_bob(t, amt=1.0, ph=0.0):
    """a bounce that peaks on every beat"""
    b = (t / BEAT + ph) % 1.0
    return amt * (1 - abs(math.sin(b * math.pi))) ** 2

def spot_mask(cx, cy, r, soft, ambient, beam=0.0):
    """stage follow-spot: everything outside the circle sinks to ink; with beam>0 the pool itself glows on the
    backdrop and a faint shaft of light comes down from the flies."""
    def fx(img):
        xx, yy = bgs.grid(1)
        d = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        m0 = ((r - d) / soft).clamp(0, 1)
        m = ambient + (1 - ambient) * m0
        out = img * m[..., None] + post.solid(PAL['ink']) * (1 - m[..., None])
        if beam > 0:
            sx, sy = cx * 0.85 + 1100 * 0.15, -260.0
            vx, vy = cx - sx, cy - sy; L2 = vx * vx + vy * vy; L = math.sqrt(L2)
            u = ((xx - sx) * vx + (yy - sy) * vy) / L2
            dperp = ((xx - sx) * vy - (yy - sy) * vx).abs() / L
            ru = r * (0.2 + 0.8 * u.clamp(0, 1))
            cone = ((ru - dperp) / (soft * 1.5)).clamp(0, 1) * u.clamp(0, 1) ** 0.7 * (u < 1.0).float() * (1 - m0)
            pool = m0 * (1 - (d / r).clamp(0, 1) ** 2 * 0.5)
            col = torch.tensor([0.30, 0.27, 0.52], device=post.DEV)
            out = out + col * (pool * 0.30 + cone * 0.22)[..., None] * beam
        return out
    return fx

def draw_deck(c, x, y, ang, scale, n=8, flipped=False):
    """a squared deck seen from the back, upright, with a few edge lines."""
    for k in range(n):
        o = (n - 1 - k) * 1.6 * scale
        draw_card(c, x + o * 0.6, y + o * 0.35, ang, scale, flip=math.pi if not flipped else 0.0, idx=k, shade=False)

def follow(pfn, lt, hat=1.0, sleeve=1.0, beard=1.0, n=6, hands=1.0):
    """secondary motion: hat tip, sleeves and beard trail behind where the head/hands *were*."""
    P = pfn(lt)
    if isinstance(P, tuple):
        P, extra = P[0], P[1:]
    else:
        extra = None
    sc = P['s'] * 1.0
    f = P['face']
    def loc(v):
        r = P['rot']; cr, sr = math.cos(-r), math.sin(-r)
        x, y = v[0] * cr - v[1] * sr, v[0] * sr + v[1] * cr
        return np.array([x / sc * f, y / sc])
    # sash rope: follows the path the waist took, hangs under gravity, fixed segment length
    def waist(Q):
        return local_to_screen(Q, np.array(Q['hip']) + np.array([-70, 10]))
    hist = [waist(P)]
    lastQ = P
    for j in range(1, 17):
        Q = pfn(lt - j / FPS)
        if isinstance(Q, tuple): Q = Q[0]
        if Q is None or Q['s'] < 0.01: Q = lastQ
        lastQ = Q
        hist.append(waist(Q))
    segL = 30.0 * P['s']
    rope = [hist[0]]
    grav = np.array([0.0, 1.0])
    gdir = np.array([-math.sin(P['rot']), math.cos(P['rot'])])
    for j in range(1, len(hist)):
        tgt = hist[j] + gdir * (j * 26.0 * P['s']) + np.array([-P['face'] * 8.0 * P['s'] * j, 0]) +               np.array([math.sin(lt * 4.0 - j * 0.35), 0]) * 4 * P['s'] * j ** 0.5
        d = tgt - rope[-1]; n = np.linalg.norm(d) + 1e-9
        rope.append(rope[-1] + d / n * min(segL, n))
    P['sash'] = rope
    act.dynamics(pfn, lt, P, hat=hat, sleeve=sleeve, beard=beard, hands=hands)
    if extra is not None:
        return (P,) + tuple(extra)
    return P

def path_pt(P, u):
    """position + tangent angle along polyline P at arc-fraction u"""
    P = np.asarray(P)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = np.concatenate([[0], np.cumsum(d)])
    s = clamp(u) * L[-1]
    k = min(np.searchsorted(L, s) - 1, len(d) - 1); k = max(k, 0)
    f = (s - L[k]) / (d[k] + 1e-9)
    p = P[k] + (P[k + 1] - P[k]) * f
    tg = P[k + 1] - P[k]
    return p, math.atan2(tg[1], tg[0]), L[-1]

# =====================================================================================
# S1  0-4  : a card falls through the dark, a jewelled hand snatches it, the Conjurer is revealed
# =====================================================================================
S1_P = dict(x=760, y=1330, s=1.05)

S1_CATCH = 1.45

# ---- v11: the Ace is a 3D card held by a 3D hand (grip.py solves the pinch; zbuf.py draws it depth-sorted)
S1_FS = [(0.02, 0.03, 0.02), (0.03, 0.04, 0.02), (0.05, 0.06, 0.03), (0.08, 0.08, 0.04)]
S1_DL = 0.8                                   # one card's thickness in the stack (hand units)
S1_HW, S1_HH = 46.3, 64.8                     # the card's half sizes in hand units (= draw scale 1.05 on stage)
S1_PAD = (55.0, 16.0); S1_CC = (104.0, 5.0)   # thumb pad and card centre in the card plane (hand space)
S1G_HS, S1G = GR.display_grip(S1_FS, tilt=0.04, pad_ab=S1_PAD, thick=4 * S1_DL, card_c=S1_CC, card_hw=S1_HW, card_hh=S1_HH)

def _s1_thumb(base, pad, lift):
    td, _ = GR.thumb_ik(GR.THUMB_BASE, S1G['n'], S1G['d_front'] + lift, pad, S1G['e_a'], S1G['e_b'])
    hs = dict(base); hs['tdirs'] = td; hs['tw'] = 1.0
    return hs

S1C_HS = _s1_thumb(S1G_HS, (60.0, 28.0), 24.0)          # the 'C': fingers straight, thumb held open over the slot
S1C_HS['f'] = S1G_HS['f'] - 0.06; S1C_HS['spread'] = S1G_HS['spread'] + 0.25
S1F_HS = dict(S1G_HS); S1F_HS['f'] = S1G_HS['f'] - 0.22; S1F_HS['spread'] = S1G_HS['spread'] + 0.45   # the flick

def grip_guard(P, side, w=1.0):
    """while a hand holds a card flat against its fingers, overlapping action may only straighten the fingers"""
    k = 'L' if side < 0 else 'R'
    fo = P.get('fo' + k)
    if fo is not None and w > 0:
        fo = np.asarray(fo, float)
        P['fo' + k] = fo * (1 - w) + np.minimum(fo, 0.0) * w
    return P

def s1_pose(lt):
    catch = S1_CATCH
    # the wrist: rises into the spot under the falling Ace, coils, snatches, rides the hit, presents
    hx = key(lt, [(0, 1080), (0.75, 1090), (1.2, 1238, 'out'), (1.36, 1222, 'io'), (catch, 1282, 'out'), (1.56, 1268, 'io'),
                  (1.95, 1150, 'io'), (2.9, 1140), (3.05, 1150, 'io'), (3.3, 1135, 'io'), (3.48, 1172, 'out'), (4.0, 1165)])
    hy = key(lt, [(0, 1010), (0.75, 990), (1.2, 760, 'out'), (1.36, 795, 'io'), (catch, 660, 'out'), (1.56, 676, 'io'),
                  (1.95, 590, 'io'), (2.9, 585), (3.05, 600, 'io'), (3.3, 590, 'io'), (3.48, 566, 'out'), (4.0, 572)])
    P = pose(**S1_P, lean=key(lt, [(0, -30), (catch, 40, 'out'), (2.4, 10), (3.3, 25), (3.5, 5, 'back'), (4, 15)]),
             bend=key(lt, [(0, 0), (catch, -40, 'out'), (2.4, 0), (3.3, -14), (3.5, 6, 'back'), (4, 0)]),
             head=key(lt, [(0, 0.05), (catch, -0.12, 'out'), (2.0, 0.02), (2.6, 0.08), (3.1, 0.16, 'io'), (3.3, 0.05, 'back'), (4, 0.08)]),
             head_dy=key(lt, [(0, 0), (3.05, 0), (3.18, 8, 'io'), (3.35, -14, 'out'), (3.7, 0, 'io')]),
             lid=key(lt, [(0, 0.0), (0.35, 0.0), (0.8, 0.55, 'io'), (2.4, 0.55), (2.8, 0.7), (3.1, 0.7), (3.25, 0.45)]),
             smile=key(lt, [(0, 1.0), (0.4, 1.0), (0.9, 0.3, 'io'), (2.0, 0.55), (2.9, 1.0), (3.3, 1.2, 'back')]),
             smirk=key(lt, [(0, 0), (1.9, 0), (2.3, 0.6, 'io'), (2.9, 0.4), (3.15, 1.0, 'out'), (3.7, 0.8), (4, 0.5)]),
             brow=key(lt, [(0, 0.9), (0.4, 0.9), (0.9, 0, 'io'), (2.2, 0), (2.6, 0.6, 'back'), (3.3, 0.1)]),
             browF=key(lt, [(0, 0), (3.1, 0), (3.2, 0.7, 'out'), (3.7, 0.5), (4, 0.2)]),
             browN=key(lt, [(0, 0), (3.1, 0), (3.2, -0.5, 'out'), (3.7, -0.4), (4, 0)]),
             pup=(key(lt, [(0, 0.8), (1.2, 0.9), (catch, 0.6), (2.4, 0.8), (2.9, -0.2), (3.15, 0.5, 'out'), (4, 0.4)]),
                  key(lt, [(0, -0.6), (1.2, -0.3), (catch, -0.1), (1.85, -0.9, 'out'), (2.6, -0.8), (2.9, 0.2), (3.15, 0.1)])),
             hat_lag=(key(lt, [(0, 0), (catch, 30, 'out'), (2.0, -15), (2.6, 0)]), 0))
    P['armR'] = arm_target_for_screen(P, 1, (hx, hy))
    P['elbR'] = 1.0
    # long axis of the right hand (local screen angle): up at the Ace, whips past on the snatch, then out flat
    aim(P, 1, key(lt, [(0, -1.2), (0.75, -1.25), (1.2, -1.42, 'out'), (1.36, -1.18, 'io'), (catch, -1.78, 'out'),
                       (1.56, -1.5, 'io'), (1.95, -0.42, 'io'), (2.9, -0.36), (3.05, -0.55, 'io'), (3.3, -0.4, 'io'),
                       (3.48, -1.12, 'out'), (3.7, -0.95, 'io'), (4.0, -0.98)]) + 0.06 * math.sin(lt * 5.3) * seg(lt, 1.9, 2.2) * (1 - seg(lt, 2.8, 2.95)))
    # v11: the catch is a real 3D pinch -- the hand opens into a 'C' (fingers straight, thumb held open in front),
    # the card slides down the slot, the thumb clamps it flat against the fingers; the release lets it slide out
    # past the thumb pad before the thumb lets go
    P['hsR'] = hkey(lt, [(0, 'relax'), (0.75, 'relax'), (1.1, 'open', 'out'), (1.27, 'splay', 'io'), (1.37, S1C_HS, 'io'),
                         (catch, S1C_HS), (catch + 0.06, S1G_HS, 'out'), (1.8, S1G_HS), (1.98, 'present', 'out'), (2.85, 'present'),
                         (3.0, S1C_HS, 'io'), (3.1, S1C_HS), (3.16, S1G_HS, 'out'), (3.32, S1G_HS), (3.42, S1F_HS, 'out'),
                         (3.6, S1G_HS, 'io'), (4.0, S1G_HS)])
    # finger ripples only ever extend the fingers away from the card they hold
    P['foR'] = succession(lt, 1.36, 0.09, -1.2) + succession(lt, 3.32, 0.12, -0.5, order=(3, 2, 1, 0))
    turn(P, 1, nkey(lt, [(0, (0.0, -0.4, 0.9)), (1.2, (0.15, -0.55, 0.8)), (1.36, (0.3, -0.35, 0.9)), (catch, (-0.35, -0.6, 0.7), 'out'),
                         (1.75, (-0.2, -0.75, 0.6)), (1.95, (0.0, -0.85, 0.5), 'io'), (2.9, (0.0, -0.85, 0.5)),
                         (3.3, (0.25, -0.35, 0.9), 'io'), (3.5, (0.1, -0.1, 1.0), 'out'), (4.0, (0.15, -0.15, 1.0))]))
    P['ripR'] = 0.2 * seg(lt, 2.0, 2.15) * (1 - seg(lt, 2.75, 2.88))
    P['hscale'] = 1.08
    # the left hand: hangs in the dark, then rises across the chest to conduct the levitation, and flourishes on the fan
    lx = key(lt, [(0, 640), (1.7, 640), (2.15, 975, 'out'), (2.9, 990), (3.25, 900, 'io'), (3.6, 690, 'io'), (4.0, 660)])
    ly = key(lt, [(0, 1000), (1.7, 1000), (2.15, 735, 'out'), (2.9, 720), (3.25, 760, 'io'), (3.6, 1040, 'io'), (4.0, 1060)])
    P['armL'] = arm_target_for_screen(P, -1, (lx + 14 * math.sin(lt * 4.1) * seg(lt, 2.15, 2.4), ly + 10 * math.cos(lt * 3.3) * seg(lt, 2.15, 2.4)))
    P['elbL'] = 1.0
    P['orderL'] = 0.5 if 1.8 < lt < 3.5 else 0
    aim(P, -1, key(lt, [(0, 1.7), (1.7, 1.7), (2.15, -0.45, 'out'), (2.9, -0.35), (3.25, -0.1, 'io'), (3.6, 1.2, 'io'), (4.0, 1.5)]))
    P['hsL'] = hkey(lt, [(0, 'relax'), (1.8, 'relax'), (2.15, 'beckon', 'out'), (2.9, 'beckon'), (3.25, 'relax', 'io'), (4.0, 'relax')])
    turn(P, -1, nkey(lt, [(0, (0.6, 0.0, 0.8)), (1.8, (0.6, 0.0, 0.8)), (2.15, (0.2, 0.75, 0.6), 'out'), (2.9, (0.2, 0.75, 0.6)),
                          (3.3, (0.4, 0.2, 0.9)), (3.5, (-0.1, -0.5, 0.85), 'out')]))
    P['ripL'] = 0.34 * seg(lt, 2.1, 2.3) * (1 - seg(lt, 2.85, 3.0)) + 0.06
    P['ripf'] = 1.3
    # wink: the near eye closes, the far brow arches
    P['winkN'] = key(lt, [(0, 0), (3.12, 0), (3.2, 1.0, 'out'), (3.55, 1.0), (3.68, 0.0, 'io')])
    lev = seg(lt, 1.75, 1.95) * (1 - seg(lt, 2.8, 2.95))
    if lev > 0:
        P['pup'] = (P['pup'][0] * (1 - lev) + 0.5 * lev, P['pup'][1] * (1 - lev) - 0.7 * lev)
    return P

def s1_card_hs(j=4, slide=0.0, lift=0.0, fan=0.0):
    """card j of the stack (4 = the Ace, in front; 0..3 behind it) in hand space: centre, U, V and the face
    direction. slide: along the card's long axis toward the fingertips; lift: off the fingers along the normal;
    fan: the fan opens toward the little finger, each card turning in its own plane about the thumb pad."""
    n, ea, eb = S1G['n'], S1G['e_a'], S1G['e_b']
    ph = (4 - j) * 0.3 * fan
    ca, sa = math.cos(ph), math.sin(ph)
    def rot(v):
        a, b = v @ ea, v @ eb
        return ea * (a * ca - b * sa) + eb * (a * sa + b * ca)
    piv = ea * S1_PAD[0] + eb * S1_PAD[1]
    c0 = ea * S1_CC[0] + eb * S1_CC[1]
    pc = piv + rot(c0 - piv)
    C = pc - n * (pc @ n) + n * (S1G['d_back'] + j * S1_DL + lift) + rot(ea) * slide
    U = rot(S1G['U']); V = -rot(S1G['V'])         # the card's top edge is at the fingertips
    return C, U, V, n

def s1_hand_pose(P, G, j=4, slide=0.0, lift=0.0, fan=0.0):
    C, U, V, n = s1_card_hs(j, slide, lift, fan)
    # whatever the fingers are doing (curling, rippling), the card rides on them, never in them
    h = GR.rest_height(G, C, U / np.linalg.norm(U), V / np.linalg.norm(V), n, S1_HW, S1_HH, exclude=(4,))
    if h > -0.6:
        C = C + n * (h + 0.6)
    return ZB.pose_hand(P, G, C, U, V, face_dir=n)

def s1_hover(lt, P, G):
    """the levitating Ace: above the open palm, face to the lens, spinning like a plate"""
    pc = hand_anchor(P, 1, 'palm')
    a = palm(P, 1, along=70)[1]
    x = pc[0] + 10 * math.sin(lt * 7); y = pc[1] - 150 + 12 * math.sin(lt * 5.3)
    _, zc = ZB.hand_to_world(P, G, np.array([[40.0, 0.0, 0.0]]))
    spin = 2 * math.pi * 3 * ease_io(seg(lt, 1.85, 2.9))
    flip = 2 * math.pi * ease_io(seg(lt, 2.78, 2.97))
    ang = a + math.pi / 2 + 0.15 + spin
    return ZB.pose_card(x, y, ang, 1.05, flip=flip, z=float(zc[0]) + 70.0), (x, y, ang)

def s1_cards(lt, P):
    """every card of the trick at lt: [(pose, idx, alpha, label)], plus the hover info for the glow"""
    catch = S1_CATCH
    G = ZB.hand_geom(P, 1)
    out, hov = [], None
    if lt < catch:
        x, y = s1_card(lt)
        fall = ZB.pose_card(x, y, 0.5 * math.sin(lt * 4.0), 1.05, flip=lt * 9.0, z=40.0)
        w = ease_io(seg(lt, catch - 0.2, catch - 0.07))
        if w > 0:
            # the last frames: the card is taken by the slot and slides down it into the pinch
            s = 80.0 * (1 - seg(lt, catch - 0.13, catch)) ** 1.4
            fall = ZB.pose_blend(fall, s1_hand_pose(P, G, slide=s, lift=2.0 * (1 - seg(lt, catch - 0.05, catch))), w)
        out.append((fall, 3, 1.0, 'ace'))
        return out, hov
    if lt < 1.75:
        out.append((s1_hand_pose(P, G), 3, 1.0, 'ace'))
        return out, hov
    if lt < 2.8:
        s = 150.0 * ease_in(seg(lt, 1.75, 1.97), 2)
        l = 36.0 * ease_in(seg(lt, 1.79, 1.97), 2)
        held = s1_hand_pose(P, G, slide=s, lift=l)
        hp, hov = s1_hover(lt, P, G)
        w = ease_io(seg(lt, 1.86, 2.05))
        out.append((ZB.pose_blend(held, hp, w), 3, 1.0, 'ace'))
        return out, (hov if w > 0.5 else None)
    hp, hov = s1_hover(lt, P, G)
    if lt < 3.12:
        w = ease_io(seg(lt, 2.86, 3.0))
        s = 70.0 * (1 - seg(lt, 2.97, 3.12)) ** 1.3
        slot = s1_hand_pose(P, G, slide=s, lift=2.0 * (1 - seg(lt, 3.06, 3.12)))
        out.append((ZB.pose_blend(hp, slot, w), 3, 1.0, 'ace'))
        return out, (hov if w < 0.5 else None)
    # back in the pinch; four more cards are found behind it and fanned out toward the little finger
    for j in range(5):
        if j < 4:
            al = seg(lt, 3.26, 3.32)
            if al <= 0: continue
            op = back_out(seg(lt, 3.33 + 0.025 * (4 - j), 3.72 + 0.03 * (4 - j)))
        else:
            al, op = 1.0, 0.0
        out.append((s1_hand_pose(P, G, j=j, fan=op), 3 if j == 4 else j + 5, al, f'fan{j}'))
    return out, hov

S1_O = np.array([1150.0, 170.0])   # where the deck explodes (and the Ace is born)

def s1_card(lt):
    u = min(lt, 1.45) / 1.45
    return 1150 + 60 * math.sin(lt * 5.0) + 40 * u, 170 + 370 * u

def s1_burst(lt, C):
    """COLD OPEN: frame 1 is a whole deck exploding toward the lens. 52 cards on 3D trajectories, projected
    about the camera centre C (world): far ones drift, near ones balloon past the camera."""
    out = []
    for i in range(52):
        rr = np.random.default_rng(300 + i)
        th = rr.uniform(0, 2 * math.pi)
        fly = i % 4 == 0                       # a quarter of the deck comes straight at the lens
        v = rr.uniform(120, 300) if fly else rr.uniform(260, 820)
        z0 = rr.uniform(1.7, 2.6); vz = rr.uniform(1.9, 2.8) if fly else rr.uniform(0.5, 1.9)
        a0, w = rr.uniform(-3, 3), rr.uniform(-9, 9); f0, wf = rr.uniform(0, 6.28), rr.uniform(-16, 16)
        def at(tau):
            z = z0 - vz * tau
            r = 25 + v * tau
            lat = S1_O + np.array([math.cos(th) * r, math.sin(th) * r * 0.85 + 260 * tau * tau])
            return C + (lat - C) / max(z, 1e-3), z
        tau = lt + 0.2
        (x, y), z = at(tau)
        if z < 0.2: continue
        sc = 1.05 / z
        if abs(x - C[0]) > 1400 or abs(y - C[1]) > 900: continue
        trail = [at(tau - 0.025 * k) for k in (1, 2, 3)]
        out.append((z, x, y, a0 + w * tau, sc, f0 + wf * tau, 5 + i % 40, trail))
    out.sort(key=lambda q: -q[0])
    return out

@shot(0.0, 4.0)
def S1(t, lt):
    catch = 1.45
    P = follow(s1_pose, lt)
    grip_guard(P, 1, seg(lt, S1_CATCH - 0.25, S1_CATCH - 0.1) * (1 - seg(lt, 1.92, 2.0)) + seg(lt, 2.85, 2.95))
    light = key(lt, [(0, 0.0), (catch, 0.0), (2.2, 1.0, 'out')])
    fc = np.array(s1_card(min(lt, catch)))
    tc = np.array([fc[0] - 40, lerp(160, 470, min(lt, catch) / catch)])
    kz = ease_out(seg(lt, catch - 0.04, catch + 0.7), 3)
    # the blast kicks the camera back a touch on frame 1, then it settles onto the falling Ace
    cz = (2.15 - 0.35 * (1 - ease_out(seg(lt, 0.0, 0.6), 2))) * (1 - kz) + 1.0 * kz
    cc = tc * (1 - kz) + np.array([960.0, 540.0]) * kz
    cam = (cc[0], cc[1], cz)
    if lt > 2.2:
        # after the reveal, creep in on the spinning card and his face for the wink, ease off as it fans out
        cam = key(lt, [(2.2, (960, 540, 1.0)), (3.1, (960, 400, 1.45), 'io'), (3.55, (965, 395, 1.5), 'io'), (4.0, (975, 425, 1.38), 'io')])
    burst = s1_burst(lt, np.array(cam[:2])) if lt < 1.3 else []
    def draw_burst(c, g, near):
        for (z, x, y, a, sc, fl, idx, trail) in burst:
            if (z < 1.0) != near: continue
            for k, ((tx, ty), tz) in enumerate(trail):
                if tz > 0.2 and z < 1.3 and lt > 0.2:
                    draw_card(g, tx, ty, ang=a, scale=1.05 / tz, flip=fl, idx=idx, alpha=0.035 * (1 - k / 3), shade=False)
            draw_card(c, x, y, ang=a, scale=sc, flip=fl, idx=idx)
    cards, hov = s1_cards(lt, P)
    Z = ZB.ZGroup('S1')
    Z.hand(P, 1)
    Z.body(P, hands=(-1,))
    for (ps, idx, al, lab) in cards:
        Z.pose(ps, idx=idx, alpha=al, label=lab)
    def draw(c, g):
        draw_conjurer(c, g, P, skip_hands=(1,))
        if lt < 0.5:
            # the blast: a small hot core + shockwave ring (kept small so the cards read from frame 1)
            kf = seg(lt, 0.0, 0.5); ox, oy = S1_O
            circle(g, ox, oy, 140 + 420 * ease_out(kf), (0.85, 0.8, 1.0, 0.16 * (1 - kf) ** 2))
            circle(g, ox, oy, 30 + 40 * kf, (1.0, 1.0, 1.0, 0.55 * (1 - kf) ** 3))
            g.save(); g.new_sub_path(); g.arc(ox, oy, 90 + 900 * ease_out(kf, 2), 0, 2 * math.pi)
            g.set_line_width(26 * (1 - kf)); g.set_source_rgba(0.85, 0.8, 1.0, 0.7 * (1 - kf)); g.stroke(); g.restore()
            for j in range(10):
                aa = j * 0.628 + 0.3
                star_path(g, ox + math.cos(aa) * 250 * ease_out(kf), oy + math.sin(aa) * 200 * ease_out(kf), 26 * (1 - kf), 5 * (1 - kf), rot=lt * 5)
                g.set_source_rgba(1, 0.92, 0.6, 0.9 * (1 - kf)); g.fill()
        draw_burst(c, g, near=False)
        if lt < catch:
            x, y = s1_card(lt)
            circle(g, x, y, 150, (0.8, 0.75, 1.0, 0.22 * (1 - seg(lt, 0.9, catch))))
            if lt < catch - 0.2:
                circle(g, x + 20, y - 40, 6, PAL['white'])          # glint
        if hov is not None:
            lev = seg(lt, 1.9, 2.05) * (1 - seg(lt, 2.86, 2.95))
            qx, qy, qa = hov
            if lev > 0.01:
                # spin trails + a glow under the hovering card
                for j in range(1, 6):
                    draw_card(g, qx, qy, ang=qa - j * 0.22, scale=1.05, flip=0.0, idx=3, alpha=0.18 * lev * (1 - j / 6))
                circle(g, qx, qy + 150, 40 * lev, (0.75, 0.7, 1.0, 0.5 * lev))
                for j in range(3):
                    sp_a = lt * 9 + j * 2.1
                    star_path(g, qx + 115 * math.cos(sp_a), qy + 115 * math.sin(sp_a) * 0.5, 9, 2.5, rot=lt * 6); g.set_source_rgba(1, 1, 1, 0.8 * lev); g.fill()
        if 3.0 < lt < 3.6:
            s = 1 - abs(seg(lt, 3.0, 3.6) - 0.5) * 2
            star_path(g, P['x'] + 30, 380, 30 * s, 6 * s); g.set_source_rgba(*PAL['white']); g.fill()
        # the right hand and every card it touches: one depth-buffered group
        Z.render(c, g)
        draw_burst(c, g, near=True)
    look = dict(vign=0.45)
    def to_scr(pt):
        return ((pt[0] - cc[0]) * cz + 960, (pt[1] - cc[1]) * cz + 540)
    # dust motes drifting in the follow-spot: parallax that sells the fall
    def motes(c, g):
        if lt > catch + 0.9: return
        al = 1 - seg(lt, catch + 0.3, catch + 0.9)
        for j in range(46):
            rr = np.random.default_rng(900 + j)
            mx = fc[0] + rr.uniform(-330, 330) + 20 * math.sin(lt * rr.uniform(0.5, 1.5) + j)
            my = rr.uniform(-200, 900) - 40 * lt
            r_ = rr.uniform(1.2, 3.5)
            tw = 0.5 + 0.5 * math.sin(lt * rr.uniform(2, 6) + j)
            circle(g, mx, my, r_ * 2.2, (0.85, 0.8, 1.0, 0.35 * tw * al))
            circle(c, mx, my, r_ * 0.6, (0.9, 0.88, 1.0, 0.5 * tw * al))
    sp = to_scr(fc if lt < catch else (key(lt, [(catch, s1_card(catch)[0]), (2.3, 1000)]), key(lt, [(catch, s1_card(catch)[1]), (2.3, 520)])))
    return dict(bg=black(1000, 600, 1000, 0.8), draw=[motes, draw], glow=0.9, look=look, cam=cam, zg=[Z],
                postfx=spot_mask(sp[0], sp[1],
                                 key(lt, [(0, 190), (catch, 230, 'out'), (2.3, 1500, 'out')]) * cz, 200,
                                 key(lt, [(0, 1.0), (0.12, 1.0), (0.75, 0.0, 'out'), (catch, 0.0), (2.3, 1.0)]),
                                 beam=key(lt, [(0, 0.0), (0.35, 1.0), (catch, 1.0), (2.3, 0.0)])) if lt < 2.3 else None,
                shake=(14 * (1 - seg(lt, 0, 0.4)) * math.sin(lt * 70), 18 * (1 - seg(lt, 0, 0.4)) * math.cos(lt * 57)) if lt < 0.4 else None)

ev(0.0, 'boom', gain=0.85); ev(0.0, 'blizzard', dur=1.2, gain=0.75); ev(0.05, 'whoosh', dur=0.7, gain=0.6)
for _t in (0.62, 1.0):
    ev(_t, 'card_flick', gain=0.35, pan=0.2)
ev(1.45, 'card_flick', gain=0.75); ev(1.47, 'pop', gain=0.4)
ev(1.78, 'sparkle', gain=0.6); ev(1.85, 'riffle', dur=1.0, gain=0.4); ev(2.95, 'swish', gain=0.6); ev(3.2, 'glint', gain=0.8)
ev(3.4, 'riffle', dur=0.35, gain=0.6)

# =====================================================================================
# S2  4-16 : the flourish. waterfall, fan wheel, helix around his body, infinity loop, cascade home.
# =====================================================================================
NC = 40
S2_BASE = dict(x=960, y=1045, s=0.74)

def s2_pose(lt):
    b = lt / BEAT
    bob = beat_bob(lt, 1.0)
    # hand choreography keyed in local (relative to neck) coords
    armL = key(lt, [(0, (-250, 160)), (1.8, (-250, 160)), (2.3, (-260, -260), 'back'), (3.8, (-250, -240)),
                    (4.2, (-250, -250), 'io'), (5.8, (-262, -262)), (6.2, (-330, -120), 'back'), (7.8, (-320, -140)),
                    (7.85, (-260, -420)), (8.4, (-1110, -230), 'back'), (9.4, (-1080, -230)), (9.78, (-30, 215), 'io'), (9.95, (-13, 222)),
                    (10.15, (-640, -760), 'out'), (10.6, (-600, -700)), (11.0, (-305, 115), 'io'), (12, (-296, 108))])
    armR = key(lt, [(0, (250, -240)), (1.8, (250, -250)), (2.3, (260, 160), 'back'), (3.8, (250, 150)),
                    (4.2, (380, -100), 'io'), (5.8, (390, -95)), (6.2, (330, -120), 'back'), (7.8, (320, -140)),
                    (7.85, (260, -420)), (8.4, (1110, -230), 'back'), (9.4, (1080, -230)), (9.78, (30, 215), 'io'), (9.95, (13, 222)),
                    (10.15, (640, -760), 'out'), (10.6, (600, -700)), (11.0, (120, 40), 'io'), (11.4, (60, 60)), (11.75, (10, 90), 'inn'), (12, (60, 0))])
    if lt < 3.85:
        # accordion: the hands breathe apart and together on the beat, so the spring of cards stretches and squeezes
        env = seg(lt, 0.15, 0.55) * (1 - seg(lt, 3.45, 3.8))
        ph = 2 * math.pi * lt / (2 * BEAT)
        dx = 120 * env * math.sin(ph); dy = 45 * env * math.cos(ph)
        armL = (armL[0] - dx, armL[1] + dy)
        armR = (armR[0] + dx, armR[1] - dy)
    if 8.0 < lt < 9.6:
        # the whip: hands pump up and down in antiphase, which drives the travelling wave in the ribbon
        wv = seg(lt, 8.2, 8.6) * (1 - seg(lt, 9.35, 9.6))
        armL = (armL[0], armL[1] + 150 * wv * math.sin((lt - 8.0) * 2 * math.pi * 1.1))
        armR = (armR[0], armR[1] + 150 * wv * math.sin((lt - 8.0) * 2 * math.pi * 1.1 + math.pi))
    P = pose(**S2_BASE,
             lean=key(lt, [(0, 40), (1.8, 40), (2.3, -40), (3.8, -40), (4.2, 50), (5.8, 50), (6.2, 0), (8.2, 0), (9.6, 0), (9.85, 40, 'inn'), (10.1, -70, 'out'), (10.7, -60), (11.1, -20), (12, 10)])
                  + 10 * math.sin(lt * math.pi) + 45 * math.sin((lt - 8.0) * 2 * math.pi * 1.1 - 0.8) * seg(lt, 8.2, 8.6) * (1 - seg(lt, 9.35, 9.6)),
             squash=1.0 - 0.025 * bob + key(lt, [(9.8, 0.0), (9.95, 0.08), (10.12, -0.1, 'out'), (10.5, 0.0)]),
             bend=key(lt, [(0, -25), (1.8, -25), (2.3, 25), (3.8, 25), (4.2, -30), (6.2, 0), (12, 0)]),
             head=0.06 * math.sin(lt * math.pi) + key(lt, [(0, 0.1), (1.8, 0.1), (2.3, -0.1), (4.2, 0.15), (6.2, -0.05), (8.2, -0.2), (9.6, -0.2), (9.9, 0.15), (10.1, -0.35, 'out'), (10.7, -0.3), (11.1, 0.05)]),
             head_dy=4 * bob,
             armL=armL, armR=armR,
             lid=key(lt, [(0, 0.5), (8, 0.5), (8.3, 0.1), (9.8, 0.1), (10.0, 0.0), (10.6, 0.0), (11.0, 0.6), (11.7, 0.6), (12, 0.8)]),
             smile=key(lt, [(0, 0.7), (8, 0.7), (8.3, 1.0), (12, 1.0)]),
             mopen=key(lt, [(0, 0), (8.0, 0), (8.3, 0.8), (9.6, 0.7), (9.8, 0.0), (10.0, 0.0), (10.1, 1.0, 'out'), (10.8, 0.9), (11.1, 0)]),
             brow=key(lt, [(0, 0.1), (8.0, 0.1), (8.3, 0.7), (9.8, 0.2), (10.05, 1.0, 'back'), (10.8, 0.8), (11.1, 0.0)]),
             eye=key(lt, [(0, 1.0), (9.95, 1.0), (10.1, 1.35, 'back'), (10.8, 1.3), (11.1, 1.0)]),
             pup=(key(lt, [(0, 0.6), (1.8, 0.6), (2.3, -0.8), (4.2, 0.9), (6.2, 0.0), (8.2, 0.0), (10.3, -0.5), (12, 0.6)]),
                  key(lt, [(0, 0), (4.2, -0.8), (6.2, 0.2), (8.2, -1.0), (10.3, 0.4), (12, 0)])),
             handL=key(lt, [(0, -0.3), (2.3, 0.6), (4.2, -0.4), (6.2, 0.4), (10.3, -0.6)]),
             handR=key(lt, [(0, 0.5), (2.3, -0.4), (4.2, 0.2), (6.2, -0.4), (10.3, 0.3)]),
             curlL=key(lt, [(0, 0.35), (4, 0.35), (4.2, 0.1), (10.3, 0.45)]), curlR=key(lt, [(0, 0.4), (4.2, 0.5), (6.2, 0.1), (10.3, 0.2)]),
             footL=(-110 + key(lt, [(0, 0), (2.3, 30), (4.2, -20), (6.2, 0)]), 0), footR=(120, 0),
             legbendL=key(lt, [(0, -0.2), (2.3, 0.3), (4.2, -0.2), (6.2, 0)]), legbendR=0.15 * math.sin(lt * math.pi),
             hat_lag=(28 * math.sin(lt * math.pi - 0.6), 6 * math.cos(lt * 2 * math.pi)),
             sleeve_lag=(20 * math.sin(lt * math.pi - 0.9), 0), beard_lag=(14 * math.sin(lt * math.pi - 1.2), 0))
    # he shoots his right cuff for the tap: the sleeve rides back up the forearm, clear of the cards
    wt_ = ease_io(seg(lt, 11.1, 11.45))
    P['bareL'] = 118.0
    P['bareR'] = 118.0 + 80.0 * wt_
    # for the squeeze the arms are solved in 3D: elbows down by his sides, forearms foreshortened as the hands come at us
    wr_ = ease_io(seg(lt, 9.5, 9.68)) * (1 - ease_io(seg(lt, 9.98, 10.12)))
    if wr_ > 0:
        P['poleL'] = (-0.8, 0.6, 0.0); P['poleR'] = (0.8, 0.6, 0.0)
        P['polewL'] = P['polewR'] = wr_
    s2_hands(P, lt)
    s2_wheel_solve(P, lt)
    s2_clap_solve(P, lt)
    s2_tap_solve(P, lt)
    return P

# ---- v11 contact solvers: the plate-spin fingertip, the palms on the squeezed deck, the forefinger on the deck
def s2_wheel_weight(lt):
    return ease_io(seg(lt, 3.98, 4.3)) * (1 - ease_io(seg(lt, 6.92, 7.25)))

def s2_hub_target(lt):
    """where the plate spins: right of his head, the finger making small balancing circles under it"""
    w = 2 * math.pi * 1.6 * lt
    return np.array([key(lt, [(4.0, 1292.0), (6.0, 1280.0), (7.0, 1270.0)]) + 7 * math.cos(w),
                     key(lt, [(4.0, 262.0), (6.0, 252.0), (7.0, 262.0)]) + 4 * math.sin(w)])

def s2_wheel_solve(P, lt, iters=3):
    ww = s2_wheel_weight(lt)
    P['dragR'] = 1.0 - 0.8 * ww
    if ww <= 0: return
    Q = dict(P)
    def orient():
        Q['pitchR'] = 0.5
        aim(Q, 1, -math.pi / 2 + 0.06)
        turn(Q, 1, (-0.25, 0.0, 1.0))
    tgt = s2_hub_target(lt)
    for _ in range(iters):
        orient()
        tip, N, r = S2G.index_tip(Q, ZB.hand_geom(Q, 1))
        Q['armR'] = tuple(np.array(Q['armR'], float) + (tgt - tip[:2]) / Q['s'])
    orient()
    P['armR'] = tuple(np.array(P['armR'], float) * (1 - ww) + np.array(Q['armR'], float) * ww)
    P['handR'] = P['handR'] + _wrap(Q['handR'] - P['handR']) * ww
    P['rollR'] = P['rollR'] + _wrap(Q['rollR'] - P['rollR']) * ww
    P['pitchR'] = 0.5 * ww

def s2_tame_sleeves(P, lt):
    """the squeeze is fast and the arms fold hard: the sleeve tails swing, but not like flags"""
    w = ease_io(seg(lt, 9.45, 9.6)) * (1 - ease_io(seg(lt, 10.05, 10.4)))
    for k_ in ('L', 'R'):
        q = np.array(P.get('sleeve_dyn' + k_, (0.0, 0.0)), float)
        q = q * (1 - 0.8 * w)
        n_ = float(np.linalg.norm(q)); cap = 150.0 - 105.0 * w
        if n_ > cap: q = q * cap / n_
        P['sleeve_dyn' + k_] = (float(q[0]), float(q[1]))

def s2_clap_weight(lt):
    return ease_io(seg(lt, 9.6, 9.74)) * (1 - ease_io(seg(lt, 9.98, 10.12)))

S2_GAP = S2G.NC * 0.6           # the squeezed deck's thickness between the palms (stage px)
S2_FOLD_HI, S2_FOLD_LO = 700.0, 112.0   # palm gap (stage px) over which the ribbon's wave folds into the deck

S2_DZ = 0.7                     # the deck's card spacing in depth (stage px)

def s2_clap_centre(P):
    """the squeezed deck stands face to us between the palms, held by its long edges at the palms' centres, in
    front of his chest"""
    hip, neck, mid, shL, shR = skeleton(P)
    c = local_to_screen(P, neck + np.array([0.0, 132.0]))
    ys, zs = [], []
    for sd in (-1, 1):
        G = ZB.hand_geom(P, sd)
        xy, z = ZB.hand_to_world(P, G, np.array([[HD.PALM_L * 0.55, 0.0, 0.0]]))
        ys.append(float(xy[0][1])); zs.append(float(z[0]))
    return np.array([c[0], float(np.mean(ys)), float(np.mean(zs))])

_S2_BURST_C = {}
def s2_burst_centre():
    """where the deck was at the instant of the burst (the blizzard's fixed origin)"""
    if 'c' not in _S2_BURST_C:
        P = follow(s2_pose, 10.0)
        s2_tame_sleeves(P, 10.0)
        s2_layers(P, 10.0)
        s2_clap_solve(P, 10.0)
        _S2_BURST_C['c'] = s2_clap_centre(P)
    return _S2_BURST_C['c']

def s2_palm_extent(P, side):
    """world x of the hand's inner surface (toward the other hand)"""
    G = ZB.hand_geom(P, side)
    caps = GR.capsules(G)
    pts, rr = [], []
    for (a, b, ra, rb, fi, k) in caps:
        for t_ in (0.0, 0.5, 1.0):
            pts.append(a + (b - a) * t_); rr.append(ra + (rb - ra) * t_)
    pp = GR.palm_points(G, 7, 'palm')
    pts = np.vstack([np.array(pts), pp]); rr = np.r_[np.array(rr), np.zeros(len(pp))]
    xy, z = ZB.hand_to_world(P, G, pts)
    u = G.scale * P['s']
    if side < 0:
        return float(np.max(xy[:, 0] + rr * u))
    return float(np.min(xy[:, 0] - rr * u))

def s2_clap_extent(P, side, C):
    """world x of the hand's inner surface where it can meet the squeezed deck: only the parts over the deck's
    footprint (height and depth) count -- a fingertip above the deck or a thumb in front of it does not"""
    G = ZB.hand_geom(P, side)
    caps = GR.capsules(G)
    pts, rr = [], []
    for (a, b, ra, rb, fi, k) in caps:
        for t_ in (0.0, 0.25, 0.5, 0.75, 1.0):
            pts.append(a + (b - a) * t_); rr.append(ra + (rb - ra) * t_)
    pp = GR.palm_points(G, 9, 'palm')
    pts = np.vstack([np.array(pts), pp]); rr = np.r_[np.array(rr), np.zeros(len(pp))]
    xy, z = ZB.hand_to_world(P, G, pts)
    r = rr * G.scale * P['s']
    hh = CH * S2G.SC * 1.25 / 2; ht = S2G.NC * S2_DZ / 2
    sel = (np.abs(xy[:, 1] - C[1]) < hh + r + 3) & (np.abs(z - C[2]) < ht + r + 3)
    if not sel.any(): sel = np.ones(len(r), bool)
    if side < 0: return float(np.max((xy[:, 0] + r)[sel]))
    return float(np.min((xy[:, 0] - r)[sel]))

def _clap_reaim(P, lt, wc):
    for sd_, k_ in ((-1, 'L'), (1, 'R')):
        if '_hpre' + k_ in P:
            cur = P['_hpre' + k_]
            aim(P, sd_, -math.pi / 2 + sd_ * 0.06)
            P['hand' + k_] = cur + _wrap(P['hand' + k_] - cur) * wc
        if '_tn' + k_ in P:
            turn(P, sd_, P['_tn' + k_])

def s2_clap_solve(P, lt, iters=7):
    """the palms meet flat on the squeezed deck: each wrist is slid sideways (secant steps; the hand re-aimed and
    re-turned for the new forearm angle each time) until the hand's inner surface over the deck's footprint sits
    on the deck's outer card; partway in (wc < 1) it is the same fraction of the way there"""
    wc = s2_clap_weight(lt)
    if wc <= 0: return
    C = s2_clap_centre(P)
    for k_ in ('L', 'R'):
        P['z' + k_] = 104.0 * wc          # the squeeze happens well in front of his chest (the deck clears his shoulders)
        P['drag' + k_] = 1.0 - wc
    _clap_reaim(P, lt, wc)
    base = {k_: P['arm' + k_] for k_ in ('L', 'R')}
    off = {'L': 0.0, 'R': 0.0}; gain = {'L': 1.0, 'R': 1.0}; prev = {}; want = {}
    for it in range(iters):
        done = True
        for k_, sd in (('L', -1), ('R', 1)):
            ex = s2_clap_extent(P, sd, C)
            if k_ not in want:
                full = C[0] + sd * (CW * S2G.SC * 1.25 / 2 + 1.0)
                want[k_] = ex + (full - ex) * wc
            err = want[k_] - ex
            if abs(err) > 0.04: done = False
            if k_ in prev:
                d_off = off[k_] - prev[k_][0]; d_ex = ex - prev[k_][1]
                if abs(d_off) > 1e-4:
                    g = d_ex / d_off
                    if 0.15 < g < 4.0: gain[k_] = g
            prev[k_] = (off[k_], ex)
            if abs(err) > 0.04:
                off[k_] += clamp(err / gain[k_], -90.0, 90.0)
            P['arm' + k_] = (base[k_][0] + off[k_] / P['s'], base[k_][1])
        _clap_reaim(P, lt, wc)
        if done: break

def s2_tap_weight(lt):
    return ease_io(seg(lt, 11.2, 11.55))

def s2_home_count(lt):
    return sum(1 for i in range(S2G.NC) if lt >= s2_home_t(i) + S2_HOME_DUR)

def s2_tap_solve(P, lt, iters=3):
    """the tap: the right forefinger crosses over and really lands on the top card of the deck lying on the left
    palm -- in 3D: the wrist is solved on screen and in depth so the fingertip touches the card's face"""
    wt = s2_tap_weight(lt)
    if wt <= 0: return
    F = S2G.deck_frame(P, -1)
    nh = max(s2_home_count(lt), 1)
    top = S2G.deck_card(P, F, nh - 1)
    nW = S2G.deck_normal_world(P, F)
    lift = 34.0 * P['s'] * (1 - math.exp(-((lt - 11.75) / 0.07) ** 2))
    P['elbR'] = 1.0 - 2.0 * wt          # the elbow drops, so the forearm crosses the chest, not the face
    Q = dict(P)
    def orient():
        aim(Q, 1, 2.3)
        turn(Q, 1, (-0.15, 0.55, 0.8))
    for _ in range(iters):
        orient()
        G = ZB.hand_geom(Q, 1)
        tip, N, r = S2G.index_tip(Q, G)
        tgt = S2G.pose_center(top) + nW * (0.8 + lift) + np.array([6.0, -8.0, 0.0])
        Q['armR'] = tuple(np.array(Q['armR'], float) + (tgt[:2] - tip[:2]) / Q['s'])
        Q['zR'] = Q.get('zR', 0.0) + (tgt[2] - tip[2]) / Q['s']
    orient()
    P['armR'] = tuple(np.array(P['armR'], float) * (1 - wt) + np.array(Q['armR'], float) * wt)
    P['handR'] = P['handR'] + _wrap(Q['handR'] - P['handR']) * wt
    P['rollR'] = P['rollR'] + _wrap(Q['rollR'] - P['rollR']) * wt
    P['zR'] = Q['zR'] * wt

def s2_hands(P, lt):
    """the hands of the flourish: packets lying on palm-up hands, the swap with a palm turn, the plate spun on the
    right forefinger, the finger-weave in the dark (silhouettes, only the jewels lit), the ribbon's end cards pinched
    by the outer edge, the palms squeezing the deck, the burst, the deck landing on the left palm and the tap."""
    beat = math.sin(2 * math.pi * lt / (2 * BEAT))
    # wrist bend relative to the forearm
    P['handL'] = key(lt, [(0, -0.55), (1.8, -0.5), (2.05, 0.7, 'out'), (2.3, 0.35), (3.8, 0.3), (4.2, -0.2, 'io'), (5.8, -0.3),
                          (6.2, 0.3, 'out'), (7.8, 0.3), (8.4, -0.1, 'out'), (9.6, -0.1), (9.78, 0.0, 'inn'), (10.15, -0.4, 'out'),
                          (10.6, -0.3), (11.0, -0.6, 'io'), (12, -0.6)]) + 0.18 * beat * seg(lt, 0.2, 0.5) * (1 - seg(lt, 3.5, 3.8))
    P['handR'] = key(lt, [(0, 0.6), (1.8, 0.55), (2.05, -0.6, 'out'), (2.3, -0.4), (3.8, -0.3), (4.2, 0.2, 'io'), (5.8, 0.2),
                          (6.2, -0.3, 'out'), (7.8, -0.3), (8.4, 0.1, 'out'), (9.6, 0.1), (9.78, 0.0, 'inn'), (10.15, 0.4, 'out'),
                          (10.6, 0.3), (11.0, 0.5, 'io'), (11.4, 0.2), (11.75, 0.8, 'inn'), (12, 0.5)]) - 0.18 * beat * seg(lt, 0.2, 0.5) * (1 - seg(lt, 3.5, 3.8))
    # shapes
    P['hsL'] = hkey(lt, [(0, S2G.TRAY), (1.8, S2G.TRAY), (2.05, 'splay', 'out'), (2.3, S2G.TRAY), (3.8, S2G.TRAY),
                         (4.1, 'elegant', 'io'), (5.8, 'elegant'), (6.2, 'claw', 'out'), (7.8, 'claw'),
                         (8.05, S2G.SNK_OPEN, 'out'), (8.35, S2G.SNK_OPEN), (8.43, S2G.SNK_HS, 'out'), (9.5, S2G.SNK_HS),
                         (9.58, S2G.SNK_OPEN, 'io'), (9.68, 'flat', 'io'), (9.98, 'flat'), (10.15, 'splay', 'out'), (10.6, 'open', 'io'),
                         (10.95, S2G.TRAY, 'io'), (12, S2G.TRAY)])
    P['hsR'] = hkey(lt, [(0, S2G.TRAY), (1.8, S2G.TRAY), (2.05, 'splay', 'out'), (2.3, S2G.TRAY), (3.8, S2G.TRAY), (4.02, S2G.TRAY),
                         (4.28, 'point', 'io'), (6.92, 'point'), (7.2, 'claw', 'io'), (7.8, 'claw'),
                         (8.05, S2G.SNK_OPEN, 'out'), (8.65, S2G.SNK_OPEN), (8.73, S2G.SNK_HS, 'out'), (9.5, S2G.SNK_HS),
                         (9.58, S2G.SNK_OPEN, 'io'), (9.68, 'flat', 'io'), (9.98, 'flat'), (10.15, 'splay', 'out'), (10.6, 'open', 'io'),
                         (11.0, 'relax', 'io'), (11.4, 'point', 'io'), (12, 'point')])
    # the snake: each hand stands up and pinches its end card by the outer edge, back of the hand to us
    ws = ease_io(seg(lt, 7.95, 8.3)) * (1 - ease_io(seg(lt, 9.5, 9.66)))
    if ws > 0:
        for sd_, k_ in ((-1, 'L'), (1, 'R')):
            cur = P['hand' + k_]
            aim(P, sd_, -math.pi / 2 + sd_ * 0.32)
            P['hand' + k_] = cur + _wrap(P['hand' + k_] - cur) * ws
    # the clap: in front of the chest, forearms level, hands snapped upright so the palms meet flat on the deck
    wc = s2_clap_weight(lt)
    if wc > 0:
        for sd_, k_ in ((-1, 'L'), (1, 'R')):
            cur = P['hand' + k_]
            P['_hpre' + k_] = cur
            aim(P, sd_, -math.pi / 2 + sd_ * 0.06)
            P['hand' + k_] = cur + _wrap(P['hand' + k_] - cur) * wc
    # palms: trays under the stream, flipped on the swap; the right palm to us under the plate; backs to us on the
    # snake; palm to palm on the clap; the left palm up under the deck at the end
    P['_tnL'] = nkey(lt, [(0, (0.3, -0.85, 0.45)), (1.8, (0.3, -0.85, 0.45)), (2.05, (0.0, 0.2, 1.0), 'out'), (2.3, (0.45, -0.6, 0.6)),
                          (3.8, (0.45, -0.6, 0.6)), (4.2, (0.2, -0.5, 0.85), 'io'), (5.8, (0.2, -0.5, 0.85)), (6.2, (0.6, 0.0, 0.8), 'out'),
                          (7.8, (0.6, 0.0, 0.8)), (8.3, (0.25, 0.0, -1.0), 'out'), (9.5, (0.25, 0.0, -1.0)), (9.68, (1.0, 0.0, 0.12), 'io'),
                          (9.98, (1.0, 0.0, 0.12)), (10.15, (0.1, -0.3, 1.0), 'out'), (10.6, (0.1, -0.4, 0.9)), (11.0, (0.15, -0.95, 0.3), 'io')])
    P['_tnR'] = nkey(lt, [(0, (-0.45, -0.6, 0.6)), (1.8, (-0.45, -0.6, 0.6)), (2.05, (0.0, 0.2, 1.0), 'out'), (2.3, (-0.3, -0.85, 0.45)),
                         (3.8, (-0.3, -0.85, 0.45)), (4.25, (-0.25, 0.0, 1.0), 'io'), (6.9, (-0.25, 0.0, 1.0)), (7.2, (-0.6, 0.0, 0.8), 'io'),
                         (7.8, (-0.6, 0.0, 0.8)), (8.3, (-0.25, 0.0, -1.0), 'out'), (9.5, (-0.25, 0.0, -1.0)), (9.68, (-1.0, 0.0, 0.12), 'io'),
                         (9.98, (-1.0, 0.0, 0.12)), (10.15, (-0.1, -0.3, 1.0), 'out'), (10.6, (-0.1, -0.4, 0.9)), (11.0, (-0.2, 0.5, 0.8), 'io'),
                         (11.4, (-0.1, 0.7, 0.7)), (12, (-0.1, 0.7, 0.7))])
    turn(P, -1, nkey(lt, [(0, (0.3, -0.85, 0.45)), (1.8, (0.3, -0.85, 0.45)), (2.05, (0.0, 0.2, 1.0), 'out'), (2.3, (0.45, -0.6, 0.6)),
                          (3.8, (0.45, -0.6, 0.6)), (4.2, (0.2, -0.5, 0.85), 'io'), (5.8, (0.2, -0.5, 0.85)), (6.2, (0.6, 0.0, 0.8), 'out'),
                          (7.8, (0.6, 0.0, 0.8)), (8.3, (0.25, 0.0, -1.0), 'out'), (9.5, (0.25, 0.0, -1.0)), (9.68, (1.0, 0.0, 0.12), 'io'),
                          (9.98, (1.0, 0.0, 0.12)), (10.15, (0.1, -0.3, 1.0), 'out'), (10.6, (0.1, -0.4, 0.9)), (11.0, (0.15, -0.95, 0.3), 'io')]))
    turn(P, 1, nkey(lt, [(0, (-0.45, -0.6, 0.6)), (1.8, (-0.45, -0.6, 0.6)), (2.05, (0.0, 0.2, 1.0), 'out'), (2.3, (-0.3, -0.85, 0.45)),
                         (3.8, (-0.3, -0.85, 0.45)), (4.25, (-0.25, 0.0, 1.0), 'io'), (6.9, (-0.25, 0.0, 1.0)), (7.2, (-0.6, 0.0, 0.8), 'io'),
                         (7.8, (-0.6, 0.0, 0.8)), (8.3, (-0.25, 0.0, -1.0), 'out'), (9.5, (-0.25, 0.0, -1.0)), (9.68, (-1.0, 0.0, 0.12), 'io'),
                         (9.98, (-1.0, 0.0, 0.12)), (10.15, (-0.1, -0.3, 1.0), 'out'), (10.6, (-0.1, -0.4, 0.9)), (11.0, (-0.2, 0.5, 0.8), 'io'),
                         (11.4, (-0.1, 0.7, 0.7)), (12, (-0.1, 0.7, 0.7))]))
    # finger life: a riffle in the releasing hand, a slow ripple in the catching one, writhing in the dark
    relL = 1.0 if lt < 2.0 else 0.0
    P['ripL'] = (0.10 * relL + 0.05 * (1 - relL)) * (1 - seg(lt, 3.7, 3.9)) + 0.22 * seg(lt, 4.2, 4.4) * (1 - seg(lt, 5.7, 5.9)) \
        + 0.42 * seg(lt, 6.2, 6.4) * (1 - seg(lt, 7.7, 7.9))
    P['ripR'] = (0.05 * relL + 0.10 * (1 - relL)) * (1 - seg(lt, 3.7, 3.9)) + 0.42 * seg(lt, 7.0, 7.2) * (1 - seg(lt, 7.7, 7.9))
    P['ripfL'] = 6.5 if (lt < 2.0) else (1.6 if 6.0 < lt < 8.0 else 1.1)
    P['ripfR'] = 6.5 if (2.0 <= lt < 3.9) else (1.75 if 6.0 < lt < 8.0 else 1.1)
    # in the dark the hands go to silhouette and grow a touch toward us: only the rings burn
    dk = seg(lt, 6.15, 6.3) * (1 - seg(lt, 7.75, 7.95))
    P['silL'] = P['silR'] = dk
    P['hscale'] = 1.0 + 0.35 * dk + 0.12 * seg(lt, 10.05, 10.2) * (1 - seg(lt, 10.5, 11.0))
    if 6.2 < lt < 7.8:
        w = 2 * math.pi * 0.55 * (lt - 6.2)
        P['rollL'] = P['rollL'] + 0.9 * math.sin(w)
        P['handL'] += 0.35 * math.sin(w * 1.3 + 0.5)
        if lt > 7.0:
            ww_ = seg(lt, 7.0, 7.3)
            P['rollR'] = P['rollR'] + 0.9 * math.sin(w + 1.3) * ww_
            P['handR'] += 0.35 * math.sin(w * 1.3 + 2.0) * ww_
    # the burst: fingers fly open one after another and overshoot (only ever away from the deck they held)
    P['foL'] = succession(lt, 10.05, 0.1, 1.2) + succession(lt, 9.72, 0.08, -0.3, order=(3, 2, 1, 0))
    P['foR'] = succession(lt, 10.05, 0.1, 1.2) + succession(lt, 9.72, 0.08, -0.3, order=(3, 2, 1, 0))
    # the tap on the deck at the end
    if lt > 11.5:
        P['foR'] = P['foR'] + np.array([0.5 * math.exp(-((lt - 11.75) / 0.05) ** 2), 0, 0, 0])

def s2_layers(P, lt):
    """grip guards: while a hand holds a card flat against its fingers (or balances the plate) its overlapping
    action may only straighten the fingers"""
    gl = seg(lt, 8.25, 8.36) * (1 - seg(lt, 9.52, 9.6))
    gr = seg(lt, 8.55, 8.66) * (1 - seg(lt, 9.52, 9.6))
    grip_guard(P, -1, gl)
    grip_guard(P, 1, max(gr, s2_wheel_weight(lt)))
    if s2_wheel_weight(lt) > 0 and P.get('foR') is not None:
        fo = np.asarray(P['foR'], float).copy(); fo[0] *= 1 - s2_wheel_weight(lt); P['foR'] = fo
    lat = P.get('latR')
    if lat is not None and s2_wheel_weight(lt) > 0:
        la = np.asarray(lat, float).copy(); la[0] *= 1 - s2_wheel_weight(lt); P['latR'] = la

def s2_home_t(i):
    """when card i starts its flight home (all of them are on the deck before the tap)"""
    return 10.75 + 0.6 * i / S2G.NC

S2_HOME_DUR = 0.36

def s2_cards(P, lt):
    """every card of the flourish at lt: [(pose, idx, alpha, label)] (world 3D poses)"""
    GL = ZB.hand_geom(P, -1); GRh = ZB.hand_geom(P, 1)
    out = []
    NC_ = S2G.NC
    caps = None
    def free(ps, margin=1.5):
        nonlocal caps
        if caps is None: caps = S2G.colliders(P)
        return S2G.push_out(ps, caps, margin)
    # ---- the waterfall's packets and stream
    pk_n = int(round(5 * (1 - seg(lt, 3.85, 4.1))))
    stream = None
    if lt < 4.95:
        FL = S2G.deck_frame(P, -1, GL); FR = S2G.deck_frame(P, 1, GRh)
        for k in range(pk_n):
            out.append((S2G.deck_card(P, FL, k), 60 + k, 1.0, f'pkL{k}'))
            out.append((S2G.deck_card(P, FR, k), 70 + k, 1.0, f'pkR{k}'))
        TA = S2G.deck_card(P, FL, pk_n, lift=0.4); TB = S2G.deck_card(P, FR, pk_n, lift=0.4)
        nA = S2G.deck_normal_world(P, FL); nB = S2G.deck_normal_world(P, FR)
        q = S2G.stream_path(TA, TB, nA, nB)
        off = lt * 1.35 if lt < 2.0 else 2.0 * 1.35 - (lt - 2.0) * 1.35
        stream = (q, off, TA, TB)
    D = S2G.disc_frame(P, GRh) if 3.8 < lt < 7.3 else None
    op = back_out(seg(lt, 4.1, 4.7), 1.2)
    rot = 2 * math.pi * 1.7 * max(0.0, lt - 4.0)
    EL = ER = None
    if 7.9 < lt < 9.8:
        sl = 60.0 * (1 - seg(lt, 8.25, 8.37)) + 90.0 * seg(lt, 9.54, 9.66)
        sr = 60.0 * (1 - seg(lt, 8.56, 8.68)) + 90.0 * seg(lt, 9.54, 9.66)
        EL = S2G.snake_end_pose(P, -1, GL, slide=sl); ER = S2G.snake_end_pose(P, 1, GRh, slide=sr)
        T = S2G.pose_center(ER) - S2G.pose_center(EL)
        EL = S2G.align_to(EL, T); ER = S2G.align_to(ER, T)
    clapC = s2_clap_centre(P)
    cx = P['x'] + 10
    ylim = S2G.arm_top(P) if EL is not None else None
    rib_cache = {}
    def rib_pose(i):
        """card i's place in the ribbon: the end cards in the pinches; next to the hands the ribbon runs behind the
        hand and the arm, past them it bows out in front of the arms"""
        if i in rib_cache: return rib_cache[i]
        if i == 0: ps = EL
        elif i == NC_ - 1: ps = ER
        else:
            ps = S2G.snake_card(i, lt, EL, ER)
            m = min(i, NC_ - 1 - i) / (NC_ - 1)
            nonlocal caps
            if caps is None: caps = S2G.colliders(P)
            # next to the hands the ribbon runs behind the hand (pushed straight back until clear); past them it
            # bows out toward us, over the arms (pushed straight forward until clear)
            ps = S2G.push_dir(ps, caps, (0.0, 0.0, -1.0 if m < 0.13 else 1.0), margin=2.0)
        rib_cache[i] = ps
        return ps
    for i in range(NC_):
        u0 = i / NC_
        lab = f'c{i}'
        def st_pose():
            q, off, TA, TB = stream
            return S2G.stream_card(q, (u0 + off) % 1.0, TA, TB)
        def disc_pose(radial=0.0):
            ps = S2G.disc_card(D, i, op, rot)
            if radial:
                c = S2G.pose_center(ps); r = c - D['hub']; r = r - D['N'] * (r @ D['N'])
                ps = S2G.translate(ps, S2G.unit(r) * radial)
            return ps
        def helix_pose(th=None, t_=None):
            return S2G.helix_card(P, i, lt if t_ is None else t_, th)
        def ribbon_pose():
            if i == 0: return EL
            if i == NC_ - 1: return ER
            return S2G.snake_card(i, lt, EL, ER)
        t_in = 3.85 + i * 0.018
        if lt < t_in:
            out.append((st_pose(), i, 1.0, lab)); continue
        k = ease_io(seg(lt, t_in, t_in + 0.35))
        if k < 1:
            # out of the stream to just beyond its place on the plate, then slid in along its own length
            if k < 0.78:
                ps = ZB.pose_blend(st_pose(), disc_pose(70.0), k / 0.78, arc=(0.0, -60.0, 90.0))
                out.append((free(ps), i, 1.0, lab))
            else:
                out.append((free(disc_pose(70.0 * (1 - (k - 0.78) / 0.22))), i, 1.0, lab))
            continue
        t_out = 5.85 + i * 0.018
        if lt < t_out:
            out.append((disc_pose(), i, 1.0, lab)); continue
        k = seg(lt, t_out, t_out + 0.4)
        if k < 1:
            # slid out of the plate along its length, off to the side of the helix's cylinder, round it to its slot
            the = 0.3 + 2 * math.pi * round((S2G.helix_th(i, lt) - 0.3) / (2 * math.pi))
            if k < 0.12:
                out.append((disc_pose(90.0 * ease_io(k / 0.12)), i, 1.0, lab))
            elif k < 0.42:
                ps = ZB.pose_blend(disc_pose(90.0), helix_pose(the), ease_io((k - 0.12) / 0.3), arc=(30.0, -20.0, 70.0))
                out.append((free(ps), i, 1.0, lab))
            else:
                out.append((free(helix_pose(lerp(the, S2G.helix_th(i, lt), ease_io((k - 0.42) / 0.58)))), i, 1.0, lab))
            continue
        # the helix unwinds to the front: each card rounds the near side of the cylinder into the curtain standing in
        # front of him (done before his arms sweep out through where the cylinder was), then flies to its place in
        # the ribbon, left to right, the end cards into the pinches
        t_a = 7.28 + 0.28 * u0
        if lt < t_a:
            out.append((free(helix_pose()), i, 1.0, lab)); continue
        uu = i / (NC_ - 1)
        T_arr = 8.37 + 0.31 * uu
        t_b = T_arr - 0.3
        if lt < t_b:
            ka = seg(lt, t_a, t_a + 0.38)
            if ka >= 1:
                out.append((free(S2G.curtain_card(P, i, lt)), i, 1.0, lab)); continue
            e = ease_io(ka)
            th0 = S2G.helix_th(i, t_a)
            thA = S2G.curtain_th(P, i); thA = thA + 2 * math.pi * round((th0 - thA) / (2 * math.pi))
            th = lerp(S2G.helix_th(i, lt), thA, e)
            yy = lerp(S2G.helix_y(i, lt), S2G.curtain_y(i, lt), e)
            ps = S2G.helix_card(P, i, lt, th=th, yy=yy)
            if e > 0.55:
                ps = ZB.pose_blend(ps, S2G.curtain_card(P, i, lt), smooth((e - 0.55) / 0.45))
            out.append((free(ps), i, 1.0, lab)); continue
        if lt < T_arr and EL is not None:
            kb = seg(lt, t_b, T_arr)
            A_ = S2G.curtain_card(P, i, lt); B_ = rib_pose(i)
            e = ease_io(kb)
            ps = ZB.pose_blend(A_, B_, e, arc=(0.0, -70.0, 0.0))
            # depth first (while it is still clear of the arms on screen), then across
            zA, zB = S2G.pose_center(A_)[2], S2G.pose_center(B_)[2]
            zc = lerp(zA, zB, ease_io(clamp(kb / 0.6)))
            ps = S2G.translate(ps, np.array([0.0, 0.0, zc - S2G.pose_center(ps)[2]]))
            out.append((ps if kb > 0.92 else free(ps), i, 1.0, lab)); continue
        if lt < 9.6:
            out.append((rib_pose(i), i, 1.0, lab)); continue
        if lt < 10.0:
            # the accordion: the ribbon keeps its wave while the hands sweep in, its cards bunching up; as the hands
            # close in, the wave folds down into a deck squeezed between the palms
            exL = s2_clap_extent(P, -1, clapC) + 0.8; exR = s2_clap_extent(P, 1, clapC) - 0.8
            span = max(exR - exL, S2_GAP)
            fold = 1.0 if EL is None else smooth(clamp((S2_FOLD_HI - span) / (S2_FOLD_HI - S2_FOLD_LO)))
            if fold < 1:
                rib = rib_pose(i)
            else:
                rib = None
            yc = clapC[1]; zc = clapC[2]
            hw, hh = CW * S2G.SC * 1.25 / 2, CH * S2G.SC * 1.25 / 2
            # face to us, overlapping left to right across the gap between the palms, stacked in depth; squeezed to the
            # width of one card they are the deck, held by its long edges
            x = exL + hw + max(span - 2 * hw, 0.0) * (i + 0.5) / NC_
            dk = S2G.frame_pose(np.array([x, yc, zc + (i - (NC_ - 1) / 2) * S2_DZ]),
                                np.array([hw, 0.0, 0.0]), np.array([0.0, hh, 0.0]))
            if rib is not None:
                dk = free(ZB.pose_blend(rib, dk, fold), 0.5)
            out.append((dk, i, 1.0, lab)); continue
        # ---- the blizzard and the way home
        bC = s2_burst_centre()
        D0 = S2G.clap_deck_card(i, bC, S2_DZ)
        tt = s2_home_t(i)
        if lt < tt:
            ps, den = S2G.project_pose(S2G.burst_card(i, lt - 10.0, D0), z0=bC[2])
            if den < 170: continue
            out.append((ps, i, 1.0, lab)); continue
        kh = seg(lt, tt, tt + S2_HOME_DUR)
        F = S2G.deck_frame(P, -1, GL)
        slot = S2G.deck_card(P, F, i, dl=S2G.DLW)
        if kh >= 1:
            out.append((slot, i, 1.0, lab)); continue
        st, den = S2G.project_pose(S2G.burst_card(i, tt - 10.0, D0), z0=bC[2])
        if den < 170:
            v, _, _ = S2G._bz(i)
            d = np.array([v[0], v[1]]); d /= (np.linalg.norm(d) + 1e-9)
            st = ZB.pose_card(960 + d[0] * 1300, 540 + d[1] * 900, 0.0, S2G.SC * 3.0, z=600.0)
        # in from the side away from the tapping hand, sliding flat onto the top of the deck
        nW = S2G.deck_normal_world(P, F)
        Cs, e1, e2, n_, hu, hv = S2G.card_frame(slot)
        eS = e1 if abs(e1[0]) >= abs(e2[0]) else e2
        if eS[0] > 0: eS = -eS
        side = S2G.translate(slot, nW * 10.0 + eS * 150.0)
        if kh < 0.7:
            e = ease_in(kh / 0.7, 1.5)
            out.append((free(ZB.pose_blend(st, side, e, arc=(0.0, -120.0, 160.0))), i, 1.0, lab))
        else:
            e = ease_out((kh - 0.7) / 0.3, 2)
            out.append((ZB.pose_blend(side, slot, e), i, 1.0, lab))
    return out

def resolve_contacts(P, cards, sides=(-1, 1)):
    """the last word on contact: every card is measured against the hands and arms with the checker's own exact test
    (stage px) and, if it touches, moved the least distance that clears it"""
    import zcheck as ZC
    bodies = [ZC.Body(P, sd) for sd in sides]
    return [(ZC.resolve(bodies, ps), idx, al, lab) for (ps, idx, al, lab) in cards]

@shot(4.0, 16.0)
def S2(t, lt):
    P = follow(s2_pose, lt)
    s2_tame_sleeves(P, lt)
    s2_layers(P, lt)
    if s2_clap_weight(lt) > 0:
        s2_clap_solve(P, lt)              # re-seat the palms on the deck after the wrist drag
    if s2_tap_weight(lt) > 0:
        s2_tap_solve(P, lt, iters=2)      # re-seat the fingertip on the deck after the wrist drag
    cards = resolve_contacts(P, s2_cards(P, lt))
    dark = key(lt, [(6.1, 0.0), (6.22, 1.0, 'out'), (7.7, 1.0), (7.98, 0.0, 'inn')])
    P2 = dict(P)
    if dark > 0.01:
        P2['rimL'] = P2['rimR'] = dark; P2['silL'] = P2['silR'] = max(P['silL'], dark)
    # cards behind his body are drawn before it (their own depth-sorted group); the rest share the hands' z-buffer
    Zb = ZB.ZGroup('S2back'); Z = ZB.ZGroup('S2')
    # both arms -- sleeve, forearm, hand -- go into the depth buffer with the cards
    Z.hand(P2, -1, arm=True, arm_dark=0.9 * dark); Z.hand(P2, 1, arm=True, arm_dark=0.9 * dark)
    for (ps, idx, al, lab) in cards:
        if float(ps['Q'][:, 2].max()) < 0.0:
            Zb.pose(ps, idx=idx, alpha=al, label=lab)
            Z.pose(ps, idx=idx, alpha=al, label=lab, layer='back')
        else:
            Z.pose(ps, idx=idx, alpha=al, label=lab)
    centres = [(lab, S2G.pose_center(ps)) for (ps, idx, al, lab) in cards]
    trails = {}
    if dark > 0.01:
        for d_ in range(1, 6):
            Pd = follow(s2_pose, lt - d_ * 0.035)
            s2_layers(Pd, lt - d_ * 0.035)
            for (ps, idx, al, lab) in s2_cards(Pd, lt - d_ * 0.035):
                trails.setdefault(lab, []).append(S2G.pose_center(ps))
    def lit_trail(c, g, lab, p0):
        tr = [p0] + trails.get(lab, [])
        if len(tr) < 2: return
        c.move_to(*tr[0][:2])
        for q in tr[1:]: c.line_to(*q[:2])
        c.set_line_width(3); c.set_source_rgba(1.0, 0.85, 0.45, 0.5 * dark); c.stroke()
        g.move_to(*tr[0][:2])
        for q in tr[1:]: g.line_to(*q[:2])
        g.set_line_width(7); g.set_source_rgba(1.0, 0.75, 0.35, 0.45 * dark); g.stroke()
    def quad_glow(g, ps, a):
        Q = ps['Q']
        g.move_to(*Q[0][:2])
        for q in Q[1:]: g.line_to(*q[:2])
        g.close_path(); g.set_source_rgba(1.0, 0.95, 0.85, a); g.fill()
    def draw_body(c, g):
        if dark <= 0.01:
            Zb.render(c, g)
            draw_conjurer(c, g, P, skip_hands=True, skip_arms=True)
            return
        draw_conjurer(c, g, P, skip_hands=True, skip_arms=True)
        # LIGHTS OUT: the stage drops to black; only the cards glow, and two cartoon eyes in the dark
        c.rectangle(-3000, -3000, 8000, 8000); c.set_source_rgba(0.02, 0.015, 0.05, 0.9 * dark); c.fill()
        for (ps, idx, al, lab) in cards:
            if float(ps['Q'][:, 2].max()) < 0.0:
                lit_trail(c, g, lab, S2G.pose_center(ps)); quad_glow(g, ps, 0.16 * dark)
        Zb.render(c, g)
        # the far side of the helix passes behind him: his body, dark, in front of it
        c.push_group()
        draw_conjurer(c, None, P, skip_hands=True, skip_arms=True)
        c.set_operator(cairo.OPERATOR_ATOP)
        c.rectangle(-3000, -3000, 8000, 8000); c.set_source_rgba(0.02, 0.015, 0.05, 0.9 * dark); c.fill()
        c.pop_group_to_source(); c.paint()
        HS_ = 1.55 * P['s']
        for (ex, ey, sc_) in ((22, -104, 1.0), (60, -108, 0.75)):
            q = head_point(P, (ex, ey))
            rx, ry = 15 * sc_ * HS_ * 1.15, 11 * sc_ * HS_ * 1.25
            blink = 0.12 if 6.9 < lt < 7.0 else 1.0
            ellipse(c, q[0], q[1], rx, ry * blink, 0.08, PAL['white'][:3] + (dark,))
            ellipse(g, q[0], q[1], rx * 1.3, ry * 1.3 * blink, 0.08, (1, 1, 1, 0.5 * dark))
            if blink > 0.5:
                circle(c, q[0] + P['pup'][0] * 6 * sc_ * HS_, q[1] + P['pup'][1] * 4 * sc_ * HS_, 5.5 * sc_ * HS_, (0.02, 0.015, 0.05, dark))
        for (ps, idx, al, lab) in cards:
            if float(ps['Q'][:, 2].max()) >= 0.0:
                lit_trail(c, g, lab, S2G.pose_center(ps)); quad_glow(g, ps, 0.16 * dark)
    def draw_front(c, g):
        # the hands and every card in front of his body: one depth buffer
        Z.render(c, g)
        # the detonation: a starburst on the glow layer
        if 10.0 <= lt < 10.38:
            kb = seg(lt, 10.0, 10.38)
            star_path(g, 960, 300, 900 * ease_out(kb), 120 * (1 - kb), n=12, rot=kb); g.set_source_rgba(1.0, 0.92, 0.7, 1 - kb); g.fill()
            star_path(c, 960, 300, 380 * ease_out(kb), 40 * (1 - kb), n=12, rot=-kb); c.set_source_rgba(*PAL['white'][:3], 0.8 * (1 - kb)); c.fill()
        for j, (lab, p) in enumerate(centres):
            i = int(lab[1:]) if lab.startswith('c') else -1
            if i >= 0 and i % 3 == 0 and lt < 10.4:
                tw = 0.5 + 0.5 * math.sin(lt * 23 + i * 1.7)
                star_path(g, p[0], p[1], 14 * tw + 3, 3, rot=lt * 3 + i); g.set_source_rgba(1.0, 0.95, 0.8, 0.9 * tw); g.fill()
        # tap sparkle, where the fingertip meets the deck
        if 11.7 < lt < 12.0:
            k = seg(lt, 11.7, 12.0)
            tp = hand_anchor(P, 1, 'tip0')
            star_path(g, tp[0], tp[1], 40 * (1 - k), 8 * (1 - k)); g.set_source_rgba(*PAL['white']); g.fill()
    # opens tight inside the waterfall, rides its swing, whips across on the hand swap, then eases out to the body
    cam = key(lt, [(0, (1030, 300, 1.6)), (1.75, (910, 330, 1.45), 'io'), (2.3, (1020, 310, 1.55), 'back'), (3.3, (990, 370, 1.35), 'io'),
                   (3.85, (960, 430, 1.14), 'io'), (4.15, (1150, 390, 1.5), 'out'), (5.8, (1140, 400, 1.58), 'io'),
                   (6.15, (960, 540, 1.0), 'out'), (7.85, (960, 560, 1.06), 'io'), (8.35, (960, 500, 1.0), 'out'), (9.6, (960, 470, 1.02)),
                   (9.82, (960, 380, 1.18), 'inn'), (10.05, (960, 500, 0.94), 'out'), (10.8, (930, 540, 1.0), 'io'),
                   (11.3, (880, 580, 1.12), 'io'), (11.6, (860, 600, 1.2), 'io'), (12, (860, 600, 1.2))])
    shake = None
    if 10.0 <= lt < 10.5:
        ks = 1 - seg(lt, 10.0, 10.5)
        shake = (28 * ks * math.sin(lt * 97), 22 * ks * math.cos(lt * 83))
    postfx = None
    if 10.0 <= lt < 10.09:
        postfx = lambda img: img * 0.45 + 0.55
    if lt < 4.1:
        cam = (cam[0], cam[1], cam[2], 0.05 * math.sin(lt * math.pi * 0.5) * (1 - seg(lt, 3.5, 4.1)))
    return dict(bg=black(960, 520, 1000, 0.9), draw=[draw_body, draw_front], glow=0.9, look=dict(vign=0.4), cam=cam,
                shake=shake, postfx=postfx, zg=[Z])

# S2 sound: riffles under the waterfall, fwips as the fan wheel snaps open, the snake, the slap, the blizzard
ev(4.05, 'riffle', dur=3.7, gain=0.28)
ev(7.9, 'whoosh', dur=0.4, gain=0.5); ev(8.15, 'card_flick', gain=0.8); ev(8.3, 'riffle', dur=0.5, gain=0.5)
ev(9.85, 'whoosh', dur=0.5, gain=0.5); ev(10.1, 'riffle', dur=1.8, gain=0.3)
ev(11.95, 'whoosh', dur=0.5, gain=0.6); ev(12.35, 'snake', dur=1.45, gain=0.9)
ev(13.71, 'clap', gain=1.0)
ev(14.0, 'blizzard', dur=1.6, gain=1.0); ev(14.0, 'boom', gain=1.0)
for _k in range(14):
    ev(14.9 + _k * 0.066, 'card_flick', gain=0.35, pan=-0.5 + (_k % 5) * 0.2)

# =====================================================================================
# S3  16-24 : the rising card that will not stay down -> the Ace of Stars wakes, escapes up his arm and down his nose
# =====================================================================================

S3_BASE = dict(x=700, y=1660, s=1.45)
S3_SLAM = 4.32   # the hand hits the deck
DECK_SC = 1.15
ACE_SC = 1.05

def s3_rise(lt):
    if lt >= 2.5: return 0.0
    return key(lt, [(0, 0), (0.3, 0), (0.42, 75, 'back'), (0.85, 75), (1.0, 0, 'inn'), (1.4, 0), (1.52, 125, 'back'), (1.95, 125), (2.15, 0, 'inn'), (2.5, 0)])

def s3_pose(lt, solve=False):
    P = pose(**S3_BASE, face=1, lean=key(lt, [(0, 30), (3.4, 30), (3.6, -30, 'out'), (4.05, 0), (4.22, -10), (4.33, 28, 'out'), (4.8, 32), (5.04, -18, 'out'), (5.6, 0), (7, 10)]),
             head=key(lt, [(0, 0.05), (3.35, 0.05), (3.5, -0.18, 'out'), (4.05, 0.0), (4.22, -0.06), (4.33, 0.12, 'out'), (4.62, 0.1), (4.8, 0.17), (4.98, 0.17), (5.06, -0.14, 'out'), (5.4, -0.1), (5.8, 0.12), (6.5, 0.2), (7.2, 0.05)]),
             head_dx=key(lt, [(0, 0), (3.35, 0), (3.5, -30, 'out'), (4.2, 0), (4.98, 0), (5.06, -45, 'out'), (5.4, -10), (5.8, 0)]),
             armR=(0, 0), armL=(0, 0))
    # deck hand fixed in screen space with a small idle drift; the slam knocks it down and it springs back
    rec = 0.0
    if lt > S3_SLAM:
        tt = lt - S3_SLAM
        rec = 46 * math.exp(-tt * 9) * math.cos(tt * 26)
    deck_pt = np.array([1330 + 8 * math.sin(lt * 2), 760 + 6 * math.sin(lt * 2.6) + rec])
    # right hand (v11): the deck -- a real stack of cards -- held up in the display grip, fingers flat behind it, the
    # thumb on its face; the wrist is solved so the deck's centre sits exactly on deck_pt
    GR_ = S3G.place_deck_hand(P, lt, deck_pt, iters=4 if solve else 1)
    P['ripR'] = 0.0
    P['dragR'] = 0.0
    P['hscale'] = 1.0
    # pushing / slamming / grabbing left hand
    top = deck_pt + np.array([0, -100])
    nose = None
    rise_ = s3_rise(lt)
    lx = key(lt, [(0, 690), (0.45, 700), (0.72, top[0] - 128, 'out'), (0.85, top[0] - 122), (1.0, top[0] - 120, 'inn'), (1.25, 690), (1.55, 700),
                  (1.8, top[0] - 118, 'out'), (1.95, top[0] - 116), (2.15, top[0] - 116, 'inn'), (2.4, 700), (3.6, 690), (4.0, 760, 'io'),
                  (4.2, top[0] - 120, 'out'), (4.25, top[0] - 125), (S3_SLAM, top[0] - 128, 'inn'), (4.62, top[0] - 128),
                  (4.8, top[0] - 150, 'out'), (5.18, top[0] - 148), (5.26, top[0] - 80, 'out'), (5.5, top[0] - 120), (5.85, 820, 'io'),
                  (6.18, 860, 'io'), (6.38, 905, 'out'), (6.62, 880), (7.0, top[0] - 128, 'io'), (8, top[0] - 128)])
    ly = key(lt, [(0, 990), (0.45, 985), (0.72, top[1] - 75 - 275, 'out'), (0.85, top[1] - 75 - 250), (1.0, top[1] - 250, 'inn'), (1.25, 965), (1.55, 960),
                  (1.8, top[1] - 125 - 70, 'out'), (1.95, top[1] - 125 - 22), (2.15, top[1] - 22, 'inn'), (2.4, 960), (3.6, 970), (4.0, 760, 'io'),
                  (4.2, top[1] - 380, 'out'), (4.25, top[1] - 395), (S3_SLAM, top[1] - 24, 'inn'), (4.4, top[1] - 16), (4.62, top[1] - 24),
                  (4.8, top[1] - 215, 'out'), (5.18, top[1] - 205), (5.26, top[1] - 330, 'out'), (5.5, top[1] - 300), (5.85, 760, 'io'),
                  (6.18, 640, 'io'), (6.38, 560, 'out'), (6.62, 600), (7.0, top[1] - 30, 'io'), (8, top[1] - 30)])
    # a tremble while he stares at the empty deck
    if 4.8 < lt < 5.18:
        lx += 3 * math.sin(lt * 90); ly += 3 * math.cos(lt * 77)
    P['armL'] = arm_target_for_screen(P, -1, (lx, ly))
    P['elbL'] = 1.0
    P['orderL'] = 0
    P['drapeL'] = 0.45
    # long axis of the left hand
    aimL_ = key(lt, [(0, 1.2), (0.45, 0.9), (0.72, 1.12, 'out'), (1.0, 1.05, 'inn'), (1.12, 0.2, 'out'), (1.25, 0.9), (1.55, 0.9),
                        (1.8, -0.15, 'out'), (2.15, 0.05, 'inn'), (2.4, 0.9), (3.6, 0.9), (4.0, -0.6, 'io'),
                        (4.2, -1.05, 'out'), (S3_SLAM, 0.02, 'inn'), (4.62, 0.0), (4.8, 0.18, 'out'), (5.18, 0.15), (5.26, -0.9, 'out'),
                        (5.5, -0.75), (5.85, -0.2, 'io'), (6.18, -1.0, 'io'), (6.38, -0.45, 'out'), (6.62, -0.6), (7.0, 0.05, 'io'), (8, 0.05)])
    aim(P, -1, aimL_)
    P['hsL'] = hkey(lt, [(0, 'relax'), (0.45, 'relax'), (0.72, 'point', 'out'), (1.0, 'point'), (1.12, 'splay', 'out'), (1.3, 'relax', 'io'),
                         (1.6, 'relax'), (1.8, 'flat', 'out'), (2.15, ('flat', 'splay', 0.5), 'inn'), (2.4, 'relax', 'io'), (3.6, 'relax'),
                         (4.0, 'claw', 'io'), (4.2, 'splay', 'out'), (S3_SLAM - 0.02, ('flat', 'splay', 0.6), 'inn'), (4.62, ('flat', 'relax', 0.4)),
                         (4.8, 'relax', 'io'), (5.18, 'relax'), (5.26, 'fist', 'out'), (5.55, 'fist'), (5.85, 'present', 'io'),
                         (6.18, 'claw', 'io'), (6.38, 'fist', 'out'), (6.62, 'fist'), (7.0, 'relax', 'io'), (8, 'relax')])
    # fingertips buckle back on contact; on the slam the whole hand slaps flat and the fingers wobble
    fo = np.zeros(4)
    if 0.8 < lt < 1.05:
        fo[0] -= 0.35 * smooth(seg(lt, 0.8, 0.95)) * (1 - seg(lt, 0.98, 1.05))
    if lt > S3_SLAM:
        tt = lt - S3_SLAM
        fo += np.array([-0.5 * math.exp(-tt * 7) * math.cos(tt * 34 - i * 0.7) for i in range(4)])
    fo += succession(lt, 5.18, 0.08, -1.3)
    fo += succession(lt, 6.3, 0.08, -1.3)
    # the drum: tap-tap-tap-tap, pinky to index, twice, while he glares
    if lt > 7.0:
        for i in range(4):
            for rep in (0, 1):
                tc = 7.18 + rep * 0.42 + (3 - i) * 0.075
                fo[i] += 0.55 * math.exp(-((lt - tc) / 0.035) ** 2) - 0.25 * math.exp(-((lt - tc + 0.06) / 0.04) ** 2)
    P['foL'] = fo
    wt = (smooth(seg(lt, 1.62, 1.76)) * (1 - smooth(seg(lt, 2.2, 2.36))) + smooth(seg(lt, 4.12, 4.26)) * (1 - smooth(seg(lt, 4.66, 4.86)))
          + smooth(seg(lt, 6.8, 6.98)))
    if wt > 0:
        hs_ = dict(P['hsL'])
        hs_['tspread'] = lerp(hs_['tspread'], 0.12, wt); hs_['topp'] = lerp(hs_['topp'], 0.0, wt)
        hs_['tflex'] = np.asarray(hs_['tflex'], float) * (1 - wt)
        P['hsL'] = hs_
    tnL_ = nkey(lt, [(0, (0.6, 0.0, 0.8)), (0.45, (0.3, 0.6, 0.7)), (0.72, (0.0, 1.0, 0.25)), (1.25, (0.4, 0.3, 0.85)),
                     (1.6, (0.3, 0.6, 0.7)), (1.8, (0.0, 1.0, 0.15)), (2.4, (0.4, 0.3, 0.85)), (3.6, (0.4, 0.3, 0.85)),
                     (4.0, (0.0, 1.0, 0.3)), (S3_SLAM, (0.0, 1.0, 0.1)), (4.8, (0.0, 1.0, 0.25)), (5.18, (0.0, 1.0, 0.25)),
                     (5.26, (-0.3, 0.5, -0.8), 'out'), (5.55, (-0.3, 0.5, -0.8)), (5.85, (0.0, -0.8, 0.6), 'io'),
                     (6.18, (0.6, 0.0, 0.8), 'io'), (6.38, (-0.2, 0.3, -0.9), 'out'), (7.0, (0.0, 1.0, 0.3), 'io')])
    turn(P, -1, tnL_)
    P['_aimL'] = aimL_; P['_tnL'] = tnL_
    P['ripL'] = 0.08 * (1 - seg(lt, 0.4, 0.5)) + 0.22 * seg(lt, 5.85, 5.95) * (1 - seg(lt, 6.1, 6.2))
    if lt < S3_SLAM + 0.3:
        P['dragL'] = 1.4
    # face acting
    P['eye'] = key(lt, [(0, 1.0), (4.98, 1.0), (5.05, 1.4, 'out'), (5.3, 1.25), (5.6, 1.0)])
    P['lid'] = key(lt, [(0, 0.55), (0.3, 0.3), (1.0, 0.5), (1.4, 0.25), (2.0, 0.55), (2.5, 0.0), (3.6, 0.0), (4.05, 0.0), (4.2, 0.3), (S3_SLAM, 0.75),
                        (4.42, 0.5), (4.62, 0.5), (4.75, 0.0), (6.8, 0.0), (7.2, 0.45)])
    P['brow'] = key(lt, [(0, 0.1), (0.3, 0.5, 'back'), (0.9, -0.2), (1.4, 0.3, 'back'), (1.8, -0.8), (2.5, 0.9, 'back'), (3.6, 1.0), (4.0, 0.4),
                         (4.2, -1.0, 'out'), (4.45, -0.8), (4.62, -0.8), (4.8, 0.7, 'back'), (4.98, 0.7), (5.05, 1.25, 'back'), (5.4, 0.8), (6.8, 0.6), (7.2, -1.0, 'back')])
    P['smile'] = key(lt, [(0, 0.8), (0.3, 0.3), (1.4, 0.0), (2.5, 0.2), (3.4, 0.0), (4.0, 0.0), (4.2, -0.3), (S3_SLAM, 0.1), (4.45, 1.0, 'out'), (4.62, 1.0),
                          (4.76, -0.1), (4.98, -0.2), (5.05, -0.5), (5.5, 0.0), (7.0, 0.0), (7.3, -0.4)])
    P['mopen'] = key(lt, [(0, 0), (2.5, 0), (2.6, 0.4), (3.0, 0.15), (3.4, 0.15), (3.5, 0.8, 'out'), (4.0, 0.3), (4.2, 0.0), (4.45, 0.12), (4.62, 0.12),
                          (4.8, 0.4, 'out'), (4.98, 0.3), (5.05, 0.95, 'out'), (5.5, 0.5), (6.3, 0.3), (6.5, 0.7), (7.0, 0.1), (7.3, 0.35)])
    P['teeth'] = 1.0
    # gaze
    # ...tracks the Ace off the end of his nose and down out of frame, then turns a slow glare on the audience
    P['pup'] = (key(lt, [(0, 0.9), (2.5, 0.9), (3.0, 0.9), (4.0, 0.6), (4.2, 0.75), (4.62, 0.75), (4.75, 0.85), (4.98, 0.85), (5.04, 0.45, 'out'),
                         (5.35, 0.1), (5.6, -0.2), (6.0, 0.3), (6.5, 0.9), (7.1, 1.0), (7.45, 1.0), (7.65, -0.25, 'out')]),
                key(lt, [(0, 0.3), (2.5, -0.9, 'out'), (3.0, 0.2), (4.0, 0.6), (4.2, 0.9), (4.62, 0.9), (4.75, 1.0), (4.98, 1.0), (5.04, 0.4, 'out'),
                         (5.35, -0.9), (5.6, -1.0), (6.0, 0.3), (6.5, 0.4), (7.1, 1.0), (7.45, 1.0), (7.65, 0.0, 'out')]))
    P['cross'] = key(lt, [(0, 0), (5.7, 0), (5.9, 0.7), (6.4, 0.7), (6.6, 0.0)])
    P['hat_lag'] = (key(lt, [(0, 0), (3.4, 0), (3.55, 40, 'out'), (4.2, -10), (S3_SLAM, -10), (4.42, 35, 'out'), (4.75, 0), (5.04, 0), (5.12, 55, 'out'), (5.6, 0)])
                    + 10 * math.sin(lt * 7) * seg(lt, 7.0, 7.4), 0)
    P['sleeve_lag'] = (0, 0)
    if solve:
        s3_left_contacts(P, lt, GR_)
    return P, deck_pt

S3_FWD = 38.0     # the flat left hand meets the deck's top with its palm a little forward of it, clear of the right
                  # hand's fingertips that peek over the deck from behind

def _s3_orient_left(P):
    aim(P, -1, P['_aimL'])
    turn(P, -1, P['_tnL'])

def _s3_blend_left(P, Q, w):
    P['armL'] = tuple(np.asarray(P['armL'], float) * (1 - w) + np.asarray(Q['armL'], float) * w)
    P['zL'] = P.get('zL', 0.0) * (1 - w) + Q.get('zL', 0.0) * w
    _s3_orient_left(P)

def s3_rise_card(P, lt, G):
    """the card that rises out of the deck: inside the stack, just behind its front card"""
    rise = s3_rise(lt)
    if 2.5 <= lt < 2.62:
        rise = 125 + 200 * seg(lt, 2.5, 2.62)
    return S3G.deck_pose(P, G, S3G.RISE_J, rise)

def s3_left_contacts(P, lt, G=None):
    """the left hand's contacts, solved in 3D against the cards' real edges"""
    G = G or ZB.hand_geom(P, 1)
    o = _s3_orient_left
    # the forefinger lands on the rising card's top edge and rides it down into the deck
    wi = ease_io(seg(lt, 0.64, 0.74)) * (1 - ease_io(seg(lt, 1.0, 1.08)))
    if wi > 0:
        mid, up = S3G.top_edge(s3_rise_card(P, lt, G))
        Q = dict(P); S3G.index_onto(Q, mid, o)
        _s3_blend_left(P, Q, wi)
    # the flat hand comes down on it and presses it home
    wf = ease_io(seg(lt, 1.72, 1.8)) * (1 - ease_io(seg(lt, 2.15, 2.24)))
    if wf > 0:
        rc = s3_rise_card(P, lt, G)
        Q = dict(P); o(Q)
        S3G.depth_to(Q, float(rc['Q'][:, 2].mean()) + S3_FWD); o(Q)
        S3G.rest_on(Q, [rc], o, mode='touch', extra=S3G.hand_lines(P, 1))
        _s3_blend_left(P, Q, wf)
    # the slam: flat on the deck's top edge, riding its recoil
    ws = ease_io(seg(lt, 4.24, 4.31)) * (1 - ease_io(seg(lt, 4.62, 4.78)))
    if ws > 0:
        deck = [S3G.deck_pose(P, G, j) for j in range(S3G.DN)]
        Q = dict(P); o(Q)
        S3G.depth_to(Q, S3G.deck_centre(P, G)[1] + S3_FWD); o(Q)
        S3G.rest_on(Q, deck, o, mode='touch' if lt >= S3_SLAM else 'lift', extra=S3G.hand_lines(P, 1))
        _s3_blend_left(P, Q, ws)
    # the drum: fingertips come down on the deck's top edge, never into it
    wd = ease_io(seg(lt, 6.85, 7.0))
    if wd > 0:
        deck = [S3G.deck_pose(P, G, j) for j in range(S3G.DN)]
        Q = dict(P); o(Q)
        S3G.depth_to(Q, S3G.deck_centre(P, G)[1] + S3_FWD); o(Q)
        S3G.rest_on(Q, deck, o, mode='lift', extra=S3G.hand_lines(P, 1))
        _s3_blend_left(P, Q, wd)
    # whatever the blends did, the hand never ends up inside the deck, the rising card or the deck hand
    if 0.6 < lt < 1.2 or 1.65 < lt < 2.5 or 4.1 < lt < 4.95 or lt > 6.8:
        near = [S3G.deck_pose(P, G, j) for j in range(S3G.DN)] + ([s3_rise_card(P, lt, G)] if lt < 2.62 else [])
        S3G.rest_on(P, near, o, mode='lift', extra=S3G.hand_lines(P, 1))

def s3_solved(lt):
    """the deck shot's pose with every contact solved (after the overlapping action)"""
    P, deck_pt = follow(s3_pose, lt)
    grip_guard(P, 1, 1.0)
    P['hand_dynR'] = 0.0
    G = S3G.place_deck_hand(P, lt, deck_pt)
    s3_left_contacts(P, lt, G)
    return P, deck_pt, ZB.hand_geom(P, 1)

def s3_cards(P, lt, G):
    """[(pose, idx, alpha, label)]: the deck, the rising card, the cards the slam squirts out"""
    out = []
    for j in range(S3G.DN):
        out.append((S3G.deck_pose(P, G, j), 3 + j, 1.0, f'deck{j}'))
    if lt < 2.62:
        out.append((s3_rise_card(P, lt, G), 0, 1.0, 'rise'))
    if S3_SLAM <= lt < 5.3:
        for j in range(7):
            out.append((S3G.squirt_pose(P, G, j, lt - S3_SLAM), 40 + j, 1.0, f'sq{j}'))
    return out

def s3_ace(lt, P, deck_pt):
    """returns ace pose or None (while still a plain card)"""
    top_y = deck_pt[1] - CH / 2 * DECK_SC
    A = apose(s=ACE_SC)
    if lt < 2.5:
        return None
    if lt < 3.0:
        # shoots up, spinning, comes back down onto the deck top
        k = seg(lt, 2.5, 3.0)
        y0 = deck_pt[1] - 60
        yl = top_y - (CH / 2 + 58) * ACE_SC
        y = lerp(y0, yl, k) - 420 * math.sin(k * math.pi) * (1 - 0.1 * k)
        A.update(x=deck_pt[0], y=y, flip=math.pi + k * 3 * math.pi, limbs=smooth(seg(k, 0.6, 1.0)), eye=0.0, ang=0.0)
        return A
    yl = top_y - (CH / 2 + 58) * ACE_SC
    if lt < 4.0:
        sq = 1 - 0.18 * math.exp(-(lt - 3.0) * 10) * math.cos((lt - 3.0) * 30)
        A.update(x=deck_pt[0], y=yl + (1 - sq) * 60, sy=sq, sx=2 - sq)
        A['eye'] = key(lt, [(3.0, 0.0), (3.15, 0.0), (3.25, 1.0), (3.4, 1.0), (3.45, 0.0), (3.55, 1.0)])
        A['pup'] = (key(lt, [(3, 0), (3.6, -0.8), (3.9, 0.8)]), key(lt, [(3, 0), (3.6, -0.6), (3.9, -0.5)]))
        A['smile'] = key(lt, [(3, 0.2), (3.9, 0.9)])
        A['brow'] = key(lt, [(3, 0), (3.6, 0.6), (3.9, -0.2)])
        wav = seg(lt, 3.6, 4.0)
        A['armR'] = (95 + 20 * math.sin(wav * math.pi), 10 - 120 * math.sin(wav * math.pi) + 20 * math.sin(lt * 30) * math.sin(wav * math.pi))
        A['armL'] = (-95, 20)
        A['legL'] = (-30, 125); A['legR'] = (30, 125)
        return A
    if lt < 4.22:
        # the shadow of the hand: look up, panic
        k = seg(lt, 4.0, 4.22)
        A.update(x=deck_pt[0] + 4 * math.sin(lt * 80) * k, y=yl + 18 * k, sy=1 - 0.15 * k, sx=1 + 0.1 * k,
                 eye=1.0 + 0.4 * k, pup=(-0.3, -1.0), brow=1.2, mopen=0.9, smile=-0.6,
                 armL=(-110, -150), armR=(110, -150), legL=(-45, 110), legR=(45, 110))
        return A
    def on_hand(lt_, legs=1.0):
        Ph = P if abs(lt_ - lt) < 1e-6 else s3_pose(lt_, solve=True)[0]
        ps, ha = palm(Ph, -1, along=42.0)
        if math.cos(ha) < 0: ha += math.pi
        ha = 0.35 * ((ha + math.pi) % (2 * math.pi) - math.pi)
        n = np.array([math.sin(ha), -math.cos(ha)])
        return ps + n * (14 * Ph['s'] + (CH / 2 + 4 + 54 * legs) * ACE_SC), ha
    if lt < S3_SLAM:
        # hop edge-on onto the back of the descending hand (too fast to see)
        k = seg(lt, 4.22, S3_SLAM)
        tgt, ha = on_hand(lt, legs=max(0.0, 1 - k * 3))
        p0 = np.array([deck_pt[0], yl])
        p = p0 + (tgt - p0) * ease_out(k)
        A.update(x=p[0], y=p[1], ang=ha * k, flip=math.pi / 2 * min(1, k * 2.5) - 0.03, limbs=max(0.0, 1 - k * 3), mopen=0.8)
        return A
    if lt < 4.95:
        # standing edge-on on the back of his hand: a sliver of card, hiding in plain sight
        tgt, ha = on_hand(lt, legs=0.0)
        A.update(x=tgt[0], y=tgt[1], ang=ha, flip=math.pi / 2 - 0.035, limbs=0.0)
        return A
    if lt < 5.25:
        # TING: flips face-on, waves hello
        k = seg(lt, 4.95, 5.07)
        tgt, ha = on_hand(lt, legs=smooth(k))
        wav = seg(lt, 5.0, 5.25)
        A.update(x=tgt[0], y=tgt[1], ang=ha * (1 - k), flip=(math.pi / 2 - 0.035) * (1 - back_out(k, 2.5)), limbs=smooth(k),
                 smile=1.0, mopen=0.45, eye=1.1, brow=-0.4, pup=(-0.7, -0.3),
                 armL=(-80, 60), armR=(100 + 15 * math.sin(lt * 34), -130 + 25 * math.sin(lt * 34) * wav),
                 legL=(-20, 125), legR=(25, 122), sy=1 + 0.12 * (1 - k) * math.sin(k * 9), sx=1 - 0.08 * (1 - k) * math.sin(k * 9))
        return A
    if lt < 5.8:
        # the fist closes on nothing -- it is already airborne, somersaulting to the bridge of his nose
        k = seg(lt, 5.25, 5.8)
        p0, _ = on_hand(5.25)
        br_ = head_point(P, (66, -96))
        p1 = br_ + np.array([0, -(CH / 2 + 20) * ACE_SC])
        p = p0 + (p1 - p0) * ease_io(k) + np.array([0, -120 * math.sin(k * math.pi)])
        A.update(x=p[0], y=p[1], ang=-2 * math.pi * ease_io(k), legL=(-40, 80 + 20 * k), legR=(40, 80 + 20 * k),
                 armL=(-120, -60), armR=(120, -60), smile=1.0, mopen=0.6, sy=1 + 0.15 * math.sin(k * math.pi))
        return A
    hb = head_point(P, (40, -150))   # forehead under hat band
    br = head_point(P, (66, -96))    # nose bridge
    tip = head_point(P, (122, -52))  # nose tip
    if lt < 6.4:
        k = ease_in(seg(lt, 5.8, 6.4), 2)
        d = tip - br
        ang = math.atan2(d[1], d[0])
        up = np.array([math.sin(ang), -math.cos(ang)])
        p = br + d * k + up * (CH / 2 + 8) * ACE_SC
        A.update(x=p[0], y=p[1], ang=ang, legL=(10, 85), legR=(50, 80), kneeL=-1, kneeR=-1,
                 armL=(-120, -80), armR=(120, -90), smile=1.0, mopen=0.8)
        return A
    k = seg(lt, 6.4, 7.1)
    d = tip - br
    ang = math.atan2(d[1], d[0])
    v = d / np.linalg.norm(d) * 1500
    p = tip + v * k * 0.7 + np.array([0, 900 * k * k]) + np.array([0, -(CH / 2) * ACE_SC])
    A.update(x=p[0], y=p[1], ang=ang + k * 9, legL=(-50, 110), legR=(50, 110), armL=(-130, -70), armR=(130, -70), smile=1.0, mopen=1.0)
    return A

@shot(16.0, 24.0)
def S3(t, lt):
    P, deck_pt, G = s3_solved(lt)
    A = s3_ace(lt, P, deck_pt)
    cards = resolve_contacts(P, s3_cards(P, lt, G))
    # the left hand joins the depth buffer whenever it is near the cards (switching only while it is clear of them)
    left_z = lt < 2.4 or 4.0 < lt < 5.6 or lt > 6.72
    Z = ZB.ZGroup('S3')
    Z.hand(P, 1)
    if left_z:
        Z.hand(P, -1, arm=True)
    for (ps, idx, al, lab) in cards:
        Z.pose(ps, idx=idx, alpha=al, label=lab, back_kind=0)
    # the Ace is drawn on top of everything: its 3D stand-in (card + legs) is lifted clear of the hand it stands on
    # and registered with the checker
    if A is not None and not (2.5 <= lt < 2.62):
        if 4.22 <= lt < 5.6:
            GL = ZB.hand_geom(P, -1)
            _, zh = ZB.hand_to_world(P, GL, np.array([[55.0, 0.0, 0.0]]))
            za = float(zh[0]) * (1 - seg(lt, 5.35, 5.6)) + 300.0 * seg(lt, 5.35, 5.6)
            if lt < S3_SLAM:
                # the hop: it whips round the front of the descending hand (it is drawn over it, so it is in front of it)
                import zcheck as ZC
                za = S3G.ace_clear_depth(A, [ZC.Body(P, -1, arm=True)], max(float(Q[:, 2].max()) + r for Q, r in S3G.hand_lines(P, -1)) + 4.0)
            import zcheck as ZC
            A['y'] -= S3G.ace_clear(A, [ZC.Body(P, -1, arm=False)], za)
        elif lt < 4.22:
            za = S3G.deck_centre(P, G)[1]
        else:
            za = 300.0
        Z.pose(S3G.ace_proxy(A, za), layer='ghost', label='ace')
    def draw(c, g):
        draw_conjurer(c, g, P, skip_hands=(-1, 1) if left_z else (1,), skip_arms=(-1,) if left_z else ())
    def draw_cards(c, g):
        Z.render(c, g)
        if A is not None and not (2.5 <= lt < 2.62):
            draw_ace(c, g, A)
        # slam smear + impact star
        if 4.24 <= lt < S3_SLAM + 0.02:
            pa = palm(s3_pose(4.24, solve=True)[0], -1, along=40)[0]; pb = palm(P, -1, along=40)[0]
            for o in (-60, -20, 20, 60):
                c.move_to(pa[0] + o, pa[1]); c.line_to(pb[0] + o, pb[1] - 40)
                c.set_line_width(10); c.set_source_rgba(*PAL['white'][:3], 0.35); c.stroke()
        if S3_SLAM <= lt < S3_SLAM + 0.3:
            kb = seg(lt, S3_SLAM, S3_SLAM + 0.3)
            star_path(g, deck_pt[0], deck_pt[1] - 110, 520 * ease_out(kb), 70 * (1 - kb), n=10, rot=kb); g.set_source_rgba(1.0, 0.9, 0.65, 0.9 * (1 - kb)); g.fill()
            star_path(c, deck_pt[0], deck_pt[1] - 110, 300 * ease_out(kb), 22 * (1 - kb), n=10, rot=-kb); c.set_source_rgba(*PAL['white'][:3], 0.7 * (1 - kb)); c.fill()
        # the ting
        if 4.95 <= lt < 5.3:
            kt = seg(lt, 4.95, 5.3)
            q = (A['x'], A['y'] - 40)
            star_path(g, q[0] + 70, q[1] - 70, 60 * (1 - kt) + 10, 8, rot=kt * 2); g.set_source_rgba(1, 1, 1, 1 - kt); g.fill()
            star_path(c, q[0] + 70, q[1] - 70, 30 * (1 - kt) + 6, 5, rot=kt * 2); c.set_source_rgba(*PAL['white'][:3], 1 - kt); c.fill()
    shake = None
    if S3_SLAM <= lt < S3_SLAM + 0.35:
        ks = 1 - seg(lt, S3_SLAM, S3_SLAM + 0.35)
        shake = (16 * ks * math.sin(lt * 91), 26 * ks * math.cos(lt * 73))
    # choreographed camera: creep in on the trick, snap close when the card comes alive, kick back for the slam,
    # ride the ting / leap to the nose, release for the launch, settle on his face
    cam = key(lt, [(0, (980, 560, 1.0)), (2.4, (1150, 560, 1.28), 'io'), (2.85, (1300, 560, 1.85), 'out'), (3.9, (1310, 575, 1.95), 'io'),
                   (4.22, (1150, 500, 1.28), 'out'), (4.8, (1170, 520, 1.35), 'io'), (5.12, (1050, 390, 1.55), 'out'),
                   (5.6, (980, 330, 1.45), 'io'), (6.3, (930, 410, 1.6), 'io'), (6.85, (990, 560, 1.05), 'out'), (8.0, (880, 440, 1.12), 'io')])
    return dict(bg=black(1000, 480, 1100, 0.8), draw=[draw, draw_cards], glow=0.8, look=dict(vign=0.45), shake=shake, cam=cam,
                zg=[Z])

for _t, _ty in ((16.3, 'pop'), (17.4, 'pop'), (16.75, 'card_flick'), (17.95, 'card_flick'), (18.5, 'pop'), (18.5, 'slide_up'), (19.0, 'tiptoe'),
                (19.25, 'sparkle'), (19.5, 'sparkle'), (21.8, 'slide_down'), (22.4, 'slide_up')):
    ev(_t, _ty)
# the slam gag
ev(20.05, 'slide_up', gain=0.6); ev(20.22, 'whoosh', dur=0.15, gain=0.9)
ev(16 + S3_SLAM, 'thwack', gain=1.0); ev(16 + S3_SLAM, 'thud', gain=1.0); ev(16 + S3_SLAM + 0.01, 'riffle', dur=0.3, gain=0.3)
ev(20.8, 'swish', gain=0.5)
ev(20.95, 'glint', gain=1.0); ev(20.97, 'sparkle', gain=0.8)
ev(21.05, 'pop', gain=0.7)
ev(21.25, 'zip', gain=0.8); ev(21.26, 'boing', gain=0.8)

# ------------------------------------------------------------------ running helpers
def conj_run(t, speed=1.6, stride=170, dir=1):
    ph = t * speed * 2 * math.pi
    s1, c1 = math.sin(ph), math.cos(ph)
    up = abs(c1)
    return dict(footL=(-stride * s1, -60 * max(0, c1)), footR=(stride * s1, -60 * max(0, -c1)),
                legbendL=0.5 * s1, legbendR=-0.5 * s1,
                hip=(0, -430 + 30 * up), lean=70, bend=-30,
                armL=(-140 + 160 * s1, 120 - 60 * s1), armR=(140 - 160 * s1, 120 + 60 * s1),
                elbL=-1.0, elbR=1.0, curlL=0.6, curlR=0.6,
                # knife hands, fingers together: the near hand shows its back, the far one its palm
                hsL=('flat', 'relax', 0.35), hsR=('flat', 'relax', 0.35), rollL=math.pi - 0.55, rollR=0.45, pitchL=0.0, pitchR=0.0,
                handL=0.25 * c1, handR=-0.25 * c1,
                hat_lag=(-60 - 10 * c1, 10 * s1), sleeve_lag=(-30, 0), beard_lag=(-25, 0),
                head=0.15 + 0.03 * s1, head_dy=6 * up)

def floor_y(z, horizon, f=900.0, cam_h=1.0):
    return horizon + cam_h * f / z

# =====================================================================================
# S4 24-28 : the Ace lands on nothing; a checkerboard world unrolls from under its feet
# =====================================================================================
S4_ACE = None
def s4_hands(P, lt):
    """the drop (splayed, fluttering), the landing (palms slap down for balance), the accusing point with two jabs
    and a fist on the hip, the clench -- then knife hands for the chase (from conj_run)."""
    fall1 = 2.0
    if lt < fall1:
        P['hsL'] = P['hsR'] = 'splay'
        P['ripL'] = P['ripR'] = 0.3; P['ripfL'] = 6.5; P['ripfR'] = 7.1
        turn(P, -1, (0.25, -0.3, 1.0)); turn(P, 1, (-0.25, -0.3, 1.0))
        P['hscale'] = 1.08
        return
    if lt >= 2.9:
        P['ripL'] = P['ripR'] = 0.0
        return
    P['hsL'] = hkey(lt, [(fall1, 'splay'), (2.08, 'flat', 'out'), (2.16, ('flat', 'relax', 0.5)), (2.3, 'fist', 'io'), (2.88, 'fist')])
    P['hsR'] = hkey(lt, [(fall1, 'splay'), (2.08, 'flat', 'out'), (2.2, ('flat', 'relax', 0.5)), (2.34, 'point', 'out'), (2.74, 'point'),
                         (2.86, 'fist', 'inn')])
    # landing: palms slap down to steady himself; fingers bounce in succession
    d = lt - fall1
    P['foL'] = np.array([0.6 * math.exp(-max(d - 0.03 * j, 0) * 9) * math.sin(max(d - 0.03 * j, 0) * 26) for j in range(4)])
    P['foR'] = np.array([0.6 * math.exp(-max(d - 0.03 * j, 0) * 9) * math.sin(max(d - 0.03 * j, 0) * 26) for j in (3, 2, 1, 0)])
    nL = nkey(lt, [(fall1, (0.0, 1.0, 0.3)), (2.16, (0.0, 1.0, 0.3)), (2.32, (0.5, 0.3, -0.8), 'io'), (2.9, (0.5, 0.3, -0.8))])
    turn(P, -1, nL)
    if lt < 2.24:
        turn(P, 1, (0.0, 1.0, 0.3))
    else:
        # the point: the index finger aimed straight at the Ace, palm down, a little of the back to us
        wr = local_to_screen(P, skeleton(P)[1] + np.array(P['armR'], float))
        ang = math.atan2(S4_ACE[1] - wr[1], S4_ACE[0] - wr[0])
        w_ = smooth(seg(lt, 2.24, 2.38)) * (1 - smooth(seg(lt, 2.74, 2.86)))
        P['handR'] = 0.0
        base = act.hand_angle(P, 1)
        P['handR'] = w_ * act._wrap(ang - base)
        turn(P, 1, nkey(lt, [(2.24, (0.0, 1.0, 0.3)), (2.38, (0.0, 0.85, -0.5)), (2.74, (0.0, 0.85, -0.5)), (2.86, (0.4, 0.4, -0.8))]))
    P['ripL'] = P['ripR'] = 0.0

@shot(24.0, 28.0)
def S4(t, lt):
    global S4_ACE
    HZ = 380.0
    land = 0.3
    R = key(lt, [(0, 0.0), (land, 0.0), (land + 0.05, 0.6, 'out'), (2.2, 60.0, 'inn')])
    cam = key(lt, [(0, (1120, 560, 2.8)), (land, (1120, 600, 2.8)), (0.6, (1110, 590, 2.5), 'out'), (2.3, (860, 580, 1.3), 'io'),
                   (2.9, (900, 575, 1.28), 'io'), (3.6, (1350, 565, 1.22), 'inn'), (4.0, (1800, 560, 1.15), 'lin')])
    # once the world has unrolled, the light comes up: the black stage dawns into the pale paper sky of the next shot
    dawn = smooth(seg(lt, 2.3, 3.5))
    skyc = tuple(PAL['ink'][j] * (1 - dawn) + PAL['paper'][j] * 0.95 * dawn for j in range(3))
    bg = bgs.checker_floor(t, horizon=HZ, f=900, sq=1.0, reveal=(0.3, 3.0, max(R, 0.001)), z_off=0.0, view=cam, sky=skyc)
    ace_feet = np.array([1120.0, floor_y(3.0, HZ)])
    S4_ACE = (ace_feet[0], ace_feet[1] - 70.0)
    A = apose(s=0.62)
    if lt < land:
        k = seg(lt, 0, land)
        A.update(x=ace_feet[0], y=lerp(330, ace_feet[1] - 112 * 0.62, ease_in(k, 2)), flip=k * 4, eye=0.2, armL=(-120, -60), armR=(120, -60))
    elif lt < 2.6:
        sq = 1 - 0.2 * math.exp(-(lt - land) * 9) * math.cos((lt - land) * 26)
        A.update(x=ace_feet[0], y=ace_feet[1] - 112 * 0.62 * sq, sy=sq, sx=2 - sq,
                 pup=(key(lt, [(land, 0), (0.8, -1), (1.3, 1), (1.8, -0.5), (2.0, 0), (2.1, 0)]), key(lt, [(0.5, 0.5), (1.6, 0.5), (2.0, -1.0)])),
                 eye=key(lt, [(land, 0.3), (0.7, 1.2)]), brow=key(lt, [(0.5, 0.3), (1.9, 0.3), (2.1, 1.0)]),
                 mopen=key(lt, [(0.5, 0.0), (0.9, 0.6), (1.6, 0.6), (1.9, 0), (2.1, 0.5)]), smile=key(lt, [(0, 0.2), (1.0, 0.9), (1.9, 0.9), (2.1, 0.0)]))
    else:
        k = seg(lt, 2.6, 3.4)
        A.update(x=ace_feet[0] + ease_in(k, 2) * 950, y=ace_feet[1] - 112 * 0.62, **{k_: v for k_, v in run_cycle(lt, 3.6).items() if k_ in ('legL', 'legR', 'armL', 'armR', 'ang')})
        A['brow'] = 0.9; A['mopen'] = 0.5; A['eye'] = 1.2
        if lt < 2.75: A['x'] = ace_feet[0] - 30 * math.sin(seg(lt, 2.6, 2.75) * math.pi)
    fall0, fall1 = 1.6, 2.0
    cs = 0.62
    cfeet = np.array([560.0, floor_y(1.6, HZ)])
    def cp(lt):
        # conjurer drops in from above at 1.6, lands 2.0
        if lt < fall0:
            P = None
        else:
            P = pose(x=cfeet[0], y=cfeet[1], s=cs)
            if lt < fall1:
                k = seg(lt, fall0, fall1)
                P.update(y=lerp(-200, cfeet[1], ease_in(k, 2)), armL=(-200, -380), armR=(220, -380), footL=(-60, 0), footR=(60, 0),
                         eye=1.0, lid=0.0, brow=0.8, mopen=0.6, hat_lag=(0, 120), sleeve_lag=(0, -60), squash=1.08)
            elif lt < 2.9:
                k = lt - fall1
                sq = 1 - 0.22 * math.exp(-k * 8) * math.cos(k * 22) - 0.07 * seg(lt, 2.7, 2.85) * (1 - seg(lt, 2.85, 2.9))
                jab = 26 * (math.exp(-((lt - 2.5) / 0.035) ** 2) + math.exp(-((lt - 2.63) / 0.035) ** 2))
                P.update(squash=sq, footL=(-130, 0), footR=(140, 0), legbendL=-0.3, legbendR=0.3,
                         armL=key(lt, [(fall1, (-250, 60)), (2.12, (-250, 60)), (2.32, (-125, 285), 'io'), (2.72, (-125, 285)), (2.88, (-170, 160), 'io')]),
                         armR=key(lt, [(fall1, (240, 40)), (2.2, (235, 50)), (2.36, (345, -115), 'back'), (2.72, (335, -105)), (2.88, (120, 110), 'io')]),
                         elbL=-1.0, elbR=1.0,
                         lid=key(lt, [(fall1, 0.0), (2.3, 0.0), (2.5, 0.55)]), brow=key(lt, [(fall1, 0.5), (2.2, 0.7), (2.4, -1.0)]),
                         smile=key(lt, [(fall1, 0.0), (2.4, -0.5)]), mopen=key(lt, [(fall1, 0.3), (2.2, 0.0), (2.36, 0.6, 'out'), (2.5, 0.2), (2.63, 0.5), (2.75, 0.25)]),
                         pup=(key(lt, [(fall1, 0.0), (2.18, 0.0), (2.26, 1.0)]), 0.2), hat_lag=(0, -30 * math.exp(-k * 5)),
                         head=key(lt, [(fall1, 0.0), (2.18, 0.0), (2.3, 0.14)]), lean=key(lt, [(fall1, 30), (2.36, 45), (2.72, 40), (2.88, -10, 'io')]))
                P['armR'] = (P['armR'][0] + jab, P['armR'][1] - 0.3 * jab)
            else:
                P.update(conj_run(lt - 2.9, 1.7))
                P['x'] = cfeet[0] + ease_in(seg(lt, 2.9, 4.0), 2) * 1500
                P['brow'] = -0.9; P['lid'] = 0.3; P['smile'] = -0.3; P['mopen'] = 0.3; P['pup'] = (1, 0)
            s4_hands(P, lt)
        return P
    P = cp(lt)
    if P is not None and lt > fall1 - 0.05:
        P = follow(cp, lt, hat=0.6)
    shake = None
    if fall1 <= lt < fall1 + 0.3:
        k = (lt - fall1) / 0.3
        shake = (0, 22 * (1 - k) * math.cos(k * 30))
    def draw(c, g):
        if lt >= land:
            shadow(c, A['x'], ace_feet[1] + 6, 55 * 0.62 / 0.62 * 0.9, 0.35 * smooth(seg(lt, land, land + 0.3)))
        if P is not None:
            shadow(c, P['x'], cfeet[1] + 4, 150 * cs, 0.35 * clamp((P['y'] - (cfeet[1] - 600)) / 600))
        if P is not None and P['y'] >= cfeet[1] - 1 and A['y'] < cfeet[1]:
            draw_ace(c, g, A); draw_conjurer(c, g, P)
        else:
            if P is not None: draw_conjurer(c, g, P)
            draw_ace(c, g, A)
    return dict(bg=bg, draw=[draw], glow=0.8, look=dict(vign=0.45), shake=shake, cam=cam)

ev(24.3, 'tick'); ev(24.35, 'glint'); ev(24.3, 'riffle', dur=1.7, gain=0.5)
ev(25.6, 'whoosh', dur=0.4); ev(26.0, 'thud'); ev(26.6, 'zip'); ev(26.9, 'swish')

# =====================================================================================
# S5 28-36 : side-scrolling chase through the op-art gallery; the world loops; trapdoor
# =====================================================================================
def corridor_bg(off):
    xx, yy = bgs.grid(2)
    ink, iv, red, ind = bgs.col('ink'), bgs.col('ivory'), bgs.col('star'), bgs.col('back')
    out = iv[None, None].expand(*xx.shape, 3).clone()
    # frieze: zigzags
    o1 = xx + off * 0.55
    zig = torch.abs(torch.frac(o1 / 110) - 0.5) * 2
    fr = (yy < 190).float()
    zz = (torch.frac(yy / 64 + zig * 0.9) < 0.5).float() * fr
    out = bgs.mix(out, ink[None, None].expand_as(out), zz)
    band = ((yy > 190) & (yy < 222)).float()
    out = bgs.mix(out, red[None, None].expand_as(out), band)
    # wall: op-art stripes whose duty breathes along x, with pointed-arch niches
    wall = ((yy >= 222) & (yy < 660)).float()
    o2 = xx + off * 0.55
    duty = 0.5 + 0.32 * torch.sin(o2 / 520)
    st = (torch.frac(o2 / 46) < duty).float()
    # arches
    ax = torch.frac(o2 / 760) * 760 - 380
    arch_h = 300 - (ax.abs() / 150) ** 2 * 120
    inarch = ((ax.abs() < 150) & (yy > 660 - arch_h - 40)).float()
    archband = ((ax.abs() < 172) & (yy > 660 - arch_h - 62) & (inarch < 0.5)).float()
    wallc = bgs.mix(iv[None, None].expand_as(out), ink[None, None].expand_as(out), st)
    chk_in = ((torch.floor(o2 / 30) + torch.floor(yy / 30)) % 2)
    niche = bgs.mix(ind[None, None].expand_as(out), iv[None, None].expand_as(out), chk_in * 0.85)
    wallc = bgs.mix(wallc, niche, inarch)
    wallc = bgs.mix(wallc, red[None, None].expand_as(out), archband)
    out = bgs.mix(out, wallc, wall)
    # floor: checker in perspective, scrolling 1:1
    HZ, f = 300.0, 900.0
    fl = (yy >= 660).float()
    z = f / (yy - HZ).clamp(min=1)
    xw = (xx - 960 + off) * z / f
    chk = (torch.floor(xw / 0.55) + torch.floor(z / 0.55)) % 2
    floorc = bgs.mix(iv[None, None].expand_as(out), ink[None, None].expand_as(out), chk)
    out = bgs.mix(out, floorc, fl)
    edge = ((yy >= 660) & (yy < 672)).float()
    out = bgs.mix(out, ink[None, None].expand_as(out), edge)
    return bgs.down(out, 2)

def s5_speed(lt):
    return key(lt, [(0, 900), (5.2, 900), (5.8, 0, 'out'), (8, 0)])

_S5_TS = np.linspace(0.0, 8.5, 8501)
_S5_CUM = np.concatenate([[0.0], np.cumsum((np.array([s5_speed(x) for x in _S5_TS[:-1]]) + np.array([s5_speed(x) for x in _S5_TS[1:]])) * 0.5 * np.diff(_S5_TS))])

def s5_off(lt):
    # integral of speed: one fine table, so the offset is smooth and exactly still once the world stops
    return float(np.interp(lt, _S5_TS, _S5_CUM)) if lt > 0 else 0.0

def S5_corridor_old(t, lt):
    off = s5_off(lt)
    bg = corridor_bg(off)
    FL = 960.0
    # --- the Ace
    A = apose(s=1.05)
    ax = key(lt, [(0, 1250), (2.0, 1350), (3.4, 1950, 'inn'), (3.41, -150), (4.6, 440, 'out'), (5.0, 480)])
    A.update(**{k_: v for k_, v in run_cycle(lt, 3.6).items() if k_ in ('legL', 'legR', 'armL', 'armR', 'ang')})
    A['x'] = ax; A['y'] = FL - 112 * 1.05 - abs(math.sin(lt * 3.6 * math.pi)) * 12
    A['smile'] = 0.9; A['pup'] = (1, 0)
    hops = [1.75, 2.35, 2.95]
    for hp in hops:
        if hp - 0.05 < lt < hp + 0.35:
            k = seg(lt, hp - 0.05, hp + 0.35)
            A['y'] -= 170 * math.sin(k * math.pi); A['legL'] = (-40, 90); A['legR'] = (40, 80); A['mopen'] = 0.6; A['brow'] = 1.0
    # after looping round it creeps up behind him, taps, waves, drops through a trapdoor tile
    trap_x = 680.0   # in the open bay between the two foreground pillars once the world stops
    if lt >= 5.0:
        A.update(legL=(-28, 125), legR=(28, 125), ang=0.0, x=key(lt, [(5.0, 480), (5.4, 560)]), pup=(1, 0))
        A['armR'] = key(lt, [(5.0, (95, 10)), (5.15, (150, -40)), (5.3, (110, 0)), (5.45, (150, -40)), (5.6, (95, 10))])
        if lt > 5.9:
            A['armL'] = (-95 - 30 * abs(math.sin(lt * 14)), -100); A['smile'] = 1.0; A['pup'] = (1, -0.2)
        if lt > 6.6:
            k = seg(lt, 6.6, 7.2)
            A['x'] = lerp(560, trap_x, k); A['y'] = FL - 112 * 1.05 - 200 * math.sin(min(k, 0.7) / 0.7 * math.pi * 0.5) * (1 if k < 0.6 else 0) + (ease_in(seg(k, 0.6, 1.0), 2) * 420)
            A['flip'] = k * 2 * math.pi
    # --- the conjurer
    def cp(lt):
        P = pose(x=500, y=FL, s=0.72, face=1)
        P.update(conj_run(lt, 1.7))
        P['x'] = key(lt, [(0, 450), (2.0, 520), (4.5, 760), (5.2, 900), (5.8, 1050, 'out')])
        P['brow'] = -0.9; P['lid'] = 0.25; P['smile'] = -0.2; P['mopen'] = 0.3; P['pup'] = (1, 0)
        # throwing cards (right arm whips) at 1.5, 2.1, 2.7
        throws = [1.45, 2.05, 2.65]
        for th in throws:
            if th - 0.15 < lt < th + 0.2:
                k = seg(lt, th - 0.15, th + 0.2)
                P['armR'] = key(k, [(0, (-60, -260)), (0.45, (-40, -300)), (0.7, (320, -120), 'out'), (1.0, (260, 40))])
                P['curlR'] = 0.15 if k > 0.6 else 0.5
        # skid + turn around
        if lt >= 5.2:
            k = seg(lt, 5.2, 5.8)
            P.update(footL=(-180, 0), footR=(150, 0), legbendL=-0.6, legbendR=0.4, lean=key(lt, [(5.2, 70), (5.8, -60, 'out'), (6.4, 0)]),
                     armL=(-280, -60), armR=(260, -100), hip=(0, -400))
            P['hat_lag'] = (key(lt, [(5.2, -60), (5.8, 90, 'out'), (6.4, 0)]), 0)
            if lt > 5.95:
                P['face'] = 1
                P['head'] = key(lt, [(5.95, 0.0), (6.1, -0.3, 'out'), (6.5, -0.2)])
                P['pup'] = (-1.0, 0.3); P['brow'] = key(lt, [(5.95, -0.5), (6.1, 1.0, 'back')]); P['lid'] = 0.0; P['mopen'] = 0.4
            if lt > 6.5:
                P['face'] = -1; P['pup'] = (1, 0.6); P['brow'] = -1.0; P['lid'] = 0.2; P['mopen'] = 0.5
            if lt > 7.1:
                # dive after it
                k = seg(lt, 7.1, 7.9)
                P['x'] = lerp(1050, trap_x + 40, ease_io(k)); P['y'] = FL - 300 * math.sin(k * math.pi * 0.6) + ease_in(seg(k, 0.6, 1.0), 2) * 900
                P['rot'] = -k * 1.8 * (-1); P['armL'] = (-60, -420); P['armR'] = (60, -420); P['face'] = -1
                P['footL'] = (-40, 0); P['footR'] = (40, 0)

        return P
    P = follow(cp, lt, hat=0.6)
    throws = [1.45, 2.05, 2.65]
    # flying thrown cards
    flying = []
    for i, th in enumerate(throws):
        if lt > th:
            k = seg(lt, th, th + 0.35)
            x0, y0 = P['x'] + 200, FL - 520
            tx = 1250 + 220 * i - (off - s5_off(th + 0.35)) * (1 if lt > th + 0.35 else 0)
            ty = FL - 20 - i * 40
            x = lerp(x0, tx + (off - s5_off(th + 0.35)) * 0, k) if k < 1 else tx
            y = lerp(y0, ty, k) - 80 * math.sin(k * math.pi)
            flying.append((x, y, (k * 6 * math.pi if k < 1 else 0.6), i))
    # trapdoor: a floor tile flipping open like a card
    trap_open = key(lt, [(6.7, 0.0), (6.85, 1.0, 'back'), (7.9, 1.0), (8.0, 0.0)])
    def draw(c, g):
        if trap_open > 0:
            w = 200
            c.save(); c.translate(trap_x, FL + 30); c.scale(1, 0.32)
            c.rectangle(-w / 2, -60 * trap_open, w, 120 * trap_open); c.set_source_rgba(0, 0, 0, 1); c.fill()
            c.restore()
            draw_card(c, trap_x - 100 - 30 * trap_open, FL + 30 - 80 * trap_open, -1.2 * trap_open, 1.1, flip=math.pi * 0.6 * trap_open + math.pi, idx=2)
        if A['y'] < FL:
            shadow(c, A['x'], FL + 4, 60, 0.4)
        if P['y'] <= FL + 1 and P['rot'] == 0:
            shadow(c, P['x'], FL + 4, 130, 0.4)
        for (x, y, fl, i) in flying:
            draw_card(c, x, y, ang=0.6 if fl == 0.6 else fl * 0.3, scale=0.55, flip=fl, idx=10 + i)
        if lt > 6.95 and A['y'] > FL - 30:
            c.save(); c.rectangle(0, 0, W, FL + 10); c.clip(); draw_ace(c, g, A); c.restore()
        else:
            draw_ace(c, g, A)
        if lt > 7.5 and P['y'] > FL - 60:
            c.save(); c.rectangle(0, 0, W, FL + 20); c.clip(); draw_conjurer(c, g, P); c.restore()
        else:
            draw_conjurer(c, g, P)
        # foreground striped pillars rushing past
        for k in range(-1, 4):
            px = (k * 1100 - off * 1.7 + 4285.5) % (1100 * 4) - 300
            c.rectangle(px, 0, 110, H); c.set_source_rgba(*PAL['ink']); c.fill()
            for j in range(0, 30):
                if j % 2 == 0:
                    c.rectangle(px, j * 42, 110, 42); c.set_source_rgba(*PAL['star']); c.fill()
            c.rectangle(px + 12, 0, 10, H); c.set_source_rgba(*PAL['gold']); c.fill()
    return dict(bg=bg, draw=[draw], glow=0.7, look=dict(vign=0.35))

# (old corridor chase events retired: S5 is now shot_stairs.py)

# =====================================================================================
# S6 36-42 : falling down the infinite tunnel of the card-back's concentric squares
# =====================================================================================
def s6_hands(P, lt):
    """tumbling: splayed fluttering fingers. Two snatches that close on air, the catch (fist round the Ace), the gloat with a
    wagging finger, the Ace kicking free, then blind groping under the hat and a fright of spread fingers."""
    keysR = [(0.0, 'splay')]
    for gb in (0.8, 1.55):
        keysR += [(gb - 0.3, 'splay'), (gb - 0.05, 'claw', 'out'), (gb + 0.05, 'fist', 'inn'), (gb + 0.18, 'fist'), (gb + 0.32, ('splay', 'open', 0.5), 'out')]
    keysR += [(1.72, 'splay'), (1.86, 'splay'), (1.92, 'grip', 'inn'), (3.15, 'grip'), (3.22, 'splay', 'out'), (3.36, 'claw', 'io'), (3.5, 'claw'),
              (4.1, 'open', 'io'), (4.7, 'claw', 'io'), (5.3, 'open', 'io'), (5.62, 'splay', 'out')]
    P['hsR'] = hkey(lt, keysR)
    P['hsL'] = hkey(lt, [(0.0, 'splay'), (1.9, 'splay'), (2.12, 'relax', 'io'), (2.35, 'fist', 'out'), (3.05, 'fist'), (3.22, 'splay', 'out'),
                         (3.36, 'claw', 'io'), (3.5, 'claw'), (4.4, 'open', 'io'), (5.0, 'claw', 'io'), (5.4, 'open', 'io'), (5.62, 'splay', 'out')])
    fl = 1.0 - seg(lt, 1.85, 1.95) * (1 - seg(lt, 3.15, 3.3))
    grope = seg(lt, 3.5, 3.7) * (1 - seg(lt, 5.4, 5.6))
    P['ripR'] = 0.28 * fl * (1 - grope) + 0.25 * grope + 0.09 * (1 - fl)
    P['ripL'] = 0.3 * fl * (1 - grope) + 0.25 * grope
    P['ripfR'] = 10.0 if 1.9 < lt < 3.15 else (2.6 if grope > 0.5 else 6.2)
    P['ripfL'] = 2.3 if grope > 0.5 else 6.8
    if lt > 5.6:
        P['ripL'] = P['ripR'] = 0.2; P['ripfL'] = P['ripfR'] = 11.0
    # palms: the tumble turns them about; the fist shows its fingers wrapped round the card; the wag shows the Ace a palm
    w = lt * 3.1
    P['foR'] = succession(lt, 1.9, 0.07, 0.9, order=(3, 2, 1, 0)) + succession(lt, 3.15, 0.08, -0.9)
    for gb in (0.8, 1.55):
        P['foR'] = P['foR'] + succession(lt, gb + 0.18, 0.1, -0.8)
    turn(P, 1, nkey(lt, [(0.0, (-0.3 + 0.4 * math.sin(w), -0.2, 0.9)), (1.86, (-0.3 + 0.4 * math.sin(w), -0.2, 0.9)), (1.95, (-0.25, -0.1, 1.0), 'out'),
                         (3.15, (-0.25, -0.1, 1.0)), (3.3, (0.0, -0.5, 0.85)), (3.5, (0.4, 0.0, 0.9)), (6.0, (0.4, 0.0, 0.9))]))
    turn(P, -1, nkey(lt, [(0.0, (0.3 + 0.4 * math.sin(w + 1), -0.2, 0.9)), (2.1, (0.3, -0.2, 0.9)), (2.35, (0.75, 0.0, 0.65), 'io'),
                          (3.05, (0.75, 0.0, 0.65)), (3.3, (0.0, -0.5, 0.85)), (3.5, (-0.4, 0.0, 0.9)), (6.0, (-0.4, 0.0, 0.9))]))
    if 2.2 < lt < 3.15:
        # triumph: the other fist planted on his hip, elbow out
        turn(P, -1, (0.5, 0.3, -0.8))
        P['orderL'] = 0
    P['hscale'] = 1.08

@shot(36.0, 42.0)
def S6(t, lt):
    zoom = lt * 2.4 + 0.6 * math.sin(lt * 1.3)
    twist = 0.18 * math.sin(lt * 0.9) + lt * 0.04
    cx = 960 + 60 * math.sin(lt * 0.7); cy = 540 + 40 * math.cos(lt * 0.9)
    bg = bgs.square_tunnel(t, zoom=zoom, twist=twist, cx=cx, cy=cy, bands=6.0, aspect=1.25)
    def cpose(lt):
        P = pose(x=0, y=0, s=0.58)
        spin = key(lt, [(0, 0.0), (1.9, 1.9 * 1.6, 'lin'), (2.2, 2 * math.pi, 'out'), (3.4, 2 * math.pi), (5.8, 2 * math.pi + 3.5, 'inn'), (6, 2 * math.pi + 4.0, 'lin')])
        P['rot'] = spin + 0.15 * math.sin(lt * 2.5)
        cx_ = key(lt, [(0, 820), (1.9, 760), (2.3, 820, 'io'), (3.4, 860), (4.0, 760, 'io'), (6, 700)]) + 50 * math.sin(lt * 1.3)
        cy_ = key(lt, [(0, 560), (2.3, 600), (3.4, 600), (6, 560)]) + 40 * math.sin(lt * 2.0)
        r = P['rot']
        off = np.array([560 * P['s'] * math.sin(r), -560 * P['s'] * math.cos(r)])
        P['x'] = cx_ - off[0]; P['y'] = cy_ - off[1]
        P.update(armL=(-260 + 60 * math.sin(lt * 7), -300 + 60 * math.cos(lt * 6)), armR=(260 + 50 * math.sin(lt * 8), -260 + 50 * math.cos(lt * 7)),
                 footL=(-160 + 40 * math.sin(lt * 6), -40), footR=(150 + 40 * math.cos(lt * 5), -10), legbendL=0.5 * math.sin(lt * 5), legbendR=-0.5,
                 lid=0.0, brow=0.9, eye=1.2, mopen=0.6 + 0.2 * math.sin(lt * 5), smile=-0.2)
        if lt < 1.9:
            for gb in (0.8, 1.55):
                if gb - 0.3 < lt < gb + 0.35:
                    k = seg(lt, gb - 0.3, gb + 0.35)
                    P['armR'] = (330 * math.cos(-0.6 + k), -330 + 200 * k); P['curlR'] = 0.1 if k < 0.6 else 0.9; P['brow'] = -0.8; P['mopen'] = 0.2
        elif lt < 3.4:
            # GOT IT. gloating, holding the Ace up by his face
            P.update(armR=(230, -150), curlR=0.85, handR=-0.6, smile=1.0, mopen=key(lt, [(2.2, 0.0), (2.5, 0.7), (3.0, 0.7), (3.2, 0.2)]), brow=0.6, lid=0.45,
                     pup=(1, -0.3), armL=key(lt, [(1.9, (-200, 60)), (2.15, (-200, 60)), (2.35, (-125, 285), 'back'), (3.05, (-125, 285)), (3.3, (60, -200), 'io')]),
                     elbL=-1.0, footL=(-80, 0), footR=(90, 0), legbendL=0, legbendR=0)
        else:
            P['hat_down'] = ease_out(seg(lt, 3.45, 3.65), 2) * (1 - seg(lt, 5.4, 5.7))
            P['armL'] = (-120 + 140 * math.sin(lt * 9), -300 + 80 * math.cos(lt * 8)); P['armR'] = (160 + 140 * math.sin(lt * 9 + 1), -320 + 80 * math.cos(lt * 7))
            P['curlL'] = 0.5; P['curlR'] = 0.5
            P['mopen'] = 0.7 + 0.2 * math.sin(lt * 11)
            if lt > 5.6:
                P['brow'] = 1.0; P['mopen'] = 0.9; P['pup'] = (0, 1)
        P['hat_lag'] = (60 * math.sin(lt * 3), 80); P['sleeve_lag'] = (30 * math.sin(lt * 4), -40); P['beard_lag'] = (30 * math.sin(lt * 4), -30)
        s6_hands(P, lt)
        return P
    P = follow(cpose, lt, hat=0.4, sleeve=0.6)
    # --- the Ace
    A = apose(s=0.85)
    ax = 1150 + 180 * math.sin(lt * 2.2); ay = 430 + 90 * math.sin(lt * 4.4)
    A.update(x=ax, y=ay, ang=0.5 * math.sin(lt * 2.2 + 1.2), flip=0.6 * math.sin(lt * 3.1), armL=(-130, -50 + 30 * math.sin(lt * 9)),
             armR=(130, -50 + 30 * math.cos(lt * 9)), legL=(-50, 120), legR=(50, 115), smile=1.0, mopen=0.4 + 0.3 * math.sin(lt * 6), pup=(-0.6, 0.5))
    if lt < 1.9:
        for gb in (0.8, 1.55):
            if gb - 0.3 < lt < gb + 0.35:
                k = seg(lt, gb - 0.3, gb + 0.35)
                A['x'] += 140 * math.sin(k * math.pi); A['y'] -= 70 * math.sin(k * math.pi)
        # get pulled in for the catch
        k = seg(lt, 1.7, 1.9)
        hp, _ = palm(P, 1, along=70)
        A['x'] = lerp(A['x'], hp[0], ease_in(k, 2)); A['y'] = lerp(A['y'], hp[1] - 30, ease_in(k, 2))
    elif lt < 3.45:
        hp, ha = palm(P, 1, along=66)
        A.update(x=hp[0], y=hp[1] - 40, ang=ha + math.pi / 2 - 0.2, sx=0.82, sy=1.0, flip=0.0, smile=-0.3, mopen=0.0, brow=-1.0, pup=(-1, 0),
                 armL=(-120, 40 + 30 * math.sin(lt * 25)), armR=(120, 40 + 30 * math.sin(lt * 25 + 1)), legL=(-40, 120 + 15 * math.sin(lt * 30)), legR=(40, 120 + 15 * math.cos(lt * 30)))
        if lt > 3.15:
            # wriggles free, kicks off his thumb, grabs his hat brim
            k = seg(lt, 3.15, 3.45)
            band = head_point(P, (10, -170))
            A['x'] = lerp(hp[0], band[0], ease_out(k)); A['y'] = lerp(hp[1] - 40, band[1] - 60, ease_out(k)) - 120 * math.sin(k * math.pi)
            A['brow'] = -0.6; A['smile'] = 1.0; A['armR'] = (120, 120); A['armL'] = (-120, 120)
    else:
        band = head_point(P, (10, -100))
        k = seg(lt, 3.45, 4.3)
        tgt = np.array([1250 + 120 * math.sin(lt * 1.5), 380 + 60 * math.sin(lt * 3)])
        A['x'] = lerp(band[0], tgt[0], ease_io(k)); A['y'] = lerp(band[1] - 80, tgt[1], ease_io(k)) - 100 * math.sin(k * math.pi)
        A['ang'] = 0.3 * math.sin(lt * 2); A['smile'] = 1.0; A['pup'] = (-1, 0.3)
        if lt > 4.3:
            A['armR'] = (110 + 25 * math.sin(lt * 18), -110); A['mopen'] = 0.6 if (lt % 0.6) < 0.3 else 0.1
    # cards streaming up the tunnel at us
    stream = []
    for i in range(44):
        rr = np.random.default_rng(600 + i)
        T_ = rr.uniform(1.3, 2.3); ph = rr.uniform(0, T_)
        u = ((lt + ph) / T_) % 1.0
        z = 14.0 * (1 - u) + 0.28
        a0 = rr.uniform(0, 2 * math.pi) + twist; rad = rr.uniform(0.6, 1.05)
        X, Y = math.cos(a0) * rad * 1.25, math.sin(a0) * rad
        sx_, sy_ = cx + X * 760 / z, cy + Y * 760 / z
        sc_ = 2.1 / z
        if sc_ < 0.05 or not (-400 < sx_ < 2320 and -400 < sy_ < 1480):
            continue
        al = min(1.0, u * 6)
        stream.append((z, sx_, sy_, rr.uniform(-3, 3) + lt * rr.uniform(-4, 4), sc_, rr.uniform(0, 6) + lt * rr.uniform(-6, 6), i, al))
    stream.sort(key=lambda q: -q[0])
    def draw_stream(c, g, near):
        for (z, x_, y_, a_, sc_, fl_, i, al) in stream:
            if (z < 1.7) != near: continue
            draw_card(c, x_, y_, a_, sc_, fl_, idx=i, alpha=al)
    def draw(c, g):
        draw_stream(c, g, False)
        draw_conjurer(c, g, P)
        draw_ace(c, g, A)
        draw_stream(c, g, True)
        if 1.88 <= lt < 3.2:
            # the fingers (and thumb) wrapped over the captive card
            draw_hand_subset(c, g, P, 1, dict(fingers={0, 1, 2, 3, 4}, kmin=1, rings=True))
    return dict(bg=bg, draw=[draw], glow=0.7, look=dict(vign=0.5))

ev(36.0, 'whoosh', dur=2.0, gain=0.6); ev(38.0, 'whoosh', dur=2.0, gain=0.5); ev(40.0, 'whoosh', dur=2.0, gain=0.5)
for _gb in (36.8, 37.55):
    ev(_gb, 'swish'); ev(_gb + 0.1, 'zip', gain=0.6)
ev(37.9, 'clap', gain=0.6); ev(38.1, 'sparkle', gain=0.5); ev(39.2, 'pop', gain=0.6); ev(39.5, 'thud', gain=0.35, pitch=7); ev(39.55, 'boing', gain=0.6)
for _k in range(6):
    ev(39.8 + _k * 0.27, 'swish', gain=0.4, pan=0.5 * math.sin(_k * 2))

# =====================================================================================
# S7 42-48 : the endless staircase. they climb and climb and never get anywhere.
# =====================================================================================
import penrose
PEN_K = 140.0
PEN_ISO = penrose.Iso(960 - 2.6 * PEN_K, 95, PEN_K)

def s7_bg(t, lt):
    return bgs.square_tunnel(t, zoom=-lt * 0.6, twist=0.0, bands=4.0, aspect=1.7, c1=hexc('e7dfcc'), c2=hexc('d9cfb8'), c3=hexc('d9cfb8'))

def walk_face(u, du=0.5, thin=0.5):
    """facing on the Penrose walk with the corner turn spread over a few frames: the figure narrows as it spins
    and opens out the other way, instead of mirroring in a single frame."""
    _, sd, _ = penrose.walk(u)
    uc_ = round(u)
    s0 = penrose.walk(uc_ - 1e-3)[1]; s1 = penrose.walk(uc_ + 1e-3)[1]
    if s0 == s1 or abs(u - uc_) >= du:
        return float(sd)
    w = smooth((u - uc_ + du) / (2 * du))
    f = s0 * (1 - w) + s1 * w
    return math.copysign(max(thin, abs(f)), f if abs(f) > 1e-6 else s1)

S7_LAND = 0.6
def s7_cprog(lt_):
    # walk progress (s): parked through the fall, a C1 ramp out of the landing squash, then a barely-faster stretch
    # that catches up with the old schedule by 2.5 s so the stop at the edge stays put
    if lt_ < S7_LAND: return 0.0
    if lt_ < S7_LAND + 0.3: return (lt_ - S7_LAND) ** 2 / 0.6
    return lt_ - S7_LAND - 0.15 + 0.15 * smooth(seg(lt_, S7_LAND + 0.3, 2.5))

def s7_flail(lt):
    k = seg(lt, 0.2, S7_LAND)
    reach = smooth(seg(lt, 0.46, S7_LAND))   # the last frames: legs straighten and feet reach for the tread
    fL = np.array([-120 + 35 * math.sin(lt * 29), -70 - 40 * max(0, math.sin(lt * 29))])
    fR = np.array([130, -40 - 40 * max(0, math.cos(lt * 29))])
    return dict(armL=(-340 + 40 * math.sin(lt * 31), -330), armR=(400, -120 + 90 * math.sin(lt * 27)),
                footL=tuple(fL * (1 - reach) + np.array([-110.0, 0.0]) * reach), footR=tuple(fR * (1 - reach) + np.array([120.0, 0.0]) * reach),
                smile=-0.6, mopen=0.9, brow=1.0, lid=0.0, eye=1.3, pup=(0, 1.0), hat_lag=(0, 100 + 80 * k))

@shot(42.0, 48.0)
def S7(t, lt):
    bg = s7_bg(t, lt)
    iso = PEN_ISO
    SPD = 6.6
    # --- Ace
    ua = 3.0 + SPD * max(0, lt - 0.35) if lt < 4.2 else 3.0 + SPD * (4.2 - 0.35)
    ua_stop = ua
    posA, sdA, keyA = penrose.walk(ua)
    Ascr = np.array(iso.p(*posA))
    A = apose(s=0.55, smile=1.0, pup=(sdA * 1.0, 0))
    hA = (CH / 2 + 62) * 0.55
    if lt < 0.35:
        k = seg(lt, 0, 0.35)
        A.update(x=Ascr[0], y=Ascr[1] - hA - (1 - ease_in(k, 2)) * 700, flip=k * 3, legL=(-40, 110), legR=(40, 110), armL=(-120, -60), armR=(120, -60))
    elif lt < 4.2:
        A.update(x=Ascr[0], y=Ascr[1] - hA, **{k_: v for k_, v in run_cycle(lt, 4.4, dir=sdA).items() if k_ in ('legL', 'legR', 'armL', 'armR', 'ang')})
        A['y'] -= abs(math.sin(lt * 4.4 * math.pi)) * 8
    else:
        A.update(x=Ascr[0], y=Ascr[1] - hA, pup=(-1, 0))
        # waves + raspberry across the courtyard
        A['armR'] = (110 + 20 * math.sin(lt * 18), -110); A['mopen'] = 0.7 if 4.5 < lt < 5.2 else 0.0
        A['brow'] = -0.4
        if lt > 5.55:
            # peeks over the edge into the void, then hops in
            k = seg(lt, 5.75, 6.0)
            A['pup'] = (-0.6, 1.0); A['ang'] = -0.3 * seg(lt, 5.55, 5.7)
            A['y'] += 600 * ease_in(k, 2); A['x'] -= 120 * k
    # --- Conjurer
    uc = -3.0 + SPD * s7_cprog(lt) if lt < 4.0 else -3.0 + SPD * (4.0 - 0.6)
    posC, sdC, keyC = penrose.walk(uc)
    Cscr = np.array(iso.p(*posC))
    P = pose(x=Cscr[0], y=Cscr[1], s=0.24, face=sdC)
    if lt < S7_LAND:
        P.update(s7_flail(lt))
        P['y'] = Cscr[1] - (1 - ease_in(seg(lt, 0.2, S7_LAND), 2)) * 900
    elif lt < 4.0:
        run = dict(P)
        run.update(conj_run(lt, 2.2, stride=140)); run['face'] = walk_face(uc)
        run['brow'] = -0.9; run['lid'] = 0.25; run['mopen'] = 0.3; run['pup'] = (1, 0)
        if lt > 2.8:
            run['brow'] = 0.4; run['lid'] = 0.0; run['mopen'] = 0.6
        if lt < S7_LAND + 0.34:
            # contact -> squash (knees buckle, arms keep falling, hat crushes down, eyes squeeze) -> rebound -> push off
            q = seg(lt, S7_LAND, S7_LAND + 0.34)
            fl = s7_flail(S7_LAND)
            land = dict(P)
            ka = ease_out(seg(lt, S7_LAND, S7_LAND + 0.1), 2)
            land.update(fl)
            land.update(footL=(-135, 0), footR=(145, 0), legbendL=-0.6, legbendR=0.6, lean=15, bend=0,
                        armL=tuple(np.array(fl['armL'], float) * (1 - ka) + np.array([-330.0, 70.0]) * ka),
                        armR=tuple(np.array(fl['armR'], float) * (1 - ka) + np.array([340.0, 90.0]) * ka),
                        elbL=-1.0, elbR=1.0, hsL='splay', hsR='splay',
                        head_dy=22 * math.sin(min(1.0, q * 2.2) * math.pi), head=0.1,
                        smile=-0.5, mopen=0.55, brow=-0.4, lid=0.6 * math.sin(min(1.0, q * 1.8) * math.pi), eye=1.0, pup=(0, 0.5),
                        hat_lag=key(q, [(0, (0.0, 180.0)), (0.2, (25.0, 210.0), 'out'), (0.5, (-30.0, -60.0), 'io'), (1.0, run['hat_lag'], 'io')]),
                        hat_down=0.32 * math.sin(min(1.0, q * 2.0) * math.pi) * (1 - q))
            w = smooth(seg(lt, S7_LAND + 0.12, S7_LAND + 0.34))
            P = pose_mix(land, run, w)
            P['squash'] = key(q, [(0, 1.0), (0.12, 0.76, 'out'), (0.4, 0.93, 'io'), (0.62, 1.05, 'io'), (1.0, 1.0, 'io')])
        else:
            P = run
    else:
        # stops, pants, notices the Ace across the gap, gets an idea, leaps, plummets
        P.update(footL=(-90, 0), footR=(100, 0), armL=(-200, 120), armR=(200, 120), lean=50 + 10 * math.sin(lt * 14), squash=1 - 0.03 * math.sin(lt * 14),
                 mopen=0.5 + 0.2 * math.sin(lt * 14), lid=0.4, brow=0.3, pup=(1, 0))
        if lt > 4.5:
            P.update(brow=key(lt, [(4.5, -0.9), (4.9, 0.9, 'back')]), smile=key(lt, [(4.6, -0.2), (4.9, 0.9)]), mopen=0.0, lid=0.5, lean=0)
            P['armR'] = (60, -240)
        if lt > 4.86:
            # anticipation: he sinks and swings both arms down and back before the spring
            ka = smooth(seg(lt, 4.86, 5.0))
            P['squash'] = 1 - 0.14 * ka
            P['armL'] = tuple(np.array(P['armL'], float) * (1 - ka) + np.array([-240.0, 150.0]) * ka)
            P['armR'] = tuple(np.array(P['armR'], float) * (1 - ka) + np.array([230.0, 170.0]) * ka)
            P['legbendL'] = -0.45 * ka; P['legbendR'] = 0.45 * ka; P['lean'] = P['lean'] + 35 * ka
            P_pre = dict(P)
        if lt > 5.0:
            k = seg(lt, 5.0, 5.45)
            tgt = np.array([718.0, 461.0])   # mid-air over the courtyard, inside the push-in framing
            P['x'] = lerp(Cscr[0], tgt[0], ease_out(k)); P['y'] = lerp(Cscr[1], tgt[1], ease_out(k)) - 230 * math.sin(k * math.pi)
            P.update(armL=(-200, -260), armR=(220, -260), footL=(-140, -40), footR=(150, -20), smile=1.0, lid=0.2, brow=0.6, lean=80,
                     legbendL=0.0, legbendR=0.0, squash=1.0)
            if lt < 5.1:
                wl = smooth(seg(lt, 5.0, 5.1))
                P = pose_mix(P_pre, P, wl)
                P['squash'] = 0.86 + 0.14 * wl + 0.1 * math.sin(wl * math.pi)
            if lt > 5.45:
                k2 = seg(lt, 5.45, 5.75)
                # the long beat of realisation, then gravity
                P.update(smile=-0.3, mopen=0.2, brow=1.0, lid=0.0, eye=1.3, pup=(0.0, 1.0), lean=0)
                P['y'] = tgt[1] + 6 * math.sin(lt * 40) * (1 - seg(lt, 5.5, 5.62)) + ease_in(seg(lt, 5.62, 6.0), 2.4) * 1400
                P['x'] = tgt[0]
                P['hat_lag'] = (0, -40 * seg(lt, 5.62, 6.0)); P['armL'] = (-120, -420); P['armR'] = (120, -420)
    # depth keys: the jumper in the courtyard sits behind the near flights
    if lt > 5.0:
        keyC = 9.0 + 2.0
    def sprite_c(c):
        draw_conjurer(c, None, P)
    def sprite_a(c):
        draw_ace(c, None, A)
    def draw(c, g):
        if lt < 0.75:
            # air streaks hanging in world space above the landing: the falling camera scrolls them up past the conjurer
            fa = 1 - seg(lt, 0.55, 0.75)
            rs = np.random.RandomState(77)
            c.save(); c.set_line_cap(cairo.LINE_CAP_ROUND)
            for i_ in range(26):
                sx = Cscr[0] + rs.uniform(-430, 430); sy = Cscr[1] - rs.uniform(150, 1500); L_ = rs.uniform(260, 520)
                if abs(sx - Cscr[0]) < 70: sx += 140 * np.sign(sx - Cscr[0] + 1e-3)
                grd = cairo.LinearGradient(sx, sy, sx, sy + L_)
                ink = PAL['ink']
                grd.add_color_stop_rgba(0, ink[0], ink[1], ink[2], 0); grd.add_color_stop_rgba(0.5, ink[0], ink[1], ink[2], 0.5 * fa)
                grd.add_color_stop_rgba(1, ink[0], ink[1], ink[2], 0)
                c.set_source(grd); c.set_line_width(rs.uniform(2.0, 4.5)); c.move_to(sx, sy); c.line_to(sx, sy + L_); c.stroke()
            c.restore()
        penrose.draw_stairs(c, iso, depth_cut=[(keyC, sprite_c), (keyA if not (lt > 5.75) else 10.0, sprite_a)])
    stop_c = np.array(iso.p(*penrose.walk(-3.0 + SPD * (4.0 - 0.6))[0]))
    focus = (stop_c + np.array(iso.p(*penrose.walk(3.0 + SPD * (4.2 - 0.35))[0]))) / 2
    cam = key(lt, [(0, (960, 540, 1.0)), (4.0, (960, 540, 1.0)), (4.6, (focus[0], focus[1] - 200, 1.35), 'io'), (5.3, (focus[0] - 60, focus[1] - 160, 1.35)),
                   (5.9, (focus[0] - 60, focus[1] + 40, 1.3), 'io')])
    # open close on the climb (the stairs look ordinary), then pull out to reveal the climb is a closed loop
    fz = seg(lt, 2.2, 3.4)
    if fz < 1:
        uf = -3.0 + SPD * s7_cprog(lt)   # C1: the camera eases into the walk with him
        # box-filter the stepped walk so the follow-cam glides instead of jolting at each stair (and rounds the corners)
        fp = np.mean([np.array(iso.p(*penrose.walk(uf + o_)[0])) for o_ in np.linspace(-0.9, 0.9, 19)], axis=0)
        fc = (fp[0], fp[1] - 95, 2.35)
        if lt < 0.8:
            # ride the drop: the camera falls with the conjurer (stairs rush up into frame), stops hard on the landing, settles
            kd = seg(lt, 0.2, 0.6)
            oy = -(900 * (1 - ease_in(kd, 2)) + 60) if lt < 0.6 else -60 * (1 - ease_out(seg(lt, 0.6, 0.8), 2))
            fc = (fc[0], fc[1] + oy, fc[2])
        e = ease_io(fz)
        cam = tuple(a + (b - a) * e for a, b in zip(fc, cam))
    shake = None
    if 0.6 <= lt < 0.9:
        k = (lt - 0.6) / 0.3; shake = (6 * (1 - k) * math.sin(k * 41), 18 * (1 - k) * math.cos(k * 31))
    return dict(bg=bg, draw=[draw], glow=0.6, look=dict(vign=0.5), cam=cam, shake=shake)

for _k in range(26):
    ev(42.6 + _k * 0.1136 * 2, 'tiptoe', gain=0.5, pan=math.sin(_k * 0.7) * 0.5)
for _k in range(15):
    ev(42.6 + _k * 0.227, 'stomp', gain=0.4, pan=math.sin(_k * 0.7 + 2) * 0.5)
ev(42.35, 'tick'); ev(42.6, 'thud', gain=0.75); ev(42.17, 'slide_down', dur=0.45, gain=0.55); ev(42.5, 'whoosh', dur=0.25, gain=0.45)
ev(46.5, 'boing', gain=0.5); ev(46.9, 'sparkle', gain=0.4); ev(47.0, 'whoosh', dur=0.5, gain=0.6); ev(47.62, 'slide_down', dur=0.4); ev(47.75, 'pop', gain=0.4)

# =====================================================================================
# S8 48-52 : falling onto the great checkerboard. SPLAT. the Ace floats down onto his nose. CLAP.
# =====================================================================================
LIE = dict(x=1500, y=600, s=0.8)
S8_LAND, S8_CLAP = 1.5, 3.5
def lying_pose(lt):
    P = pose(**LIE, face=1, rot=-math.pi / 2)
    P.update(footL=(-170, 0), footR=(170, 0), legbendL=-0.4, legbendR=0.4, armL=(-330, -200), armR=(330, -200), elbL=-1, elbR=1,
             curlL=0.1, curlR=0.1, lid=0.0, brow=0.6, mopen=0.2, smile=-0.2, hat_lag=(0, 0))
    # seen from above the sleeves lie on the floor: hardly any hang
    P['drapeL'] = P['drapeR'] = 0.3
    return P

def s8_nose(P):
    return head_point(P, (124, -52))

def s8_clap_wrist(P, side, nose):
    # screen: the left hand comes from below, the right from above; wrists either side of the nose, fingers toward the hat
    return nose + np.array([46.0, -side * 30.0])

def s8_pose(lt):
    land, clap = S8_LAND, S8_CLAP
    P = lying_pose(lt)
    if lt < land:
        k = seg(lt, 0, land)
        s = lerp(0.08, 0.8, ease_in(k, 2.2))
        w = 2 * math.pi * 2.1 * lt
        P.update(s=s, rot=-math.pi / 2 + (1 - k) * 4.0, x=lerp(960, LIE['x'], k), y=lerp(540, LIE['y'], k), mopen=0.9, brow=1.0, eye=1.2,
                 armL=(-330 + 70 * math.sin(w), -300 + 60 * math.cos(w)), armR=(330 + 70 * math.sin(w + 2.2), -300 + 60 * math.cos(w + 2.2)),
                 hat_lag=(0, 60), sleeve_lag=(0, -40))
    else:
        k = lt - land
        sq = 1 - 0.25 * math.exp(-k * 9) * math.cos(k * 26)
        P['squash'] = sq
        # eyes follow the falling card, then cross
        P['pup'] = (key(lt, [(land, 0), (2.0, -0.6), (2.6, 0.6), (3.6, 0.6), (3.8, 0.6)]), key(lt, [(land, 0), (2.0, 0.0)]))
        P['cross'] = key(lt, [(land, 0), (2.25, 0), (2.4, 0.8), (3.55, 0.8), (3.75, 0.0)])
        P['lid'] = key(lt, [(land, 0.6), (1.9, 0.6), (2.0, 0.0), (3.45, 0.0), (3.52, 0.95, 'out'), (3.62, 0.9), (3.8, 0.3, 'io')])
        P['brow'] = key(lt, [(land, 0.2), (2.3, 0.6), (3.0, -1.0, 'back'), (3.45, -1.0), (3.52, 0.4, 'out'), (3.62, 0.4), (3.85, -0.6, 'io')])
        P['smile'] = key(lt, [(land, -0.3), (3.0, 0.6), (3.45, 0.6), (3.52, -0.2), (3.62, -0.2), (3.85, 0.9, 'back')])
        P['mopen'] = key(lt, [(land, 0.5), (2.0, 0.0), (3.45, 0.0), (3.52, 0.3, 'out'), (3.62, 0.3), (3.8, 0.0)])
        # hands: splat flat, wind up off the floor (toward us), swing in -- and slap his own face
        nose = s8_nose(P)
        kc = seg(lt, 3.1, clap)
        wind = seg(lt, 2.92, 3.1) * (1 - kc)
        for side in (-1, 1):
            k_ = 'L' if side < 0 else 'R'
            base = np.array([side * (330 + 70 * wind), -200 - 60 * wind])
            if lt > 3.1:
                # each hand swings wide on its own side, then the two meet palm to palm over the nose (the Ace between)
                b_ = local_to_screen(P, skeleton(P)[1] + base)
                end = s8_clap_wrist(P, side, nose)
                p = b_ + (end - b_) * ease_in(kc, 2) + np.array([0.0, -side * 110 * math.sin(kc * math.pi)])
                P['arm' + k_] = arm_target_for_screen(P, side, p)
            else:
                P['arm' + k_] = tuple(base)
    s8_hands(P, lt)
    return P

def s8_hands(P, lt):
    land, clap = S8_LAND, S8_CLAP
    if lt < land:
        # the fall: fingers splayed and fluttering, wrists flapping
        P['hsL'] = P['hsR'] = 'splay'
        P['ripL'] = P['ripR'] = 0.34; P['ripfL'] = 7.0; P['ripfR'] = 7.6
        P['hscale'] = 1.05
        turn(P, -1, (0.2, -0.4, -0.9)); turn(P, 1, (-0.2, -0.4, -0.9))
        P['handL'] = 0.35 * math.sin(2 * math.pi * 2.1 * lt + 1.0); P['handR'] = 0.35 * math.sin(2 * math.pi * 2.1 * lt + 3.0)
        return
    # SPLAT: hands slap flat, palms down; the fingers bounce one after another
    dt = lt - land
    bounce = lambda d: 0.75 * math.exp(-max(d, 0) * 8) * math.sin(max(d, 0) * 24) if d > 0 else 0.0
    foL = np.array([bounce(dt - 0.03 * j) for j in (0, 1, 2, 3)])
    foR = np.array([bounce(dt - 0.03 * j) for j in (3, 2, 1, 0)])
    # dizzy: the left hand flops over, limp; the right one twitches
    flop = smooth(seg(lt, 1.92, 2.12))
    CL = ('flat', 'hold', 0.22)         # palms together, a little cupped round the trapped card
    P['hsL'] = hkey(lt, [(land, 'splay'), (land + 0.25, ('flat', 'splay', 0.5)), (1.92, ('flat', 'relax', 0.4)), (2.12, 'relax'),
                         (2.92, 'relax'), (3.05, 'claw', 'out'), (3.15, 'claw'), (3.32, 'flat', 'io'), (clap, CL)])
    P['hsR'] = hkey(lt, [(land, 'splay'), (land + 0.25, ('flat', 'splay', 0.5)), (2.45, ('flat', 'splay', 0.3)), (2.92, ('flat', 'splay', 0.3)),
                         (3.05, 'claw', 'out'), (3.15, 'claw'), (3.32, 'flat', 'io'), (clap, CL)])
    # into the clap the fingers swing round to point past his head, palms turning to face each other
    if lt > 3.1:
        w_ = smooth(seg(lt, 3.14, 3.44))
        for side in (-1, 1):
            k_ = 'L' if side < 0 else 'R'
            P['hand' + k_] = 0.0
            base = act.hand_angle(P, side)
            P['hand' + k_] = w_ * act._wrap(-math.pi / 2 - base)
    nL = nkey(lt, [(land, (0.0, 0.0, -1.0)), (1.92, (0.0, 0.0, -1.0)), (2.12, (0.35, 0.1, 1.0), 'out'), (2.92, (0.35, 0.1, 1.0)),
                   (3.05, (0.1, -0.3, -1.0), 'io'), (3.15, (0.3, -0.2, -1.0)), (3.44, (0.82, 0.0, -0.57), 'io'), (4.0, (0.82, 0.0, -0.57))])
    nR = nkey(lt, [(land, (0.0, 0.0, -1.0)), (2.92, (0.0, 0.0, -1.0)), (3.05, (-0.1, -0.3, -1.0), 'io'), (3.15, (-0.3, -0.2, -1.0)),
                   (3.44, (-0.82, 0.0, -0.57), 'io'), (4.0, (-0.82, 0.0, -0.57))])
    turn(P, -1, nL); turn(P, 1, nR)
    # impatience: the right fingers drum the floor, little finger first, twice
    drum = np.zeros(4)
    for r_ in range(2):
        for j, fi in enumerate((3, 2, 1, 0)):
            t0 = 2.5 + r_ * 0.22 + j * 0.045
            drum[fi] += 0.9 * math.exp(-((lt - t0) / 0.028) ** 2)
    twitch = 0.25 * math.exp(-((lt - 1.85) / 0.04) ** 2) * np.array([1.0, -0.6, 0.8, -0.4])
    # the clap: the fingers smack on a hair after the palms, then squeeze and tremble round the prize
    sl = np.array([0.55 * math.exp(-max(lt - clap - 0.03 * j, 0) * 10) * math.sin(max(lt - clap - 0.03 * j, 0) * 30) for j in range(4)])
    P['foL'] = foL + sl
    P['foR'] = foR + drum + twitch + sl
    P['ripL'] = 0.05 * (1 - flop) * (1 - seg(lt, 2.9, 3.0)) + 0.07 * seg(lt, clap + 0.1, clap + 0.2)
    P['ripR'] = 0.06 * (1 - seg(lt, 2.9, 3.0)) + 0.07 * seg(lt, clap + 0.1, clap + 0.2)
    P['ripfL'] = P['ripfR'] = 9.0 if lt > clap else 2.4
    # lifting off the floor brings the hands toward us
    P['hscale'] = 1.05 + 0.14 * seg(lt, 2.92, 3.1) - 0.04 * seg(lt, 3.3, clap)
    if lt > 3.1:
        P['orderL'] = P['orderR'] = 0.5

@shot(48.0, 52.0)
def S8(t, lt):
    land = S8_LAND
    def s8_bg(lt_):
        sc_ = key(lt_, [(0, 30.0), (land, 260.0, 'inn'), (4, 262.0)])
        rot_ = 0.6 - lt_ * 0.15 if lt_ < land else 0.6 - land * 0.15
        return bgs.topdown_checker(t, scale=sc_, rot=rot_, cx=960, cy=540)
    if 0.4 < lt < land:
        # half-shutter temporal blur on the rushing floor (kills wagon-wheel strobing, sells the fall)
        bg = sum(s8_bg(min(lt + (j_ / 16.0 - 0.25) / 24.0, land)) for j_ in range(9)) / 9.0
    else:
        bg = s8_bg(lt)
    P = follow(s8_pose, lt, hat=0.7, sleeve=0.5) if lt >= land else s8_pose(lt)
    A = apose(s=0.75)
    nose = s8_nose(P) if lt >= land else None
    if lt < land:
        A.update(x=-200, y=-200)
    else:
        k = seg(lt, land, 2.3)
        nose = head_point(P, (124, -52)) if nose is None else nose
        # flutter down (we look from above: it 'grows' as it nears), side to side
        x = nose[0] + 150 * math.sin(k * 3 * math.pi) * (1 - k) + 60 * (1 - k)
        y = nose[1] - 30 - 140 * (1 - k)
        A.update(x=x, y=y, s=lerp(1.2, 0.7, ease_out(k)), ang=0.6 * math.sin(k * 3 * math.pi) * (1 - k), flip=0.0, smile=1.0, eye=1.0,
                 legL=(-40, 112), legR=(40, 112), armL=(-130, -30), armR=(130, -30), pup=(-0.5, 0.5))
        if lt > 2.3:
            A.update(x=nose[0] + 10, y=nose[1] - 60, s=0.7, ang=-0.2)
            A['armR'] = (95 + 30 * math.sin(lt * 20) * seg(lt, 2.5, 3.0) * (1 - seg(lt, 3.0, 3.1)), -60 if 2.5 < lt < 3.1 else 10)
            A['brow'] = key(lt, [(2.3, 0), (3.2, 0), (3.35, 1.0)]); A['eye'] = key(lt, [(3.2, 1.0), (3.35, 1.4)]); A['mopen'] = key(lt, [(3.2, 0), (3.35, 0.8)])
    ace_gone = lt >= S8_CLAP
    def dizzy(c, g):
        if not (land + 0.05 < lt < 2.45): return
        al = smooth(seg(lt, land + 0.05, land + 0.2)) * (1 - seg(lt, 2.2, 2.45))
        hc = head_point(P, (10, -250))
        for j in range(6):
            a = lt * 7.5 + j / 6 * 2 * math.pi
            x_, y_ = hc[0] + 70 * math.cos(a), hc[1] + 190 * math.sin(a)
            front = math.cos(a) > 0
            if j % 2 == 0:
                draw_card(c, x_, y_, 0.3 * math.sin(a * 2), 0.5, flip=a * 2, idx=10 + j, alpha=al)
            else:
                star_path(c, x_, y_, 26, 10, rot=a); c.set_source_rgba(*PAL['gold'][:3], al); c.fill()
                star_path(g, x_, y_, 36, 14, rot=a); g.set_source_rgba(1.0, 0.85, 0.4, 0.6 * al); g.fill()
    hands_top = lt > 3.12
    def draw(c, g):
        # once the hands come up off the floor they travel above his face: sleeves under the head, hands over it
        draw_conjurer(c, g, P, skip_hands=hands_top)
        if lt < 3.5:
            dizzy(c, g)
        if lt >= land and not ace_gone:
            draw_ace(c, g, A)
        if hands_top:
            draw_hands_only(c, g, P)
        if lt >= 3.5:
            # flash ring
            k = seg(lt, 3.5, 4.0)
            n = head_point(P, (124, -52))
            for j in range(10):
                a = j / 10 * 2 * math.pi
                r0, r1 = 60 + 200 * k, 90 + 320 * k
                stroke_path(c, [(n[0] + r0 * math.cos(a), n[1] + r0 * math.sin(a)), (n[0] + r1 * math.cos(a), n[1] + r1 * math.sin(a))],
                            PAL['gold'][:3] + (1 - k,), 10 * (1 - k) + 1)
    shake = None
    if land <= lt < land + 0.4:
        k = (lt - land) / 0.4; shake = (18 * (1 - k) * math.sin(k * 40), 26 * (1 - k) * math.cos(k * 33))
    if 3.5 <= lt < 3.8:
        k = (lt - 3.5) / 0.3; shake = (14 * (1 - k) * math.sin(k * 50), 10 * (1 - k))
    postfx = None
    if 3.5 <= lt < 3.6:
        postfx = lambda img: img * 0.3 + 0.7
    return dict(bg=bg, draw=[draw], glow=0.8, look=dict(vign=0.4), shake=shake, postfx=postfx)

ev(48.0, 'slide_down', dur=1.4, gain=0.7); ev(49.5, 'splat'); ev(49.5, 'thud', gain=0.7)
ev(49.6, 'riffle', dur=0.6, gain=0.25); ev(50.3, 'pop', gain=0.5, pitch=5); ev(50.6, 'sparkle', gain=0.6)
ev(51.2, 'swish', gain=0.8); ev(51.5, 'clap'); ev(51.5, 'thud', gain=0.5)
# his fingers drum the floor while the Ace sits on his nose: little finger first, twice
for _r in range(2):
    for _j in range(4):
        ev(48.0 + 2.5 + _r * 0.22 + _j * 0.045, 'tiptoe', gain=0.32, pitch=-7 + 2 * _j, pan=0.25)

# =====================================================================================
# S9 52-56 : every tile of the world flips into a card and the world folds up into one deck
# =====================================================================================
S8_ROT = 0.6 - 1.5 * 0.15
TILE = 262.0

def court_face(c, x, y, ang, s, mt=0.0, mb=0.0, bt=-0.6, bb=-0.6, look_t=(0.0, 1.0), look_b=(0.0, 1.0)):
    """the King of Stars: the Conjurer trapped as a mirrored court card."""
    c.save(); c.translate(x, y); c.rotate(ang); c.scale(s, s)
    from cards import card_outline, CW, CH
    card_outline(c); c.set_source_rgba(*PAL['white']); c.fill_preserve(); c.set_source_rgba(*PAL['ink']); c.set_line_width(2.5); c.stroke()
    rrect(c, -CW / 2 + 9, -CH / 2 + 9, CW - 18, CH - 18, 5); c.set_source_rgba(*PAL['star']); c.set_line_width(2.0); c.stroke()
    c.save(); rrect(c, -CW / 2 + 10, -CH / 2 + 10, CW - 20, CH - 20, 5); c.clip()
    # robe bands
    for half, (m, b, lk) in ((1, (mt, bt, look_t)), (-1, (mb, bb, look_b))):
        c.save(); c.rotate(0 if half == 1 else math.pi)
        c.rectangle(-CW / 2, -2, CW, 4); c.set_source_rgba(*PAL['ink']); c.fill()
        poly(c, np.array([(-CW / 2, 0), (-18, -22), (18, -22), (CW / 2, 0)]), PAL['robe'])
        poly(c, np.array([(-14, 0), (0, -20), (14, 0)]), PAL['lining'])
        P = pose(mopen=m, brow=b, smile=-0.3 if b < 0 else 0.5, lid=0.15, pup=lk, eye=1.0, teeth=1.0)
        c.save(); c.translate(-10, -6); c.scale(0.2, 0.2)
        draw_head(c, None, P, np.array([0.0, 0.0]))
        c.restore()
        c.restore()
    c.restore()
    c.select_font_face('Liberation Serif', 0, 1); c.set_font_size(15)
    for sgn in (1, -1):
        c.save(); c.rotate(0 if sgn == 1 else math.pi); c.set_source_rgba(*PAL['star'])
        c.move_to(-CW / 2 + 3, -CH / 2 + 17); c.show_text('K'); star_path(c, -CW / 2 + 9, -CH / 2 + 26, 4.5, 2); c.fill(); c.restore()
    c.restore()

WF_PR = np.array([960 + 130 * 1.3 - 20, 520 + 40 * 1.3]); WF_PL = np.array([960 - 130 * 1.3 + 20, 520 + 40 * 1.3])

def wf_launch(k):
    """first time after the 55.5 thwap that card k leaves the right glove"""
    n = math.ceil(k / 7 - 0.7)
    return 56.0 + (n - k / 7) / 1.4

def draw_waterfall(c, t, deck_pop=1.0):
    """the Ace's encore: a small deck in the right glove, cards arcing over to the left glove (S9 end -> S10)"""
    if deck_pop > 0.01:
        draw_deck(c, WF_PR[0], WF_PR[1], 0.0, 0.55 * deck_pop, n=6)
    lt10 = t - 56.0
    for k in range(7):
        if t < wf_launch(k): continue
        u = (lt10 * 1.4 + k / 7) % 1.0
        p = WF_PR + (WF_PL - WF_PR) * u + np.array([0, -260 * math.sin(u * math.pi)])
        draw_card(c, p[0], p[1], ang=(u - 0.5) * 2.4, scale=0.55, flip=u * 2 * math.pi, idx=k)

def s9_pose(lt):
    """continues S8's final pose: smug, palms clapped over the Ace -- which bursts out between them at 0.2"""
    if lt < 0:
        return s8_pose(4.0 + lt)
    P = s8_pose(4.0)
    nose = s8_nose(P)
    kb = seg(lt, 0.2, 0.32)
    eb = back_out(kb, 1.4) if kb > 0 else 0.0
    for side in (-1, 1):
        k_ = 'L' if side < 0 else 'R'
        p = s8_clap_wrist(P, side, nose) + np.array([34.0, -side * 70.0]) * eb
        P['arm' + k_] = arm_target_for_screen(P, side, p)
    if kb > 0:
        P['hsL'] = hkey(lt, [(0.2, ('flat', 'hold', 0.22)), (0.3, 'splay', 'out'), (0.9, ('splay', 'open', 0.5))])
        P['hsR'] = P['hsL']
        P['foL'] = succession(lt, 0.2, 0.08, -0.8)
        P['foR'] = succession(lt, 0.2, 0.08, -0.8, order=(3, 2, 1, 0))
        for side in (-1, 1):
            k_ = 'L' if side < 0 else 'R'
            P['hand' + k_] = 0.0
            base = act.hand_angle(P, side)
            P['hand' + k_] = act._wrap(-math.pi / 2 - 0.5 * side * eb - base)
        turn(P, -1, nkey(lt, [(0.2, (0.82, 0.0, -0.57)), (0.32, (0.5, 0.2, 0.85))]))
        turn(P, 1, nkey(lt, [(0.2, (-0.82, 0.0, -0.57)), (0.32, (-0.5, 0.2, 0.85))]))
        P['ripL'] = P['ripR'] = 0.12 * seg(lt, 0.3, 0.4)
    # smug... then the card he caught escapes in his face
    P.update(smile=key(lt, [(0, 0.9), (0.2, 0.9), (0.3, -0.5, 'out')]), brow=key(lt, [(0, -0.6), (0.2, -0.6), (0.28, 1.0, 'back')]),
             lid=key(lt, [(0, 0.3), (0.2, 0.3), (0.26, 0.0, 'out')]), pup=(key(lt, [(0, 0.6), (0.22, 0.6), (0.4, -0.3)]), key(lt, [(0, 0.0), (0.22, 0.0), (0.4, -0.9)])),
             cross=0.0, mopen=key(lt, [(0, 0.0), (0.22, 0.0), (0.3, 0.8, 'out')]), eye=key(lt, [(0, 1.0), (0.22, 1.0), (0.3, 1.35, 'back')]))
    return P

@shot(52.0, 56.0)
def S9(t, lt):
    P = follow(s9_pose, lt, hat=0.7, sleeve=0.5)
    nose = s8_nose(P)
    cr, sr = math.cos(S8_ROT), math.sin(S8_ROT)
    tiles = []
    for iu in range(-6, 7):
        for iv in range(-6, 7):
            # tile center in screen (inverse of topdown mapping)
            u, v = (iu + 0.5) * TILE, (iv + 0.5) * TILE
            x = 960 + u * cr + v * sr; y = 540 - u * sr + v * cr
            if -TILE < x < W + TILE and -TILE < y < H + TILE:
                tiles.append((x, y, (iu + iv) % 2))
    # wave from the clap point
    def tile_state(x, y, par, i):
        d = math.hypot(x - nose[0], y - nose[1])
        t0 = 0.15 + d / 1900.0
        fl = seg(lt, t0, t0 + 0.35) * math.pi
        k = ease_in(seg(lt, t0 + 0.45, 3.26 + 0.03 * (i % 7)), 1.6)
        return fl, k
    def draw(c, g):
        c.set_source_rgba(*PAL['ink']); c.paint_with_alpha(1 - ease_io(seg(lt, 3.0, 3.9)))
        center = WF_PR.copy()   # everything swirls into the Ace's right glove
        order = []
        for i, (x, y, par) in enumerate(tiles):
            fl, k = tile_state(x, y, par, i)
            order.append((k, i, x, y, par, fl))
        order.sort()
        for (k, i, x, y, par, fl) in order:
            if k >= 1: continue
            # swirl to the center
            ang0 = math.atan2(y - center[1], x - center[0]); r0 = math.hypot(x - center[0], y - center[1])
            a = ang0 + k * 3.0; r = r0 * (1 - k)
            px, py = center[0] + r * math.cos(a), center[1] + r * math.sin(a)
            sc = lerp(TILE / 100.0 * 1.0, 1.0, ease_out(k)) if fl >= math.pi / 2 else TILE / 100.0
            rot = -S8_ROT + k * 4.0
            if fl < math.pi / 2:
                cf = max(math.cos(fl), 0.02)
                c.save(); c.translate(px, py); c.rotate(rot); c.scale(cf, 1)
                c.rectangle(-TILE / 2, -TILE / 2, TILE, TILE)
                c.set_source_rgba(*(PAL['ivory'] if par == 0 else PAL['ink'])); c.fill()
                if par == 1:
                    c.rectangle(-TILE / 2, -TILE / 2, TILE, TILE); c.set_source_rgba(0.2, 0.2, 0.25, 1); c.set_line_width(2); c.stroke()
                c.restore()
            else:
                draw_card(c, px, py, rot, sc * 0.85, flip=fl, idx=i)
        # the conjurer: flattened by the passing wave, he turns into a card himself
        dme = math.hypot(P['x'] - 300 - nose[0], P['y'] - nose[1])
        flp = seg(lt, 0.5, 0.95) * math.pi
        kme = ease_in(seg(lt, 1.2, 3.0), 1.6)
        if flp < math.pi / 2:
            cf = max(math.cos(flp), 0.02)
            mid = local_to_screen(P, (0, -500))
            c.save(); c.translate(mid[0], mid[1]); c.scale(1, cf); c.translate(-mid[0], -mid[1])
            g.save(); g.translate(mid[0], mid[1]); g.scale(1, cf); g.translate(-mid[0], -mid[1])
            draw_conjurer(c, g, P, skip_hands=True)
            draw_hands_only(c, g, P)
            c.restore(); g.restore()
        elif kme < 1:
            mid = local_to_screen(P, (0, -500))
            px = lerp(mid[0], center[0], kme); py = lerp(mid[1], center[1], kme) - 200 * math.sin(kme * math.pi)
            court_face(c, px, py, -math.pi / 2 * (1 - kme) + kme * 6.28, lerp(4.5, 1.0, kme))
        # the Ace pops out of the clapped hands and lands, beaming, at the center
        ka = seg(lt, 0.2, 1.4)
        if lt > 0.2:
            A = apose(s=lerp(0.6, 1.3, ease_out(ka)))
            A.update(x=lerp(nose[0], 960, ease_io(ka)), y=lerp(nose[1], 520, ease_io(ka)) - 300 * math.sin(ka * math.pi),
                     ang=(1 - ka) * 6.28, smile=1.0, mopen=0.6 * (1 - ka), legL=(-30, 125), legR=(30, 125),
                     armL=(-120, -60), armR=(120, -60), pup=(0, -0.6))
            if lt > 3.2:
                # hands out: the swirl slaps into the right glove as a deck (THWAP, 55.5), a beat of silence,
                # then the encore waterfall starts and carries straight into S10
                lt10 = t - 56.0
                kk = ease_io(seg(lt, 3.2, 3.45))
                A['armR'] = (lerp(120, 130, kk), lerp(-60, 40 + 10 * math.sin(lt10 * 6) * seg(lt, 3.55, 3.8), kk))
                A['armL'] = (lerp(-120, -130, kk), lerp(-60, 40, kk))
                A['pup'] = (lerp(0, 0.9, kk), -0.2) if lt < 3.6 else (-0.8 + 1.6 * ((lt10 * 1.4) % 1.0), -0.4)
                if lt > 3.5:
                    sq = 1 - 0.14 * math.exp(-(lt - 3.5) * 12) * math.cos((lt - 3.5) * 32)
                    A['sy'] = sq; A['sx'] = 2 - sq
            draw_ace(c, g, A)
        if lt > 3.36:
            draw_waterfall(c, t, deck_pop=back_out(seg(lt, 3.36, 3.5), 2.2))
    # push in on the Ace as the swirl lands in his glove; held across the cut into S10's encore
    cam = (960, key(lt, [(2.4, 540), (3.4, S10_CAM[1], 'io')]), key(lt, [(2.4, 1.0), (3.4, S10_CAM[2], 'io')]))
    return dict(bg=black(960, 560, 800, 0.85), draw=[draw], glow=0.8, look=dict(vign=0.45), cam=cam)

S10_CAM = (960, 470, 1.85)

ev(52.0, 'riffle', dur=3.5, gain=1.0); ev(52.5, 'whoosh', dur=2.8, gain=0.6); ev(52.6, 'zip', gain=0.6); ev(55.5, 'card_flick', gain=1.0)

# =====================================================================================
# S10 56-65 : the Ace's encore. The deck is fanned... every card is the Conjurer, two-headed and furious.
# =====================================================================================
@shot(56.0, 65.0)
def S10(t, lt):
    A = apose(s=1.3, x=960, y=key(lt, [(0, 520), (1.8, 600, 'io')]), smile=1.0, pup=(0, -0.5))
    deck = np.array([960 + 0, 640.0])
    cam = (960, 540, 1.0)
    if lt < 1.8:
        # mini waterfall: right glove -> left glove
        A['armR'] = (130, 40 + 10 * math.sin(lt * 6)); A['armL'] = (-130, 40)
        A['pup'] = (-0.8 + 1.6 * ((lt * 1.4) % 1.0), -0.4)
    elif lt < 4.5:
        A['armR'] = (110, -60); A['armL'] = (-110, -60); A['pup'] = (0, -1.0)
    elif lt < 5.6:
        A['armR'] = (130, -130 + 40 * math.sin(lt * 10)); A['armL'] = (-130, -130 - 40 * math.sin(lt * 10))
        A['pup'] = (0.0, 0.0); A['brow'] = 0.8; A['smile'] = 0.6
        A['blink'] = 1.0 if 5.0 < lt < 5.18 else 0.0
    else:
        A['armR'] = (60, 30); A['armL'] = (-60, 30)
    # bow
    bow = key(lt, [(5.95, 0.0), (6.3, 0.55, 'back'), (6.7, 0.55), (6.95, 0.0, 'back')])
    if bow > 0:
        A['ang'] = -bow * 0.6; A['armR'] = (130, -20 - 120 * bow); A['armL'] = (-100, 60)
    fan_open = key(lt, [(1.8, 0.0), (2.2, 1.0, 'back'), (4.9, 1.0), (5.0, 0.0, 'inn')])
    # opens close on the encore (continuing S9's push-in), kicks back as the fan bursts open, then dives at the King faces
    zoom = key(lt, [(0, S10_CAM[2]), (1.75, S10_CAM[2]), (2.2, 1.3, 'out'), (2.5, 1.3), (3.0, 2.7, 'io'), (4.5, 2.8), (4.9, 1.4, 'io'), (9, 1.5)])
    cam = (960, key(lt, [(0, S10_CAM[1]), (1.75, S10_CAM[1] + 30), (2.2, 480, 'out'), (2.5, 480), (3.0, 330, 'io'), (4.5, 330), (4.9, 520, 'io')]), zoom)
    fan_c = np.array([960.0, 340.0])
    def draw_wheel(c, g):
        # CLIMAX: the Ace springs the fan into the conjurer's own card wheel, with the King spun round screaming
        if 4.95 <= lt < 5.78:
            kw = seg(lt, 4.95, 5.22); kc = ease_in(seg(lt, 5.5, 5.78), 2)
            wc = np.array([960.0, 470.0]) * (1 - kc) + np.array([A['x'], A['y'] + 10]) * kc
            R_ = 265 * back_out(kw, 1.6) * (1 - kc)
            spin = 9.0 * (lt - 4.95) + 4.0 * (lt - 4.95) ** 2
            n = 24
            g.set_line_width(10)
            for j in range(n):
                a = -math.pi / 2 + spin + j / n * 2 * math.pi * min(1.0, kw * 1.4 + 0.1)
                x_, y_ = wc[0] + R_ * math.cos(a), wc[1] + R_ * math.sin(a)
                # light trail
                g.arc(wc[0], wc[1], max(R_, 1), a - 0.35, a); g.set_source_rgba(1.0, 0.85, 0.5, 0.35 * (1 - kc)); g.stroke()
                if j == 0:
                    court_face(c, x_, y_, a + math.pi / 2, 1.05 * (1 - 0.5 * kc), mt=0.9, mb=0.9, bt=1.0, bb=1.0, look_t=(0.0, -1.0), look_b=(0.0, -1.0))
                else:
                    draw_card(c, x_, y_, a + math.pi / 2, 0.95 * (1 - 0.5 * kc), flip=math.pi * (j % 2) + 0.5 * math.sin(spin * 2 + j), idx=j + 3)
            if kc > 0.97:
                star_path(g, wc[0], wc[1], 80, 12); g.set_source_rgba(1, 1, 1, 0.8); g.fill()
    def draw(c, g):
        draw_wheel(c, g)
        draw_ace(c, g, A)
        if lt < 1.8:
            draw_waterfall(c, t, deck_pop=1.0 - seg(lt, 1.6, 1.8))
        if fan_open > 0.01:
            n = 7
            for k in (0, 1, 2, 6, 5, 4, 3):
                a = (k - (n - 1) / 2) * 0.24 * fan_open
                px = fan_c[0] + math.sin(a) * 60 * fan_open; py = fan_c[1] + 120 - math.cos(a) * 60 * fan_open
                if k == 3:
                    # the centre card argues with itself
                    ph = lt - 2.6
                    mt = max(0, math.sin(ph * 14)) * (0.9 if (ph % 1.2) < 0.6 else 0.0)
                    mb = max(0, math.sin(ph * 14 + 1)) * (0.9 if (ph % 1.2) >= 0.6 else 0.0)
                    court_face(c, px, py - 20, a, 1.45 * (0.7 + 0.3 * fan_open), mt=mt, mb=mb, bt=-0.9, bb=-0.9,
                               look_t=(0.2, 1.0), look_b=(0.2, 1.0))
                else:
                    court_face(c, px, py, a, 1.2 * (0.7 + 0.3 * fan_open), mt=0.0, mb=0.0, bt=-0.7, bb=-0.7)
        else:
            if lt < 1.8 or lt > 5.6:
                pass
        # final glint on the star
        if 6.45 < lt < 6.9:
            k = seg(lt, 6.45, 6.9)
            s = math.sin(k * math.pi)
            star_path(g, A['x'] + 10, A['y'] - 10, 90 * s, 10 * s); g.set_source_rgba(*PAL['white']); g.fill()
            star_path(c, A['x'] + 10, A['y'] - 10, 40 * s, 5 * s); c.set_source_rgba(*PAL['white'][:3], 0.9); c.fill()
    fade = key(lt, [(0, 1.0), (6.85, 1.0), (7.0, 0.0, 'lin')])
    postfx = (lambda img: img * fade) if fade < 1 else None
    if lt >= 7.0:
        # end title: letters flip in like cards
        def title(c, g):
            import cairo as _c
            txt = 'The Ace of Stars'
            c.select_font_face('Liberation Serif', _c.FONT_SLANT_ITALIC, _c.FONT_WEIGHT_BOLD)
            c.set_font_size(118)
            g.select_font_face('Liberation Serif', _c.FONT_SLANT_ITALIC, _c.FONT_WEIGHT_BOLD)
            g.set_font_size(118)
            widths = [c.text_extents(ch).x_advance for ch in txt]
            total = sum(widths)
            x = 960 - total / 2
            for i, ch in enumerate(txt):
                k = seg(lt, 7.0 + i * 0.025, 7.0 + i * 0.025 + 0.25)
                sx = math.cos((1 - back_out(k, 1.4)) * math.pi / 2)
                if k > 0 and ch != ' ':
                    cxl = x + widths[i] / 2
                    for cc, col in ((g, PAL['gold'][:3] + (0.35,)), (c, PAL['gold'])):
                        cc.save(); cc.translate(cxl, 590); cc.scale(max(sx, 0.02), 1)
                        cc.move_to(-widths[i] / 2, 0); cc.text_path(ch)
                        cc.set_source_rgba(*col); cc.fill()
                        cc.restore()
                x += widths[i]
            # stinger: the trapped King pops up from the bottom of frame, blows a raspberry at us, ducks away
            up_ = back_out(seg(lt, 8.0, 8.18), 2.0) * (1 - ease_in(seg(lt, 8.72, 8.9), 2))
            if up_ > 0.001:
                ky = 1330 - 450 * up_
                lk = (key(lt, [(8.1, 0.0), (8.25, -1.0), (8.38, 1.0), (8.5, 0.0)]), -0.4)
                mt = 0.9 if 8.5 < lt < 8.72 else 0.0
                court_face(c, 1530, ky, -0.12 + 0.05 * math.sin(lt * 30) * (8.5 < lt < 8.72), 3.3, mt=mt, mb=0.0, bt=-1.0, bb=-0.6, look_t=lk, look_b=(0.0, 1.0))
                if 8.5 < lt < 8.72:
                    kq = seg(lt, 8.5, 8.72)
                    for j in range(5):
                        aa = -1.3 + j * 0.25
                        r0 = 170 + 200 * kq
                        c.move_to(1530 + 60 + r0 * math.cos(aa), ky - 200 + r0 * math.sin(aa))
                        c.line_to(1530 + 60 + (r0 + 50) * math.cos(aa), ky - 200 + (r0 + 50) * math.sin(aa))
                        c.set_line_width(6); c.set_source_rgba(*PAL['gold'][:3], 1 - kq); c.stroke()
            k = seg(lt, 7.5, 7.85)
            if k > 0:
                for sx_ in (-1, 1):
                    star_path(c, 960 + sx_ * (total / 2 + 70), 552, 26 * back_out(k), 11 * back_out(k), rot=-math.pi / 2 + sx_ * 0.2)
                    c.set_source_rgba(*PAL['star']); c.fill()
        return dict(bg=black(), draw=[title], glow=0.6, look=dict(vign=0.45))
    return dict(bg=black(960, 560, 800, 0.85), draw=[draw], glow=0.9, look=dict(vign=0.45), cam=cam, postfx=postfx)

# one soft flick each time a waterfall card lands in the left glove (S9 end -> S10)
_fl = sorted(56.0 + (_n - _k / 7) / 1.4 for _k in range(7) for _n in range(-1, 3))
for _i, _tf in enumerate(_fl):
    if 55.55 <= _tf <= 57.8 and _i % 2 == 0:
        ev(_tf, 'card_flick', gain=0.35, pan=-0.35 + 0.1 * (_i % 3))
ev(57.8, 'riffle', dur=0.4, gain=0.7); ev(58.2, 'sparkle')
ev(64.0, 'pop', gain=0.6); ev(64.25, 'tick', gain=0.5); ev(64.38, 'tick', gain=0.5); ev(64.5, 'pfft', gain=0.9); ev(64.72, 'slide_down', gain=0.5); ev(61.0, 'sparkle', gain=0.5); ev(60.95, 'whoosh', dur=0.5, gain=0.8); ev(61.0, 'riffle', dur=0.55, gain=0.6); ev(63.0, 'riffle', dur=0.6, gain=0.5); ev(63.5, 'glint', gain=0.7); ev(61.55, 'card_flick', gain=1.0); ev(61.95, 'swish', gain=0.6); ev(62.5, 'glint')

# S5 28-36 lives in its own module (the 3D card staircase)
import shot_stairs  # noqa: E402,F401

SHOTS.sort(key=lambda s_: s_[0])

# camera-whip accents for the reworked opening (S2 swap-whip, S3 snap-in / release, S4 chase pan)
ev(6.05, 'swish', gain=0.35, pan=0.3); ev(18.7, 'swish', gain=0.4, pan=0.4); ev(22.85, 'whoosh', dur=0.45, gain=0.45, pan=0.2)
ev(27.35, 'whoosh', dur=0.65, gain=0.55, pan=0.6)
# the S2 waterfall: a riffle on every swing of the cascade, panned with the swing
for _k in range(7):
    ev(4.5 + 0.5 * _k, 'riffle', dur=0.42, gain=0.28, pan=0.45 * (1 if _k % 2 == 0 else -1))
