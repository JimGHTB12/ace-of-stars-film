"""The Conjurer: a tall vain showman built from flat ribbons, lavender skin, vermilion robe, indigo hat with a
gold star, gold rings with glowing jewels.

v9 rig: 3D skeletal hands (hand.py) on long bony forearms that come out of draped bell sleeves; the sleeves hang
by gravity and swing on springs; a fuller face (jaw drop, laugh-squint, asymmetric brows, smirk, head stretch).
Every v8 pose parameter still works; the new ones default to the v8 look."""
import math
import numpy as np
import cairo
from core import *
import hand as HD

DEF_ROLL = 0.9
DEF = dict(
    x=960, y=1000, s=1.0, face=1, rot=0.0,
    hip=(0, -430), lean=0.0, bend=0.0, neck_h=300, squash=1.0,
    footL=(-90, 0), footR=(110, 0), legbendL=0.0, legbendR=0.0,
    armL=(-200, 160), armR=(200, 160), elbL=-1.0, elbR=1.0,
    handL=0.0, handR=0.0, curlL=0.2, curlR=0.2, spreadL=1.0, spreadR=1.0,
    head=0.0, head_dx=0.0, head_dy=0.0,
    eye=1.0, lid=0.45, pup=(0.0, 0.0), brow=0.0, smile=0.6, mopen=0.0, teeth=1.0,
    hat_lag=(0.0, 0.0), beard_lag=(0.0, 0.0), sleeve_lag=(0.0, 0.0),
    dizzy=0.0, alpha=1.0, cross=0.0, hat_down=0.0, sash=None,
    # --- v9 rig
    hsL=None, hsR=None, rollL=None, rollR=None, pitchL=0.0, pitchR=0.0, hscale=1.0, drape=1.0,
    foL=None, foR=None, orderL=0, orderR=1, silL=0.0, silR=0.0, reachL=0.0, reachR=0.0,
    sleeve_dynL=(0.0, 0.0), sleeve_dynR=(0.0, 0.0), hand_dynL=0.0, hand_dynR=0.0,
    jaw=0.0, smirk=0.0, browN=0.0, browF=0.0, squint=0.0, hsq=0.0, glowJ=1.0, zL=0.0, zR=0.0,
    latL=None, latR=None, ripL=0.0, ripR=0.0, dragL=1.0, dragR=1.0, cuffL=0.30, cuffR=0.30,
)

def pose(**kw):
    p = dict(DEF); p.update(kw); return p

def ik(S, T, l1, l2, sign):
    S = np.asarray(S, float); T = np.asarray(T, float)
    d = T - S; L = np.linalg.norm(d) + 1e-9
    if L >= l1 + l2:
        E = S + d * (l1 / (l1 + l2))
        return E
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - a * a, 0))
    u = d / L; n = np.array([-u[1], u[0]])
    return S + u * a + n * h * sign

def _devscale(c):
    m = c.get_matrix()
    return math.sqrt(abs(m.xx * m.yy - m.xy * m.yx)) + 1e-9

# ---------------------------------------------------------------- hands
def hand_state(P, side):
    k = 'R' if side > 0 else 'L'
    hs = P.get('hs' + k)
    if hs is None:
        hs = HD.from_curl(P['curl' + k], P['spread' + k])
    elif isinstance(hs, str):
        hs = HD.SHAPES[hs]
    elif isinstance(hs, tuple):
        hs = HD.blend(*hs)
    fo = P.get('fo' + k)
    if fo is not None:
        hs = HD.add_finger_offsets(hs, fo)
    la = P.get('lat' + k)
    if la is not None:
        hs = dict(hs); hs['lat'] = np.asarray(la, float)
    roll = P.get('roll' + k)
    roll = DEF_ROLL if roll is None else roll
    pitch = P.get('pitch' + k, 0.0) or 0.0
    return hs, roll, pitch

def hand_scale(P, side):
    k = 'R' if side > 0 else 'L'
    return P.get('hscale', 1.0) * (1 + 0.85 * P.get('reach' + k, 0.0))

def draw_hand(c, g, Wr, ang, curl, spread, side, glow_on=True):
    """legacy entry (v8 signature): side=+1/-1 mirrors thumb (v8 passed -side of the arm)."""
    hs = HD.from_curl(curl, spread)
    G = HD.hand_geom(Wr, ang, hs, side=-side, roll=DEF_ROLL, pitch=0.0, scale=0.86)
    sc = _devscale(c)
    HD.draw_hand3d(c, g, G, lw=_lw(sc), glow_on=glow_on)

def _lw(devscale):
    px = 1.35 + 0.9 * clamp((devscale - 0.45) / 1.4)
    return px / devscale

# ---------------------------------------------------------------- head
HEAD_PTS = [(-30, 2), (-56, -52), (-58, -122), (-30, -168), (18, -178), (52, -150), (60, -116),
            (66, -98), (96, -70), (118, -50), (104, -40), (76, -44), (64, -36), (62, -22), (58, -8),
            (46, 18), (24, 34), (4, 30), (-12, 14)]

def head_xform(P, neck):
    hx, hy = neck[0] + P['head_dx'], neck[1] - 8 + P['head_dy']
    return hx, hy, P['head']

def _jaw_drop(P):
    return 30.0 * clamp((P['mopen'] - 0.3) / 0.9) + 36.0 * P.get('jaw', 0.0)

def _jaw_w(y):
    return clamp((y + 30.0) / 42.0)

def draw_head(c, g, P, neck, court=False):
    hx, hy, ha = head_xform(P, neck)
    HS = 1.55
    hq = P.get('hsq', 0.0)
    sy_, sx_ = HS * (1 + hq), HS / math.sqrt(max(1 + hq, 0.2))
    c.save(); c.translate(hx, hy); c.rotate(ha); c.scale(sx_, sy_)
    if g is not None:
        g.save(); g.translate(hx, hy); g.rotate(ha); g.scale(sx_, sy_)
    ink = PAL['beard']
    jd = _jaw_drop(P)
    # ---- beard (behind), rides on the chin
    bl = P['beard_lag']
    B = catmull([(36, 10 + jd), (40, 70 + jd), (30 + bl[0] * .5, 130 + bl[1] * .5 + jd), (44 + bl[0], 172 + bl[1] + jd), (66 + bl[0], 162 + bl[1] + jd)], 40)
    fill_ribbon(c, B, taper(len(B), 26, 3, p=0.8), ink)
    # ---- ear + earring
    ear = catmull([(-30, -70), (-52, -96), (-62, -84), (-48, -62), (-34, -58)], 20)
    poly(c, ear, PAL['skin_dk'])
    c.new_sub_path(); c.arc(-46, -48, 9, 0, 2 * math.pi); c.set_source_rgba(*PAL['gold']); c.set_line_width(4); c.stroke()
    if g is not None: circle(g, -46, -40, 5, PAL['gold'])
    # ---- face (jaw drops with a wide-open mouth)
    HP = [(x, y + jd * _jaw_w(y)) for (x, y) in HEAD_PTS]
    F = catmull(HP + [HP[0]], 120)
    poly(c, F, PAL['skin'])
    S = catmull([(-30, 2 + jd), (-56, -52), (-58, -122), (-40, -150), (-30, -110), (-26, -60), (-8, 10 + jd)], 40)
    poly(c, S, PAL['skin_dk'])
    # ---- eyes
    eo = P['eye']; lid = P['lid']; pdx, pdy = P['pup']
    eo_all = eo
    for (ex, ey, sc, bx, wk) in ((22, -104, 1.0, P.get('browN', 0.0), P.get('winkN', 0.0)),
                                 (60, -108, 0.75, P.get('browF', 0.0), P.get('winkF', 0.0))):
        b = P['brow'] + bx
        eo = eo_all * (1 - clamp(wk))
        sq = clamp(P.get('squint', 0.0) + 0.6 * clamp(wk))
        rx, ry = 15 * sc, 11 * sc * (0.25 + 0.75 * eo) * (1.0 + 0.3 * max(0, b))
        ellipse(c, ex, ey, rx, max(ry, 0.8), 0.08, PAL['white'])
        if ry > 2:
            pr = 5.5 * sc * (1 - 0.35 * max(0, b))
            if P['dizzy'] > 0:
                c.save(); c.translate(ex, ey)
                ph = P['dizzy']
                pts = [(math.cos(a + ph) * a * 0.9 * sc, math.sin(a + ph) * a * 0.9 * sc) for a in np.linspace(0, 10, 50)]
                stroke_path(c, pts, ink, 1.8); c.restore()
            else:
                cx_ = P['cross'] * (1 if sc == 1.0 else -1)
                px_, py_ = ex + (pdx + cx_) * 6 * sc, ey + pdy * 4 * sc
                circle(c, px_, py_, pr, ink)
                circle(c, px_ - pr * 0.35, py_ - pr * 0.4, pr * 0.28, PAL['white'])
        # heavy lid + laugh squint (lower lid rising)
        L = max(lid, 1 - eo)
        if L > 0.02 or sq > 0.02:
            c.save()
            c.new_sub_path(); c.save(); c.translate(ex, ey); c.rotate(0.08); c.scale(rx + 1.5, max(ry, 0.8) + 1.5)
            c.arc(0, 0, 1, 0, 2 * math.pi); c.restore(); c.clip()
            if L > 0.02:
                c.rectangle(ex - 30, ey - 30, 60, 30 - 1 + (2 * ry + 2) * (L - 0.5)); c.set_source_rgba(*PAL['skin_dk']); c.fill()
            if sq > 0.02:
                yl = ey + ry + 2 - (2 * ry + 2) * sq * 0.75
                c.move_to(ex - 30, ey + 30); c.line_to(ex - 30, yl + 4); c.curve_to(ex - 10, yl - 6 * sq, ex + 10, yl - 6 * sq, ex + 30, yl + 4)
                c.line_to(ex + 30, ey + 30); c.close_path(); c.set_source_rgba(*PAL['skin']); c.fill()
            c.restore()
            if sq > 0.05:
                yl = ey + ry + 2 - (2 * ry + 2) * sq * 0.75
                stroke_path(c, catmull([(ex - rx, yl + 3), (ex, yl - 5 * sq), (ex + rx, yl + 2)], 10), PAL['skin_dk'], 2.2 * sc)
        stroke_path(c, [(ex - rx - 2, ey + (2 * ry) * (min(L, .98) - .5) + 1), (ex + rx + 2, ey + (2 * ry) * (min(L, .98) - .5) - 1)], ink, 2.6 * sc)
        # brow
        stroke_path(c, catmull([(ex - 16 * sc, ey - 18 - 6 * b), (ex, ey - 24 - 8 * b + 4 * min(b, 0)),
                                (ex + 16 * sc, ey - 20 - 6 * b - 10 * min(b, 0))], 12), ink, 4 * sc)
    # ---- mouth
    sm, mo = P['smile'], P['mopen']
    smk = P.get('smirk', 0.0)
    m0, m1 = (48, -28 - 9 * smk), (82, -30 + 3 * smk)
    if mo > 0.05:
        top = catmull([m0, (64, -30 + 4 * sm - 3 * smk), m1], 16)
        low_y = -30 + 26 * mo + 6 * sm + jd * 0.85
        bot = catmull([m1, (68, low_y), (50, -28 + 16 * mo + jd * 0.7), m0], 16)
        poly(c, np.vstack([top, bot]), (0.35, 0.06, 0.12, 1))
        c.save(); poly(c, np.vstack([top, bot])); c.clip()
        if P['teeth'] > 0:
            fill_ribbon(c, top + np.array([0, 3.5]), np.full(len(top), 6.0 + 2 * clamp(mo - 0.5)), PAL['white'])
        tongue = catmull([(54, low_y - 4), (66, low_y + 2), (76, low_y - 6)], 10)
        stroke_path(c, tongue, (0.85, 0.35, 0.45, 1), 7 + 4 * clamp(mo - 0.4))
        c.restore()
    else:
        stroke_path(c, catmull([(46, -30 - 8 * sm - 9 * smk), (54, -26 - 3 * smk), (66, -27 + 3 * sm), (84, -36 - 10 * sm + 4 * smk)], 16), ink, 3)
    # ---- mustache: two tapered spirals curling up and out (lift with the smile)
    for sgn in (1, -1):
        base = np.array([72.0, -44.0 - 3 * sm])
        pts = []
        n = 34
        for i in range(n):
            a = i / (n - 1)
            if a < 0.55:
                u = a / 0.55
                pts.append(base + np.array([sgn * (8 + 52 * u), 6 * math.sin(u * math.pi) - 10 * u * u - (6 * smk * u if sgn < 0 else 0)]))
            else:
                u = (a - 0.55) / 0.45
                cx, cy = base[0] + sgn * 60, base[1] - 22 - (6 * smk if sgn < 0 else 0)
                r = 13 * (1 - 0.65 * u)
                pts.append(np.array([cx + sgn * r * math.sin(u * math.pi * 1.6), cy + r * math.cos(u * math.pi * 1.6)]))
        C = catmull([tuple(p) for p in pts[::2]] + [tuple(pts[-1])], 50)
        fill_ribbon(c, C, taper(len(C), 13, 2.0, p=0.6), ink)
    # ---- hat
    if not P.get('hat_off'):
        hl = P['hat_lag']
        c.save(); c.translate(0, P['hat_down'] * 78); c.rotate(P['hat_down'] * 0.12)
        if g is not None:
            g.save(); g.translate(0, P['hat_down'] * 78)
        _hat_shape(c, g, hl)
        c.restore()
        if g is not None: g.restore()
    c.restore()
    if g is not None: g.restore()

def _hat_shape(c, g, hl):
    base_l, base_r = np.array([-62, -128]), np.array([58, -164])
    mid = (base_l + base_r) / 2
    tip = mid + np.array([-60 + hl[0], -250 + hl[1]])
    curl_ = tip + np.array([-55 + hl[0] * .6, 30 + hl[1] * .4])
    spine = catmull([mid, mid + np.array([-6, -110]), tip, curl_], 60)
    fill_ribbon(c, spine, taper(len(spine), 122, 10, p=0.9), PAL['hat'])
    sh = ribbon_poly(spine + normals(spine) * 22, taper(len(spine), 50, 4, p=0.9))
    poly(c, sh, PAL['hat_dk'])
    band = catmull([base_l + [-6, 6], mid + [0, -6], base_r + [6, -4]], 20)
    fill_ribbon(c, band, np.full(len(band), 24.0), PAL['gold'])
    circle(c, mid[0], mid[1] - 2, 11, PAL['ruby']); circle(c, mid[0] - 3, mid[1] - 5, 3, PAL['white'])
    if g is not None: circle(g, mid[0], mid[1] - 2, 12, PAL['ruby'])
    st = curl_
    c.save(); star_path(c, st[0], st[1], 22, 9, rot=-math.pi / 2 + 0.3); c.set_source_rgba(*PAL['gold']); c.fill(); c.restore()
    if g is not None:
        g.save(); star_path(g, st[0], st[1], 24, 10, rot=-math.pi / 2 + 0.3); g.set_source_rgba(*PAL['gold']); g.fill(); g.restore()

def draw_hat(c, g, x, y, s, rot=0.0, hl=(0.0, 0.0)):
    """the hat on its own (band centre at x, y), at conjurer scale s -- for when it comes off"""
    HS = 1.55
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(s * HS, s * HS); c.translate(2, 146)
    if g is not None:
        g.save(); g.translate(x, y); g.rotate(rot); g.scale(s * HS, s * HS); g.translate(2, 146)
    _hat_shape(c, g, hl)
    c.restore()
    if g is not None: g.restore()

# ---------------------------------------------------------------- body
def skeleton(P):
    sq = P['squash']
    hip = np.array(P['hip'], float); hip[1] *= sq
    neck = hip + np.array([P['lean'], -P['neck_h'] * sq])
    mid = (hip + neck) / 2 + np.array([P['bend'], 0])
    shL = neck + np.array([-30, 40]); shR = neck + np.array([30, 40])
    return hip, neck, mid, shL, shR

def draw_leg(c, P, hip, foot, bend, side):
    hp = hip + np.array([side * 26, 10])
    f = np.array(foot, float)
    m = (hp + f) / 2 + np.array([bend * 90 + side * 10, 0])
    C = catmull([hp, m, f + np.array([0, -30]), f], 40)
    w = taper(len(C), 96, 30, wmid=None, p=0.9)
    poly(c, ribbon_poly(C, w), PAL['robe'])
    Cs = C + normals(C) * (w[:, None] * 0.28 * side)
    poly(c, ribbon_poly(Cs, w * 0.3), PAL['robe_dk'])
    d = 1 if side > 0 else -1
    sl = catmull([f + [-26 * d, -14], f + [10 * d, 2], f + [54 * d, -4], f + [72 * d, -30], f + [58 * d, -42]], 24)
    fill_ribbon(c, sl, taper(len(sl), 34, 6), PAL['gold'], cap0=True)

def elbow3(P, side, sh, T):
    """the elbow: the rubber-hose 2D solve (elbow sign), or -- when a pole is given -- a true 3D two-bone solve with
    the wrist at its depth, seen in projection (the forearm foreshortens as the hand comes at us).
    Returns (elbow 2D local, elbow depth in local units or None)."""
    k = 'L' if side < 0 else 'R'
    E = ik(sh, T, 190, 200, P['elb' + k])
    pole = P.get('pole' + k)
    pw = P.get('polew' + k, 1.0) if pole is not None else 0.0
    if pw <= 0:
        return E, None
    wz = P.get('z' + k, 0.0)
    S3 = np.r_[sh, 0.0]; T3 = np.r_[T, wz]
    d = T3 - S3; L = float(np.linalg.norm(d)) + 1e-9; u = d / L
    l1, l2 = 190.0, 200.0
    if L >= l1 + l2:
        E3 = S3 + d * (l1 / (l1 + l2))
    else:
        a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
        h = math.sqrt(max(l1 * l1 - a * a, 0.0))
        pv = np.asarray(pole, float); pv = pv - (pv @ u) * u
        pv = pv / (np.linalg.norm(pv) + 1e-9)
        E3 = S3 + u * a + pv * h
    zlin = wz * l1 / (l1 + l2)
    return E * (1 - pw) + E3[:2] * pw, zlin * (1 - pw) + float(E3[2]) * pw

def arm_depth(P, side, C, E=None):
    """local depth along the arm curve C (shoulder -> wrist): 0 at the shoulder, the wrist's depth at the wrist; with a
    3D elbow, through the elbow's depth"""
    k = 'L' if side < 0 else 'R'
    wz = P.get('z' + k, 0.0)
    seg_ = np.linalg.norm(np.diff(C, axis=0), axis=1); acc = np.r_[0.0, np.cumsum(seg_)]; fr = acc / (acc[-1] + 1e-9)
    hip, neck, mid, shL, shR = skeleton(P)
    sh = shL if side < 0 else shR
    T = np.array(P['arm' + k], float) + neck
    E2, zE = elbow3(P, side, sh, T)
    if zE is None:
        return wz * fr
    if E is None: E = E2
    ke = int(np.argmin(np.sum((C - E) ** 2, axis=1)))
    fe = float(np.clip(fr[ke], 0.05, 0.95))
    return np.where(fr <= fe, zE * fr / fe, zE + (wz - zE) * (fr - fe) / (1 - fe))

def arm_geom(P, side):
    hip, neck, mid, shL, shR = skeleton(P)
    sh = shL if side < 0 else shR
    k = 'L' if side < 0 else 'R'
    T = np.array(P['arm' + k], float) + neck
    E, _ = elbow3(P, side, sh, T)
    rc = P.get('reach' + k, 0.0)
    if rc > 0:
        E = E * (1 - rc) + (sh + (T - sh) * 0.5) * rc
    C = catmull([sh, E, T], 48)
    hand_ang = math.atan2(T[1] - C[-4][1], T[0] - C[-4][0]) + P['hand' + k] + P.get('hand_dyn' + k, 0.0)
    return sh, E, T, C, hand_ang

def local_up(P):
    """world 'up' (screen -y) expressed in the character's local drawing frame"""
    r = P['rot']
    v = np.array([math.sin(r), -math.cos(r)])
    return np.array([v[0] * P['face'], v[1]])

def _nearest(C, p):
    return int(np.argmin(np.sum((C - p) ** 2, axis=1)))

def cuff_index(P, side, C, E, T):
    """where the sleeve ends along the arm curve. The bare stretch of forearm keeps a constant length, so a
    rubber-hose stretch stretches the sleeve, not the wrist; gravity slides the cuff back on a raised forearm and
    over a lowered one."""
    k = 'L' if side < 0 else 'R'
    n_ = len(C)
    ke = _nearest(C, E)
    fd = T - E; fd = fd / (np.linalg.norm(fd) + 1e-9)
    slide = float(fd @ (-local_up(P)))
    seg_ = np.linalg.norm(np.diff(C[ke:], axis=0), axis=1)
    if len(seg_) < 4:
        return ke, int(clamp(ke + 1, 0, n_ - 2))
    acc = np.concatenate([[0.0], np.cumsum(seg_[::-1])])        # arc length measured back from the wrist
    tot = float(acc[-1])
    bare = P.get('bare' + k, 118.0) * (1.0 - 0.45 * slide) * (0.85 + 0.15 * P.get('hscale', 1.0))
    bare = clamp(bare, 0.22 * tot, 0.9 * tot)
    j = int(np.searchsorted(acc, bare))                         # segments back from the wrist
    kc = int(clamp(n_ - 1 - j, ke + 1, n_ - 6))
    return ke, kc

SLV_SAG, SLV_BELL = 30.0, 14.0

def sleeve_geom(P, side):
    """a wizard sleeve: tapered along the arm to a cuff past the elbow; the lower edge sags under gravity
    into a pointed tail that trails on a spring; the hem is the opening the forearm slides out of.
    The tube is a union of round segments, so a sharp elbow never folds the outline over itself."""
    sh, E, T, C, ha = arm_geom(P, side)
    k = 'L' if side < 0 else 'R'
    n_ = len(C)
    ke, kc = cuff_index(P, side, C, E, T)
    down = -local_up(P)
    sp = C[:kc + 1]
    N = normals(sp)
    u = np.linspace(0, 1, len(sp))
    dn = np.clip((N @ down) * 2.5, -1, 1)
    sgn = np.where(dn >= 0, 1.0, -1.0)
    lag = np.array(P['sleeve_lag'], float) + np.array(P.get('sleeve_dyn' + k, (0.0, 0.0)), float)
    dr = P.get('drape' + k, P.get('drape', 1.0))
    D = SLV_SAG * dr
    w_top = 21 + 6 * u
    w_bot = 23 + SLV_BELL * u ** 2.2
    a = np.abs(dn)[:, None]
    nu = -N * sgn[:, None]
    top = sp + nu * w_top[:, None]
    bot = sp - nu * w_bot[:, None] + (down[None, :] * D * a + lag[None, :]) * (u ** 2)[:, None]
    cen = (top + bot) / 2
    rad = np.linalg.norm(top - bot, axis=1) / 2
    t = C[kc] - C[kc - 2]; t = t / (np.linalg.norm(t) + 1e-9)
    Pt, Pb = top[-1], bot[-1]
    Lt = 92.0 * dr
    tip = Pb + down * Lt * (0.35 + 0.65 * float(a[-1, 0])) + lag * 1.35 + t * 8
    hem = catmull([Pt, (Pt + tip) / 2 + t * 16 + lag * 0.4, tip], 22)
    back = catmull([tip, (Pb + tip) / 2 - t * 6 + lag * 0.2, Pb], 12)
    tail = np.vstack([hem, back[1:], [cen[-1]]])
    return dict(sp=sp, top=top, bot=bot, cen=cen, rad=rad, hem=hem, back=back, tip=tip, Pt=Pt, Pb=Pb, tail=tail,
                t=t, kc=kc, ke=ke, C=C, T=T, ha=ha, down=down, nu=nu, w_bot=w_bot)

def arm_axis(P, side):
    """the drawn arm -- the sleeve's tube from the shoulder to the cuff, then the bare forearm to the wrist -- as a
    centreline (local 2D), its half-widths and its local depth (the wrist's depth ramped in along the arm)"""
    S = sleeve_geom(P, side)
    C, ke, kc = S['C'], S['ke'], S['kc']
    zz = arm_depth(P, side, C)
    hsc = hand_scale(P, side)
    j0 = max(ke - 1, 0)
    wfa = taper(len(C) - j0, 38 * (0.6 + 0.4 * hsc), 26.5 * hsc, p=0.75) * 0.5
    pts = np.vstack([S['cen'][:kc + 1], C[kc + 1:]])
    hw = np.r_[S['rad'][:kc + 1], wfa[kc + 1 - j0:]]
    return pts, hw, zz, kc, S

def _tube_path(c, cen, rad):
    c.new_path()
    for j in range(len(cen) - 1):
        HD._capsule(c, cen[j], cen[j + 1], rad[j] * 2, rad[j + 1] * 2)

def _polyline(c, Pts):
    c.new_path(); c.move_to(*Pts[0])
    for q in Pts[1:]: c.line_to(*q)

def draw_sleeve(c, P, side, S=None):
    S = S or sleeve_geom(P, side)
    cen, rad = S['cen'], S['rad']
    # the hanging tail behind the tube
    poly(c, S['tail'], PAL['robe'])
    c.save(); poly(c, S['tail']); c.clip()
    _polyline(c, S['back']); c.set_source_rgba(*PAL['robe_dk']); c.set_line_width(34); c.set_line_join(1); c.stroke()
    c.restore()
    # the tube
    _tube_path(c, cen, rad)
    c.set_source_rgba(*PAL['robe']); c.fill()
    c.save(); _tube_path(c, cen, rad); c.clip()
    _polyline(c, S['bot']); c.set_source_rgba(*PAL['robe_dk']); c.set_line_width(float(np.mean(S['w_bot'])) * 0.9)
    c.set_line_join(1); c.set_line_cap(1); c.stroke()
    crease = S['sp'] * 0.45 + S['top'] * 0.55
    m = len(crease) // 5
    _polyline(c, crease[m:]); c.set_source_rgba(*PAL['robe_lt']); c.set_line_width(4.5); c.stroke()
    c.restore(); c.set_line_cap(0)
    # the inside of the opening (lining) and the gold hem
    hem = S['hem']
    nh = normals(hem)
    toward = (S['sp'][-6] - hem[len(hem) // 2])
    s_ = 1.0 if (nh[len(hem) // 2] @ toward) > 0 else -1.0
    wl = 13 * np.sin(np.linspace(0, math.pi, len(hem))) ** 0.7
    lin = np.vstack([hem, (hem + nh * s_ * wl[:, None])[::-1]])
    poly(c, lin, PAL['lining'])
    fill_ribbon(c, hem, np.full(len(hem), 5.5), PAL['gold'])
    return S

def draw_forearm(c, P, side, S=None, lw=1.6):
    S = S or sleeve_geom(P, side)
    C, ke, T = S['C'], S['ke'], S['T']
    fa = C[max(ke - 1, 0):]
    if len(fa) < 3: return
    hsc = hand_scale(P, side)
    w = taper(len(fa), 38 * (0.6 + 0.4 * hsc), 26.5 * hsc, p=0.75)
    pp = ribbon_poly(fa, w)
    poly(c, pp, PAL['skin'])
    c.set_source_rgba(*HD.LINE_C); c.set_line_width(lw); c.set_line_join(1)
    c.move_to(*pp[0])
    for q in pp[1:]: c.line_to(*q)
    c.close_path(); c.stroke()
    nn = normals(fa)
    dn = 1.0 if (nn[len(fa) // 2] @ S['down']) > 0 else -1.0
    Cs = fa + nn * (w[:, None] * 0.3 * dn)
    poly(c, ribbon_poly(Cs, w * 0.32), PAL['skin_dk'])

def hand_geom_local(P, side):
    sh, E, T, C, ha = arm_geom(P, side)
    hs, roll, pitch = hand_state(P, side)
    k = 'L' if side < 0 else 'R'
    return HD.hand_geom(T, ha, hs, side=(1 if side > 0 else -1), roll=roll, pitch=pitch, scale=hand_scale(P, side),
                        wrist_z=P.get('z' + k, 0.0))

DEBUG_HANDS = None     # set to a list to log (side, x, y, scale) of every hand drawn, in device pixels

def draw_arm(c, g, P, sh_unused, side, glow_on=True, part='all'):
    if part is None: return None
    k = 'L' if side < 0 else 'R'
    sc = _devscale(c)
    if part in ('all', 'arm'):
        S = sleeve_geom(P, side)
        draw_forearm(c, P, side, S, lw=_lw(sc))
        draw_sleeve(c, P, side, S)
    if part in ('all', 'hand'):
        G = hand_geom_local(P, side)
        if DEBUG_HANDS is not None:
            q = c.user_to_device(float(G.palm_center[0]), float(G.palm_center[1]))
            DEBUG_HANDS.append((side, q[0], q[1], sc * hand_scale(P, side)))
        HD.draw_hand3d(c, g, G, lw=_lw(sc), glow_on=glow_on, silhouette=P.get('sil' + k, 0.0), jewel_glow=P.get('glowJ', 1.0),
                       rim=P.get('rim' + k, 0.0))
    sh, E, T, C, ha = arm_geom(P, side)
    return T, ha

def draw_hand_subset(c, g, P, side, only, glow_on=True):
    """re-draw part of one hand (e.g. the thumb in front of a held card), in screen space"""
    k = 'L' if side < 0 else 'R'
    c.save(); c.translate(P['x'], P['y']); c.rotate(P['rot']); c.scale(P['s'] * P['face'], P['s'])
    if g is not None:
        g.save(); g.translate(P['x'], P['y']); g.rotate(P['rot']); g.scale(P['s'] * P['face'], P['s'])
    G = hand_geom_local(P, side)
    HD.draw_hand3d(c, g, G, lw=_lw(_devscale(c)), glow_on=glow_on, silhouette=P.get('sil' + k, 0.0),
                   jewel_glow=P.get('glowJ', 1.0), only=only, rim=P.get('rim' + k, 0.0))
    c.restore()
    if g is not None: g.restore()

def draw_hand_grip(c, g, P, side, depth=18.0, glow_on=True, fingers=(0, 1, 2, 3, 4), mode=None):
    """re-draw, over a card held against the palm side of the hand, the parts of the hand that are on the
    viewer's side of that card.  Palm toward the viewer: the curled fingertips and thumb wrap over the card's
    face.  Back toward the viewer: the palm and finger roots sit in front of the card, the tips curl behind it.
    depth: how far the card plane sits from the palm slab (hand units, toward the palm side)."""
    if P['s'] < 0.01: return
    k = 'L' if side < 0 else 'R'
    c.save(); c.translate(P['x'], P['y']); c.rotate(P['rot']); c.scale(P['s'] * P['face'], P['s'])
    if g is not None:
        g.save(); g.translate(P['x'], P['y']); g.rotate(P['rot']); g.scale(P['s'] * P['face'], P['s'])
    G = hand_geom_local(P, side)
    m = mode or ('tips' if G.back_facing < 0 else 'palm')
    if m == 'tips':
        only = dict(fingers=set(fingers), zh_lt=-depth, palm=False, rings=True)
    else:
        only = dict(fingers=set(fingers), zh_gt=-depth, palm=True, rings=True)
    HD.draw_hand3d(c, g, G, lw=_lw(_devscale(c)), glow_on=glow_on, silhouette=P.get('sil' + k, 0.0),
                   jewel_glow=P.get('glowJ', 1.0), only=only, rim=P.get('rim' + k, 0.0))
    c.restore()
    if g is not None: g.restore()

ALONG_K = 1.45

def palm(P, side, along=48.0, across=0.0):
    """screen position of a point on the hand (along the hand from the wrist, v8 units), plus the screen angle
    of the hand's long axis."""
    sh, E, T, C, ha = arm_geom(P, side)
    hs, roll, pitch = hand_state(P, side)
    sc = hand_scale(P, side)
    R = HD._rot(ha, pitch, roll)
    q = R @ np.array([along * ALONG_K * sc / 0.86, 0.0, 0.0])
    kpers = 700.0 / max(700.0 - q[2], 60.0)
    sgn = -side
    p = T + q[:2] * kpers + across * sgn * np.array([-math.sin(ha), math.cos(ha)])
    ps = local_to_screen(P, p)
    q2 = local_to_screen(P, T + q[:2] * kpers + q[:2] / (np.linalg.norm(q[:2]) + 1e-9) * 10)
    w = local_to_screen(P, T + q[:2] * kpers)
    if np.linalg.norm(q[:2]) < 1e-3:
        q2 = local_to_screen(P, T + np.array([math.cos(ha), math.sin(ha)]) * 10); w = local_to_screen(P, T)
    return ps, math.atan2(q2[1] - w[1], q2[0] - w[0])

def hand_anchor(P, side, name='grip'):
    """screen position of a named point of the drawn hand: grip, thumb, palm, tip0..tip3, knuckle0..3"""
    G = hand_geom_local(P, side)
    if name == 'grip': p = G.grip
    elif name == 'thumb': p = G.thumb_tip
    elif name == 'palm': p = G.palm_center
    elif name.startswith('tip'): p = G.tips[int(name[3:])]
    elif name.startswith('knuckle'): p = G.knuckles[int(name[7:])]
    else: p = G.wrist
    return local_to_screen(P, p)

def arm_curve_screen(P, side):
    sh, E, T, C, ha = arm_geom(P, side)
    return np.array([local_to_screen(P, p) for p in C])

def head_point(P, pt):
    """head-local point (as in HEAD_PTS) -> screen"""
    hip, neck, mid, shL, shR = skeleton(P)
    hx, hy, ha = head_xform(P, neck)
    HS = 1.55
    hq = P.get('hsq', 0.0)
    sy_, sx_ = HS * (1 + hq), HS / math.sqrt(max(1 + hq, 0.2))
    ca, sa = math.cos(ha), math.sin(ha)
    px, py = pt[0] * sx_, pt[1] * sy_
    lx = hx + (px * ca - py * sa)
    ly = hy + (px * sa + py * ca)
    return local_to_screen(P, (lx, ly))

def hand_world(P, side):
    hip, neck, mid, shL, shR = skeleton(P)
    key_ = 'armL' if side < 0 else 'armR'
    T = np.array(P[key_], float) + neck
    return local_to_screen(P, T)

def local_to_screen(P, pt):
    x, y, s, f, r = P['x'], P['y'], P['s'], P['face'], P['rot']
    px, py = pt[0] * s * f, pt[1] * s
    cr, sr = math.cos(r), math.sin(r)
    return np.array([x + px * cr - py * sr, y + px * sr + py * cr])

def screen_to_local(P, pt):
    x, y, s, f, r = P['x'], P['y'], P['s'], P['face'], P['rot']
    dx, dy = pt[0] - x, pt[1] - y
    cr, sr = math.cos(-r), math.sin(-r)
    px, py = dx * cr - dy * sr, dx * sr + dy * cr
    return np.array([px / (s * f), py / s])

def arm_target_for_screen(P, side, pt):
    """compute armL/armR value so the wrist lands at screen point pt"""
    hip, neck, mid, shL, shR = skeleton(P)
    return tuple(screen_to_local(P, pt) - neck)

def draw_conjurer(c, g, P, glow_on=True, skip_hands=False, skip_arms=()):
    if P['s'] < 0.01: return
    c.save(); c.translate(P['x'], P['y']); c.rotate(P['rot']); c.scale(P['s'] * P['face'], P['s'])
    if g is not None:
        g.save(); g.translate(P['x'], P['y']); g.rotate(P['rot']); g.scale(P['s'] * P['face'], P['s'])
    hip, neck, mid, shL, shR = skeleton(P)
    sw = P['sleeve_lag'][0] * 0.4
    fL = np.array(P['footL'], float); fR = np.array(P['footR'], float)
    knee_y = hip[1] * 0.28
    coat = catmull([hip + [-60, 0], hip + [-75, 120], np.array([min(fL[0], fR[0]) - 40 + sw, knee_y + 40]),
                    np.array([(fL[0] + fR[0]) / 2 + sw * 1.4, knee_y + 70]),
                    np.array([max(fL[0], fR[0]) + 40 + sw, knee_y + 40]), hip + [75, 120], hip + [60, 0]], 60)
    poly(c, coat, PAL['lining'])
    draw_leg(c, P, hip, P['footL'], P['legbendL'], -1)
    oL, oR = P.get('orderL', 0), P.get('orderR', 1)
    # skip_hands: True (both), False, or the sides whose hands are drawn elsewhere (the z-buffer)
    if skip_hands is True: skip_hands = (-1, 1)
    elif not skip_hands: skip_hands = ()
    paL = 'arm' if -1 in skip_hands else 'all'
    paR = 'arm' if 1 in skip_hands else 'all'
    if skip_arms is True: skip_arms = (-1, 1)
    if -1 in skip_arms: paL = None
    if 1 in skip_arms: paR = None
    if oL <= 0:
        draw_arm(c, g, P, shL, -1, glow_on, part=paL)
    if P.get('sash') is not None and len(P['sash']) > 2:
        L = np.array([screen_to_local(P, q) for q in P['sash']])
        C = catmull([tuple(q) for q in L], 60)
        w = taper(len(C), 58, 14, p=0.7)
        poly(c, ribbon_poly(C, w), PAL['gold_dk'])
        poly(c, ribbon_poly(C + normals(C) * 5, w * 0.7), PAL['gold'])
        tip = C[-1]; d = C[-1] - C[-3]; d /= (np.linalg.norm(d) + 1e-9)
        for k in (-1, 0, 1):
            nrm = np.array([-d[1], d[0]])
            stroke_path(c, [tip, tip + d * 26 + nrm * k * 9], PAL['star'], 4)
    C = catmull([hip + [0, 20], mid, neck + [0, 10]], 40)
    w = taper(len(C), 120, 70, p=0.8)
    poly(c, ribbon_poly(C, w), PAL['robe'])
    Cs = C + normals(C) * (w[:, None] * -0.3)
    poly(c, ribbon_poly(Cs, w * 0.3), PAL['robe_dk'])
    v = catmull([neck + [-30, 0], neck + [0, 70], neck + [30, 0]], 12)
    poly(c, np.vstack([v, [neck + [0, -10]]]), PAL['lining'])
    nk = catmull([neck + [0, 20], neck + [4, -30]], 6)
    fill_ribbon(c, nk, np.full(len(nk), 44.0), PAL['skin_dk'])
    draw_leg(c, P, hip, P['footR'], P['legbendR'], 1)
    sash = catmull([hip + [-80, 2], hip + [0, -14], hip + [80, 2]], 16)
    fill_ribbon(c, sash, np.full(len(sash), 30.0), PAL['gold'])
    if oR <= 0:
        draw_arm(c, g, P, shR, 1, glow_on, part=paR)
    if 0 < oL < 1:
        draw_arm(c, g, P, shL, -1, glow_on, part=paL)
    if 0 < oR < 1:
        draw_arm(c, g, P, shR, 1, glow_on, part=paR)
    draw_head(c, g, P, neck)
    if oL >= 1:
        draw_arm(c, g, P, shL, -1, glow_on, part=paL)
    if oR >= 1:
        draw_arm(c, g, P, shR, 1, glow_on, part=paR)
    c.restore()
    if g is not None: g.restore()

def draw_hands_only(c, g, P, sides=(-1, 1), glow_on=True):
    """re-draw just the hands on top (for hands that pass in front of props)"""
    if P['s'] < 0.01: return
    c.save(); c.translate(P['x'], P['y']); c.rotate(P['rot']); c.scale(P['s'] * P['face'], P['s'])
    if g is not None:
        g.save(); g.translate(P['x'], P['y']); g.rotate(P['rot']); g.scale(P['s'] * P['face'], P['s'])
    for sd in sides:
        draw_arm(c, g, P, None, sd, glow_on, part='hand')
    c.restore()
    if g is not None: g.restore()
