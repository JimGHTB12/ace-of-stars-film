"""S5 28-36: THE CARD STAIRCASE.  The Ace sprints up a staircase of giant cards that flips itself into place
just ahead of its feet and crumbles away behind the Conjurer.  Thrown cards thwack into the treads; the stair loops
the loop (the camera rolls with the runners, so the whole world turns over); the Conjurer's hat falls off at the top
and drops back onto his head at the bottom; the Ace swan-dives into a giant card-back pool -> the tunnel."""
import math
import numpy as np
import torch
import shots as SH
from shots import shot, ev, conj_run
from core import *
from cards import draw_card, make_back, make_face, CW, CH
from conjurer import pose, draw_conjurer, draw_hat, head_point, palm, hand_anchor, draw_hand_grip
from act import hkey
from ace import apose, draw_ace, run_cycle
import post, bgs
import stairs3d as S3

ACE_H = 1.5      # world height of the Ace (card + legs)
CONJ_H = 3.0      # world height of the Conjurer incl. hat
ACE_PX = 202.0    # Ace pixel height at s=1
CONJ_PX = 1330.0

def ua(lt):
    if lt <= 7.15:
        return key(lt, [(0, 0.3), (1.0, 3.8, 'lin'), (4.5, 22.2, 'lin'), (4.8, 24.0, 'lin'), (6.25, 42.0, 'lin'), (7.15, 53.6, 'lin')])
    return 53.6

def gap(lt):
    return key(lt, [(0, 6.5), (1.0, 4.2, 'out'), (3.4, 3.1), (4.8, 3.6), (6.25, 3.4), (7.15, 3.0)])

def uc(lt):
    if lt <= 7.55:
        return ua(min(lt, 7.15)) - gap(lt) + (max(0, lt - 7.15) * 12.0)
    return ua(7.15) - gap(7.15) + 0.4 * 12.0

def lead(lt):
    return key(lt, [(0, 2.6), (3.6, 3.6), (4.35, 20.0, 'io'), (5.2, 34.0), (6.0, 48.0)])

THROWS = [1.7, 2.5, 3.3]
FLIGHT = 0.3
THR_A, THR_B = 0.26, 0.18      # backswing before the release, follow-through after it
CARD_IN_HAND = 1.45            # card scale per unit conjurer scale while it is in his fingers
HAT_OFF, HAT_ON = 5.75, 6.5
ACE_LEAP = (7.15, 7.72)
CONJ_LEAP = (7.55, 8.15)

# --- deterministic floating cards in the void around the course
_rng = np.random.default_rng(7)
FLOAT = []
for k in range(44):
    while True:
        p = np.array([_rng.uniform(-14, 52), _rng.uniform(-6, 30), _rng.uniform(4, 34)])
        if k % 3 == 0:
            p[2] = _rng.uniform(-40, -22)
        FLOAT.append((p, _rng.uniform(0, 6.28, 3), _rng.uniform(-0.6, 0.6, 3), int(_rng.integers(0, 3)), _rng.uniform(1.4, 3.2)))
        break

def rot_axis(v, axis, ang):
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))

def euler_frame(a):
    T, U = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for ax, an in ((np.array([0, 1.0, 0]), a[0]), (np.array([1.0, 0, 0]), a[1]), (np.array([0, 0, 1.0]), a[2])):
        T, U = rot_axis(T, ax, an), rot_axis(U, ax, an)
    return T, U, np.cross(T, U)

# ------------------------------------------------------------------- GPU background: sky + far checker floor
FLOOR_Y = -1.0
def stairs_bg(cam):
    xx, yy = bgs.grid(2)
    F = cam.F
    dx = (xx - W / 2) / F; dy = -(yy - H / 2) / F
    f = torch.tensor(cam.f, device=post.DEV, dtype=torch.float32)
    r = torch.tensor(cam.r, device=post.DEV, dtype=torch.float32)
    u = torch.tensor(cam.u, device=post.DEV, dtype=torch.float32)
    d = f[None, None] + r[None, None] * dx[..., None] + u[None, None] * dy[..., None]
    d = d / d.norm(dim=-1, keepdim=True)
    # sky: pale paper, faint giant op-art rings around the zenith direction, darker towards the floor
    up = d[..., 1]
    paper = bgs.col('paper'); iv = bgs.col('ivory'); ink = bgs.col('ink'); ind = bgs.col('back')
    sky = paper[None, None] * (0.92 + 0.08 * up.clamp(-1, 1)[..., None])
    ring = (torch.frac(torch.acos(up.clamp(-1, 1)) * 9.0) < 0.5).float()
    sky = sky * (1 - 0.06 * ring[..., None])
    # floor plane
    oy = float(cam.pos[1]) - FLOOR_Y
    tt = oy / (-d[..., 1]).clamp(min=1e-4)
    hit = (d[..., 1] < -1e-3).float()
    px = float(cam.pos[0]) + d[..., 0] * tt; pz = float(cam.pos[2]) + d[..., 2] * tt
    sq = 3.0
    chk = ((torch.floor(px / sq) + torch.floor(pz / sq)) % 2)
    flo = bgs.mix(iv[None, None].expand(*chk.shape, 3), ink[None, None].expand(*chk.shape, 3), chk)
    # anti-moire: fade the checker towards its mean as one pixel's footprint approaches a tile
    foot = tt / (F * 2.0) / (-d[..., 1]).clamp(min=0.03)
    con = (1 - foot / (sq * 0.35)).clamp(0, 1)
    mean = (iv + ink) * 0.5
    flo = flo * con[..., None] + mean[None, None] * (1 - con[..., None])
    fog = (1 - torch.exp(-tt / 90.0)).clamp(0, 1) * hit
    flo = bgs.mix(flo, paper[None, None].expand_as(flo), fog)
    out = bgs.mix(sky, flo, hit)
    return bgs.down(out, 2)

# ------------------------------------------------------------------- the shot
def s5_cam(lt):
    a_u = ua(lt)
    pa, Ta, Ua, ia = S3.course(a_u)
    # camera focus: box-filter the stepped tread positions into a smooth ramp (no jolt at every riser)
    f_ace = np.mean([S3.course(a_u + o_)[0] + S3.course(a_u + o_)[2] * 0.7 for o_ in np.linspace(-0.6, 0.6, 13)], axis=0)
    wl = key(lt, [(4.15, 0.0), (4.8, 1.0, 'io'), (6.25, 1.0), (6.75, 0.0, 'io')])
    wp = key(lt, [(7.0, 0.0), (7.6, 1.0, 'io')])
    focus = f_ace * (1 - wl) + S3.LOOP_CEN * wl
    focus = focus * (1 - wp) + S3.POOL * wp
    yaw = key(lt, [(0, 1.0), (1.4, 0.38, 'io'), (3.6, -0.32, 'io'), (4.6, 0.0, 'io'), (6.25, 0.0), (6.9, 0.45, 'io'), (8.0, 0.6)])
    pitch = key(lt, [(0, 0.04), (1.4, 0.2, 'io'), (3.4, 0.1, 'io'), (4.6, 0.02, 'io'), (6.25, 0.04), (6.9, 0.55, 'io'), (7.65, 1.5, 'io'), (8.0, 1.555)])
    dist = key(lt, [(0, 5.0), (1.4, 6.2, 'io'), (3.6, 6.8, 'io'), (4.5, 10.8, 'io'), (6.25, 10.8), (6.9, 7.6, 'io'), (7.6, 8.6, 'io'), (8.0, 3.2, 'inn')])
    roll = S3.loop_angle(a_u) * key(lt, [(4.6, 0.0), (4.85, 1.0, 'io')])
    if lt > 6.2:
        roll = 2 * math.pi
    return S3.orbit_cam(focus, yaw, pitch, dist, roll=roll)

@shot(28.0, 36.0)
def S5(t, lt):
    a_u = ua(lt); c_u = uc(lt)
    # ---- camera
    cam = s5_cam(lt)
    roll = 2 * math.pi if lt > 6.2 else S3.loop_angle(a_u) * key(lt, [(4.6, 0.0), (4.85, 1.0, 'io')])
    bg = stairs_bg(cam)

    items = []   # (depth, fn)
    tex_back = make_back(0)

    # ---- steps
    build = a_u + lead(lt)
    crumble = c_u - 2.6
    for i in range(S3.N):
        b = (build - i) / 1.3
        if b <= 0:
            continue
        b = clamp(b)
        C, T, U, S = S3.SC[i].copy(), S3.ST[i].copy(), S3.SU[i].copy(), S3.SS[i].copy()
        alpha = 1.0
        if b < 1:
            e = 1 - back_out(b, 1.3)
            ang = e * 1.9
            Tn, Un = rot_axis(T, S, -ang), rot_axis(U, S, -ang)
            C = C - U * (e ** 2) * 2.2 + T * e * 0.8 - Un * 0 + (T - Tn) * 0.5
            T, U = Tn, Un
            alpha = clamp(b * 4)
        d = crumble - i
        if d > 0:
            k = d / 3.0
            if k > 1.6:
                continue
            g = np.array([0, -1.0, 0])
            C = C + g * 5.0 * k * k + S * 0.6 * k * math.sin(i)
            T = rot_axis(T, S, k * (1.4 + 0.3 * math.sin(i * 2.1)))
            U = rot_axis(U, S, k * (1.4 + 0.3 * math.sin(i * 2.1)))
            T = rot_axis(T, np.array([0, 1.0, 0]), k * 0.8 * math.cos(i))
            U = rot_axis(U, np.array([0, 1.0, 0]), k * 0.8 * math.cos(i))
            alpha = clamp(1.6 - k) * 1.0
        S_ = np.cross(T, U)
        it = S3.box_items(cam, C, T, U, S_, i, alpha=alpha, tex=tex_back)
        if it is not None:
            items.append(it)

    # ---- the pool: a giant card lying flat
    pool_b = clamp((build - (S3.N + 1.0)) / 2.0)
    if pool_b > 0:
        e = 1 - back_out(pool_b, 1.2)
        Pc = S3.POOL + np.array([0, -4.0 * e * e, 0])
        Tq = rot_axis(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), e * 2.6)
        Sq = np.array([0, 0, 1.0])
        hl, hw = S3.POOL_L / 2, S3.POOL_W / 2
        quad = np.array([Pc - Tq * hl - Sq * hw, Pc - Tq * hl + Sq * hw, Pc + Tq * hl - Sq * hw, Pc + Tq * hl + Sq * hw])
        q2, qz = cam.proj(quad)
        if qz.min() > 0.05:
            ripple = seg(lt, ACE_LEAP[1], ACE_LEAP[1] + 0.6)
            def draw_pool(c, g, q2=q2, ripple=ripple, Pc=Pc):
                S3.textured_quad(c, q2[0], q2[1], q2[2], q2[3], tex_back, clamp(pool_b * 3))
                if 0 < ripple < 1:
                    for kr in range(3):
                        rr = (ripple * 1.4 - kr * 0.22)
                        if 0 < rr < 1:
                            ring = np.array([Pc + np.array([-1, 0.02, -1]) * rr * 3.2, Pc + np.array([1, 0.02, -1]) * rr * 3.2,
                                             Pc + np.array([1, 0.02, 1]) * rr * 3.2, Pc + np.array([-1, 0.02, 1]) * rr * 3.2])
                            r2, _ = cam.proj(ring)
                            c.move_to(*r2[0]);
                            for pp in r2[1:]: c.line_to(*pp)
                            c.close_path(); c.set_line_width(14 * (1 - rr)); c.set_source_rgba(*PAL['gold'][:3], 1 - rr); c.stroke()
                            g.move_to(*r2[0]);
                            for pp in r2[1:]: g.line_to(*pp)
                            g.close_path(); g.set_line_width(20 * (1 - rr)); g.set_source_rgba(*PAL['gold'][:3], 0.6 * (1 - rr)); g.stroke()
            items.append((float(qz.mean()) + 2.0, draw_pool))

    # ---- floating cards in the void (parallax + density)
    for (p, a0, w, kind, sz) in FLOAT:
        aa = a0 + w * t * 1.5
        T, U, S = euler_frame(aa)
        hl, hw = sz * 0.7 / 2, sz / 2
        quad = np.array([p - T * hl - S * hw, p - T * hl + S * hw, p + T * hl - S * hw, p + T * hl + S * hw])
        q2, qz = cam.proj(quad)
        if qz.min() < 0.5 or np.all(q2[:, 0] < -200) or np.all(q2[:, 0] > W + 200) or np.all(q2[:, 1] < -200) or np.all(q2[:, 1] > H + 200):
            continue
        tex = tex_back if kind != 1 else SH.face_for(int(abs(p[0]) * 7) % 40)
        def draw_f(c, g, q2=q2, tex=tex):
            S3.textured_quad(c, q2[0], q2[1], q2[2], q2[3], tex, 1.0)
        items.append((float(qz.mean()), draw_f))

    # ---- the Ace
    A = apose(smile=1.0, pup=(1, 0))
    hop = 0.0
    for th in THROWS:
        th_hit = th + FLIGHT
        if th_hit - 0.12 < lt < th_hit + 0.3:
            hop = max(hop, math.sin(seg(lt, th_hit - 0.12, th_hit + 0.3) * math.pi))
    run_sp = key(lt, [(0, 2.6), (1.0, 3.4), (4.5, 3.6), (4.8, 6.5), (6.25, 6.5), (7.15, 6.0)])
    if lt < ACE_LEAP[0]:
        fa, Ta_, Ua_, _ = S3.course(a_u)
        foot = fa + Ua_ * (0.9 * hop + 0.08 * abs(math.sin(lt * run_sp * math.pi)))
        sp, ang, ppu, face, za = S3.sprite_basis(cam, foot, Ua_, Ta_)
        A.update({k_: v for k_, v in run_cycle(lt, run_sp, dir=face).items() if k_ in ('legL', 'legR', 'armL', 'armR')})
        if hop > 0.05:
            A.update(legL=(-40 * face, 85), legR=(40 * face, 80), armL=(-120, -70), armR=(120, -70), mopen=0.6, brow=1.0)
        if 4.8 < lt < 6.25:
            A['mopen'] = 0.8; A['brow'] = 0.8; A['pup'] = (face * 0.3, -0.6)
        if 0.3 < lt < 1.0 or 2.9 < lt < 3.2:
            A['pup'] = (-face, 0); A['smile'] = 1.0   # looks back, cheeky
        lean = 0.14 * face
    else:
        k = seg(lt, *ACE_LEAP)
        p0 = S3.course(ua(ACE_LEAP[0]))[0]
        foot = p0 * (1 - ease_in(k, 1.4)) + (S3.POOL + np.array([0, 0.0, 0])) * ease_in(k, 1.4) + np.array([0, 3.2 * math.sin(k * math.pi * 0.8), 0])
        sp, ang, ppu, face, za = S3.sprite_basis(cam, foot, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
        A.update(legL=(-25, 130), legR=(25, 130), armL=(-60, -150), armR=(60, -150), mopen=0.7, smile=1.0, brow=0.6, pup=(0, 1))
        lean = -k * math.pi * 1.0 * face
    s_ace = ppu * ACE_H / ACE_PX
    if lt >= ACE_LEAP[0]:
        s_ace *= 1 - seg(lt, ACE_LEAP[1] - 0.06, ACE_LEAP[1])
    if s_ace > 0.01:
        aa = ang + lean
        hA = (CH / 2 + 62) * s_ace
        A.update(x=sp[0] + hA * math.sin(aa), y=sp[1] - hA * math.cos(aa), s=s_ace, ang=aa)
        Ad = dict(A)
        def draw_a(c, g, Ad=Ad):
            draw_ace(c, g, Ad)
        items.append((za - 0.45, draw_a))
        # speed streaks in the loop
        if 4.8 < lt < 6.3:
            def streaks(c, g, sp=sp, ang=ang, face=face, s_ace=s_ace):
                ca, sa = math.cos(ang), math.sin(ang)
                for kk in range(5):
                    off = (-30 + kk * 30) * s_ace * 2.2
                    x0 = sp[0] - face * ca * (90 * s_ace) - sa * (-80 * s_ace + off)
                    y0 = sp[1] - face * sa * (90 * s_ace) + ca * (-80 * s_ace + off)
                    ln = (140 + 60 * math.sin(lt * 40 + kk)) * s_ace * 2
                    c.move_to(x0, y0); c.line_to(x0 - face * ca * ln, y0 - face * sa * ln)
                    c.set_line_width(5 * s_ace * 2); c.set_source_rgba(*PAL['ink'][:3], 0.55); c.stroke()
            items.append((za - 0.44, streaks))

    # ---- the Conjurer
    P = pose(face=1)
    hat_off = HAT_OFF <= lt < HAT_ON
    if lt < CONJ_LEAP[0]:
        fc, Tc, Uc, _ = S3.course(c_u)
        footc = fc + Uc * 0.06 * abs(math.sin(lt * 2.2 * 2 * math.pi))
        spc, angc, ppuc, facec, zc = S3.sprite_basis(cam, footc, Uc, Tc)
        P.update(conj_run(lt, 2.2 if lt < 4.8 else 3.2, stride=150))
        P['brow'] = -0.9; P['lid'] = 0.25; P['smile'] = -0.2; P['mopen'] = 0.35; P['pup'] = (1, 0)
        for th in THROWS:
            if th - THR_A < lt < th + THR_B:
                # a card blooms in his fingers on the backswing (cocked behind the head, clear of his face), whips
                # past the ear, leaves the hand at th, and the arm follows through and drops back into the run
                kk = seg(lt, th - THR_A, th + THR_B)
                rel = THR_A / (THR_A + THR_B)
                ra = tuple(P['armR']); rh = P['hsR']
                P['armR'] = key(kk, [(0, ra), (0.32, (-235, -150), 'io'), (0.5, (-205, -235), 'io'), (rel, (150, -250), 'inn'),
                                     (rel + 0.12, (340, -120), 'out'), (0.86, (285, 20), 'io'), (1.0, ra, 'io')])
                P['hsR'] = hkey(kk, [(0, rh), (0.14, 'hold', 'io'), (rel - 0.02, 'hold'), (rel + 0.08, 'splay', 'out'), (1.0, rh, 'io')])
                P['handR'] = key(kk, [(0, P['handR']), (0.3, -0.7, 'io'), (rel - 0.04, -0.8), (rel + 0.06, 0.5, 'out'), (1.0, P['handR'], 'io')])
                P['curlR'] = 0.15 if kk > rel else 0.5
                P['mopen'] = 0.7; P['brow'] = -1.0; P['pup'] = (1, -0.2)
        if 4.8 < lt < 6.3:
            P['mopen'] = 0.9; P['brow'] = 1.0; P['lid'] = 0.0; P['eye'] = 1.25
            P['hat_lag'] = (-90, 30)
        if hat_off:
            P['hat_off'] = True; P['armL'] = (-120, -440); P['armR'] = (160, -430); P['pup'] = (0, -1); P['mopen'] = 1.0
        if HAT_ON <= lt < HAT_ON + 0.35:
            kk = seg(lt, HAT_ON, HAT_ON + 0.35)
            P['squash'] = 1 - 0.12 * math.sin(kk * math.pi); P['hat_down'] = 0.35 * math.sin(kk * math.pi)
            P['eye'] = 1.0; P['brow'] = -0.6; P['smile'] = 0.2
        if lt >= 7.12:
            # anticipation: he plants both feet on the last tread, sinks and throws his arms back -- then springs
            kk = smooth(seg(lt, 7.12, 7.3))
            for k_, v_ in (('footL', (-80, 0)), ('footR', (70, -10)), ('armL', (-250, 170)), ('armR', (-190, 230)), ('hip', (0, -400))):
                P[k_] = tuple(np.array(P[k_], float) * (1 - kk) + np.array(v_, float) * kk)
            P['legbendL'] = P['legbendL'] * (1 - kk) + 0.45 * kk; P['legbendR'] = P['legbendR'] * (1 - kk) - 0.4 * kk
            P['squash'] = 1 - 0.13 * kk; P['lean'] = P['lean'] + 45 * kk; P['bend'] = P['bend'] - 25 * kk
            P['hsL'] = P['hsR'] = 'flat'; P['curlL'] = P['curlR'] = 0.3
            P['mopen'] = 0.35 + 0.25 * kk; P['brow'] = -0.9 + 0.5 * kk; P['pup'] = (1, 0.6 * kk)
            P['hat_lag'] = (-60 * (1 - kk), 40 * kk)
        facing = facec
        anglec = angc + 0.0
    else:
        k = seg(lt, *CONJ_LEAP)
        p0 = S3.course(uc(CONJ_LEAP[0]))[0]
        footc = p0 * (1 - ease_in(k, 1.4)) + (S3.POOL + np.array([0.6, 0, 0.5])) * ease_in(k, 1.4) + np.array([0, 3.6 * math.sin(k * math.pi * 0.8), 0])
        spc, angc, ppuc, facing, zc = S3.sprite_basis(cam, footc, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
        P.update(armL=(-60, -470), armR=(60, -470), footL=(-40, 0), footR=(40, 0), mopen=0.6, brow=1.0, lid=0.0, pup=(0, 1), hat_lag=(0, 120))
        anglec = angc - k * 2.4 * facing
    s_c = ppuc * CONJ_H / CONJ_PX
    c_depth = zc - 0.45
    if lt >= 7.3:
        P_run = dict(P); f_run = facing
        cam0 = s5_cam(7.3)
        fc0_, Tc0_, Uc0_, _ = S3.course(uc(7.3))
        _, ang_run, ppu0_, _, _ = S3.sprite_basis(cam0, fc0_, Uc0_, Tc0_)
        s_run = ppu0_ * CONJ_H / CONJ_PX
        # screen-space cartoon dive: arcs head-first across frame and plunges into the star (the camera is top-down here,
        # so a world-up billboard would collapse)
        k = seg(lt, 7.3, 7.98)
        fS = S3.course(uc(7.3))[0]
        S0 = cam.proj(fS[None])[0][0]
        E0 = cam.proj(S3.POOL[None])[0][0]
        S0 = np.array([min(max(S0[0], 150.0), 1770.0), min(max(S0[1], 150.0), 1000.0)])
        C0 = (S0 + E0) / 2 + np.array([-120.0, -380.0])
        e = ease_in(k, 1.3)
        pos = (1 - e) ** 2 * S0 + 2 * (1 - e) * e * C0 + e * e * E0
        d = 2 * (1 - e) * (C0 - S0) + 2 * e * (E0 - C0)
        head = math.atan2(d[1], d[0]) + math.pi / 2
        k4 = smooth(min(1.0, k * 4))
        s_c = (s_run * (1 - k4) + 0.42 * k4) * (1 - 0.94 * ease_in(k, 1.8))
        dh = (head - ang_run + math.pi) % (2 * math.pi) - math.pi
        spc = pos; anglec = ang_run + dh * smooth(min(1.0, k * 3)); facing = 1
        P.update(armL=(-50, -480), armR=(50, -480), footL=(-30, 20), footR=(50, 0), legbendL=0.2, legbendR=-0.2,
                 mopen=0.9, brow=1.0, lid=0.0, eye=1.2, pup=(0, -1), hat_lag=(0, 140), sleeve_lag=(0, 80))
        c_depth = 0.05
        # hand-off: the crouch springs into the dive over four frames (position, size, tilt and pose all travel)
        w = smooth(seg(lt, 7.3, 7.47))
        if w < 1.0:
            for k_, v_ in P_run.items():
                d_ = P.get(k_)
                if isinstance(v_, (int, float)) and isinstance(d_, (int, float)) and not isinstance(v_, bool):
                    P[k_] = v_ * (1 - w) + d_ * w
                elif isinstance(v_, (tuple, list, np.ndarray)) and isinstance(d_, (tuple, list, np.ndarray)) and len(v_) == len(d_) \
                        and all(isinstance(q, (int, float, np.floating)) for q in v_) and all(isinstance(q, (int, float, np.floating)) for q in d_):
                    P[k_] = tuple(np.array(v_, float) * (1 - w) + np.array(d_, float) * w)
                elif w < 0.5:
                    P[k_] = v_
            P['squash'] = 0.87 * (1 - w) + 1.0 * w + 0.14 * math.sin(w * math.pi)
            if f_run != facing and w < 0.5:
                facing = f_run
    if s_c > 0.01:
        P.update(x=spc[0], y=spc[1], s=s_c, rot=anglec, face=facing)
        Pd = dict(P)
        held = None
        for n, th in enumerate(THROWS):
            if th - THR_A + 0.05 < lt < th:
                grow = smooth(seg(lt, th - THR_A + 0.05, th - THR_A + 0.12))
                pc, ah = palm(Pd, 1, along=62)
                held = (pc, ah, CARD_IN_HAND * s_c * grow, n)
        def draw_c(c, g, Pd=Pd, held=held):
            draw_conjurer(c, g, Pd)
            if held is not None:
                pc, ah, scc_, n = held
                draw_card(c, pc[0], pc[1], ang=ah + math.pi / 2, scale=scc_, flip=math.pi, idx=20 + n)
                draw_hand_grip(c, g, Pd, 1)
        items.append((c_depth, draw_c))

    # ---- the falling hat (comes off at the top of the loop, lands back on his head at the bottom)
    if hat_off:
        k = seg(lt, HAT_OFF, HAT_ON)
        fc0, Tc0, Uc0, _ = S3.course(uc(HAT_OFF))
        h0 = fc0 + Uc0 * (CONJ_H * 0.62)
        fc1, Tc1, Uc1, _ = S3.course(uc(HAT_ON))
        h1 = fc1 + Uc1 * (CONJ_H * 0.62)
        hp = h0 * (1 - ease_in(k, 2.0)) + h1 * ease_in(k, 2.0) + np.array([0, 0.6 * math.sin(k * math.pi), 0]) + np.array([0, 0, 0.5 * math.sin(k * 6)])
        hs, hz = cam.proj(hp[None]); hs = hs[0]; hz = float(hz[0])
        if hz > 0.3:
            hsz = cam.F / hz * CONJ_H / CONJ_PX
            hrot = key(k, [(0, -math.pi), (1.0, -math.pi * 2 - 0.2 * 0)]) + roll * 0 + 0.6 * math.sin(k * 9)
            def draw_h(c, g, hs=hs, hsz=hsz, hrot=hrot):
                draw_hat(c, g, hs[0], hs[1], hsz, hrot)
            items.append((hz - 0.3, draw_h))

    # ---- thrown cards: fly, then stick into the tread just ahead of the Ace
    for n, th in enumerate(THROWS):
        if lt < th:
            continue
        th_hit = th + FLIGHT
        tgt_u = ua(th_hit) + 1.3
        pt, Tt, Ut, it_ = S3.course(tgt_u)
        if lt < th_hit:
            k = seg(lt, th, th_hit)
            fc, Tc, Uc, _ = S3.course(uc(th))
            p0 = fc + Uc * (CONJ_H * 0.5) + Tc * 0.4
            p = p0 * (1 - k) + (pt + Ut * 0.25) * k + Ut * 1.2 * math.sin(k * math.pi)
            ps, pz = cam.proj(p[None]); ps = ps[0]; pz = float(pz[0])
            if pz < 0.3: continue
            scc = cam.F / pz * 0.55 / CH
            fl, an = math.pi + k * 7 * math.pi, k * 9.0
            # the first frames: it peels off his fingertips (screen-space hand-off into the world-space flight)
            hb = smooth(seg(lt, th, th + 0.1))
            if hb < 1.0 and P.get('s', 0) > 0.01:
                pc, ah = palm(P, 1, along=62)
                ps = pc * (1 - hb) + ps * hb
                scc = CARD_IN_HAND * P['s'] * (1 - hb) + scc * hb
                an = (ah + math.pi / 2) * (1 - hb) + an * hb
            def draw_t(c, g, ps=ps, scc=scc, fl=fl, an=an, n=n):
                draw_card(c, ps[0], ps[1], ang=an, scale=scc, flip=fl, idx=20 + n)
            items.append((pz - 0.4, draw_t))
        else:
            # stuck: stays with its step (vanishes when that step crumbles)
            if crumble - it_ > 0.5:
                continue
            sp_, ang_, ppu_, face_, z_ = S3.sprite_basis(cam, pt, Ut, Tt)
            scc = ppu_ * 0.55 / CH
            wob_ = 0.25 * math.exp(-(lt - th_hit) * 6) * math.sin((lt - th_hit) * 40)
            cx = sp_[0] + math.sin(ang_ + 0.35) * CH / 2 * scc * 0.8
            cy = sp_[1] - math.cos(ang_ + 0.35) * CH / 2 * scc * 0.8
            def draw_s(c, g, cx=cx, cy=cy, ang_=ang_, scc=scc, wob_=wob_, n=n):
                draw_card(c, cx, cy, ang=ang_ + 0.35 + wob_, scale=scc, flip=0.0, idx=20 + n)
            items.append((z_ - 0.4, draw_s))
            if lt - th_hit < 0.12:
                def draw_k(c, g, sp_=sp_, kk=seg(lt, th_hit, th_hit + 0.12), scc=scc):
                    star_path(g, sp_[0], sp_[1], 260 * scc * (1 - kk) + 10, 40 * scc, n=8); g.set_source_rgba(*PAL['white']); g.fill()
                items.append((z_ - 0.5, draw_k))

    items.sort(key=lambda it: -it[0])
    def draw(c, g):
        for _, fn in items:
            fn(c, g)
    look = dict(vign=0.4)
    return dict(bg=bg, draw=[draw], glow=0.7, look=look)

# ------------------------------------------------------------------- sound events for the staircase
def _events():
    out = []
    # a woody flip as each step snaps into place (when its build progress passes ~0.75)
    prev_build = None
    done = set()
    dt = 1 / 240
    lt = 0.0
    while lt < 8.0:
        b = ua(lt) + lead(lt)
        for i in range(S3.N):
            if i not in done and (b - i) / 1.3 >= 0.75:
                done.add(i)
                if lt > 0.02:
                    out.append(dict(t=28.0 + lt, type='flipwood', gain=0.5 if lt < 3.6 else 0.35, pan=-0.3 + 0.6 * ((i * 0.37) % 1.0), pitch=(i % 12) * 0.5))
        lt += dt
    # Ace footfalls: rising pitch while climbing
    lt = 0.0; last = -1
    while lt < ACE_LEAP[0]:
        u = ua(lt)
        k = int(math.floor(u * 1.0))
        if k != last and last >= 0:
            if not any(th + FLIGHT - 0.12 < lt < th + FLIGHT + 0.3 for th in THROWS):
                pitch = min(k, 24) * 1.0 if k < S3.NA else (24 + (k - S3.NA) * 0.5 if k < S3.NA + S3.NB else 30 - (k - S3.NA - S3.NB) * 0.0)
                out.append(dict(t=28.0 + lt, type='step', pitch=float(pitch % 24), gain=0.55, pan=0.15))
        last = k
        lt += dt
    # Conjurer stomps (every other step)
    lt = 0.0; last = -1
    while lt < CONJ_LEAP[0]:
        k = int(math.floor(uc(lt) / 2.0))
        if k != last and last >= 0:
            out.append(dict(t=28.0 + lt, type='stomp', gain=0.6, pan=-0.25))
        last = k
        lt += dt
    for n, th in enumerate(THROWS):
        out.append(dict(t=28.0 + th - 0.05, type='swish', gain=0.8, pan=-0.3))
        out.append(dict(t=28.0 + th + FLIGHT, type='thwack', gain=1.0, pan=0.2))
        out.append(dict(t=28.0 + th + FLIGHT - 0.1, type='boing', gain=0.45, pitch=4))
    out.append(dict(t=28.0 + 4.75, type='loop', dur=1.6, gain=1.0))
    out.append(dict(t=28.0 + 4.35, type='whoosh', dur=0.6, gain=0.7))
    out.append(dict(t=28.0 + HAT_OFF, type='hat_fall', dur=HAT_ON - HAT_OFF, gain=0.9))
    out.append(dict(t=28.0 + HAT_ON, type='pop', gain=0.9))
    out.append(dict(t=28.0 + ACE_LEAP[0], type='boing', gain=0.7, pitch=7))
    out.append(dict(t=28.0 + ACE_LEAP[0] + 0.05, type='whoosh', dur=0.55, gain=0.7))
    out.append(dict(t=28.0 + ACE_LEAP[1], type='boom', gain=0.8))
    out.append(dict(t=28.0 + ACE_LEAP[1], type='riffle', dur=0.5, gain=0.6))
    out.append(dict(t=28.0 + CONJ_LEAP[0], type='swish', gain=0.8))
    out.append(dict(t=28.0 + 7.6, type='whoosh', dur=0.5, gain=0.8))
    return out

for _e in _events():
    SH.EV.append(_e)
