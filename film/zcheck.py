"""zcheck.py -- automated 3D collision / occlusion check of hands (and forearms) against every card  (v11)

For every frame, every ZGroup the shot builds is inspected (shots attach them as R['zg']):
  * penetration: each card is sampled densely (13 x 17 points over its face); the points are taken into each hand's
    own 3D space (the drawing's perspective undone) and measured against every finger / thumb phalanx (tapered
    capsules), the palm slab (outline, thickness, cup and thenar bulge) and the forearm (capsule from elbow to
    wrist).  Penetration depth is reported in screen pixels at the shot's camera zoom.
  * occlusion consistency: cards drawn by the painter outside the depth buffer must agree with the depth order --
    'back' cards (drawn behind the body) must lie behind every hand part they overlap on screen; depth-buffer
    cards must lie in front of hands and forearms that are drawn by the painter.

python3 zcheck.py T0 T1 [step]  -> prints per-frame maxima and a summary; exit code 1 if anything exceeds TOL.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import hand as HD
import grip as GR
import conjurer as CJ
import zbuf as ZB

TOL = 0.75          # screen px of allowed penetration (sub-pixel)

def card_points(cd, nu=13, nv=17):
    Hm = ZB.homography(cd['C2'])
    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    uu = uu.ravel(); vv = vv.ravel()
    q = np.stack([uu, vv, np.ones_like(uu)], 0)
    p = Hm @ q
    xy = (p[:2] / p[2]).T
    Z = cd['Z']
    z = (1 - uu) * (1 - vv) * Z[0] + uu * (1 - vv) * Z[1] + uu * vv * Z[2] + (1 - uu) * vv * Z[3]
    return xy, z

def forearm_caps(P, side):
    """forearm as local-3D capsules (x, y local; z local depth), radius in local units"""
    sh, E, T, C, ha = CJ.arm_geom(P, side)
    ke, kc = CJ.cuff_index(P, side, C, E, T)
    k_ = 'L' if side < 0 else 'R'
    wz = P.get('z' + k_, 0.0)
    fa = C[max(ke - 1, 0):]
    n = len(fa)
    hsc = CJ.hand_scale(P, side)
    w = CJ.taper(n, 38 * (0.6 + 0.4 * hsc), 26.5 * hsc, p=0.75) * 0.5
    zz = CJ.arm_depth(P, side, C)[max(ke - 1, 0):]
    out = []
    for j in range(n - 1):
        a = np.r_[fa[j], zz[j]]; b = np.r_[fa[j + 1], zz[j + 1]]
        out.append((a, b, w[j], w[j + 1]))
    return out

def sleeve_caps(P, side):
    """the sleeve's tube (shoulder to cuff) as local-3D capsules"""
    pts, hw, z, kc, S = CJ.arm_axis(P, side)
    out = []
    for j in range(kc):
        out.append((np.r_[pts[j], z[j]], np.r_[pts[j + 1], z[j + 1]], hw[j], hw[j + 1]))
    return out

def arm_front(P, side, loc):
    """(covered, front-surface depth, back-surface depth) of the drawn arm (sleeve + forearm) at local 2D points"""
    pts, hw, z, kc, S = CJ.arm_axis(P, side)
    A = pts[:-1]; B = pts[1:]
    AB = B - A; L2 = (AB * AB).sum(-1) + 1e-9
    t = np.clip(((loc[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None], 0, 1)
    Qp = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(loc[:, None, :] - Qp, axis=-1)
    j = np.argmin(d, axis=1); r = np.arange(len(loc))
    tj = t[r, j]; dj = d[r, j]
    w = hw[j] + (hw[j + 1] - hw[j]) * tj
    za = z[j] + (z[j + 1] - z[j]) * tj
    h = np.sqrt(np.clip(w * w - dj * dj, 0, None))
    return dj < w, za + h, za - h

def _cap_pen(pts, caps):
    A = np.array([c[0] for c in caps]); B = np.array([c[1] for c in caps])
    ra = np.array([c[2] for c in caps]); rb = np.array([c[3] for c in caps])
    AB = B - A; L2 = (AB * AB).sum(-1) + 1e-12
    AP = pts[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(-1) / L2[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(pts[:, None, :] - Q, axis=-1)
    return (ra[None] + (rb - ra)[None] * t) - d

def hand_depth_2d(P, G, xy_local):
    """(zmin, zmax, covered) of the drawn hand at local 2D points: depth range of the parts whose footprint covers
    the point (local depth units incl. wrist_z)"""
    n = len(xy_local)
    zmax = np.full(n, -np.inf); zmin = np.full(n, np.inf)
    for s in G.segs3:
        p0, p1 = np.asarray(s['p0'], float), np.asarray(s['p1'], float)
        d = p1 - p0; L2 = d @ d + 1e-9
        t = np.clip(((xy_local - p0) @ d) / L2, 0, 1)
        q = p0 + t[:, None] * d
        dist = np.linalg.norm(xy_local - q, axis=1)
        w = (s['w0'] + (s['w1'] - s['w0']) * t) * 0.5
        cov = dist < w
        if not cov.any(): continue
        zc = s['a3'][2] + (s['b3'][2] - s['a3'][2]) * t + G.wrist_z
        r = s['r3a'] + (s['r3b'] - s['r3a']) * t
        h = r * np.sqrt(np.clip(1 - (dist / np.maximum(w, 1e-6)) ** 2, 0, 1))
        zmax = np.where(cov, np.maximum(zmax, zc + h), zmax)
        zmin = np.where(cov, np.minimum(zmin, zc - h), zmin)
    hull = G.palm_hull
    inside = GR._in_poly(xy_local[:, 0], xy_local[:, 1], hull)
    if inside.any():
        P2, P3 = G.palm2, G.palm3
        idx_b = list(range(0, 22, 2)); idx_p = list(range(1, 22, 2)) + [22, 23, 24]
        pb = HD._plane_fit(P2[idx_b], P3[idx_b, 2]); pp = HD._plane_fit(P2[idx_p], P3[idx_p, 2])
        zb = xy_local @ pb[:2] + pb[2] + G.wrist_z; zp = xy_local @ pp[:2] + pp[2] + G.wrist_z
        zmax = np.where(inside, np.maximum(zmax, np.maximum(zb, zp)), zmax)
        zmin = np.where(inside, np.minimum(zmin, np.minimum(zb, zp)), zmin)
    return zmin, zmax, np.isfinite(zmax)

def screen_to_local_v(P, xy):
    x0, y0, s, f, r = P['x'], P['y'], P['s'], P['face'], P['rot']
    dx, dy = xy[:, 0] - x0, xy[:, 1] - y0
    cr, sr = math.cos(-r), math.sin(-r)
    return np.stack([(dx * cr - dy * sr) / (s * f), (dx * sr + dy * cr) / s], -1)

class Body:
    """one hand + its arm, prepared for repeated exact penetration queries (the checker's own measure)"""
    def __init__(self, P, side, zoom=1.0, arm=True):
        self.P, self.side, self.zoom = P, side, zoom
        self.G = ZB.hand_geom(P, side)
        c = GR.capsules(self.G)
        self.caps = [(q[0], q[1], q[2], q[3]) for q in c]
        self.u2px = self.G.scale * P['s'] * zoom
        self.fac = forearm_caps(P, side) if arm else []
        self.slc = sleeve_caps(P, side) if arm else []
        # a generous screen box (hand + arm) for a quick reject
        hxy, hz = ZB.hand_to_world(P, self.G, np.array([q[0] for q in c] + [q[1] for q in c]))
        self.hcw = np.r_[np.asarray(hxy).mean(0), float(np.mean(hz))]
        pts = [np.asarray(hxy)]
        if arm:
            ap, hw, z, kc, S = CJ.arm_axis(P, side)
            pts.append(np.array([CJ.local_to_screen(P, q) for q in ap]))
        A = np.vstack(pts)
        pad = 90.0 * P['s'] * max(1.0, CJ.hand_scale(P, side))
        self.box = (A.min(0) - pad, A.max(0) + pad)

    def pen(self, C2, Z):
        """max penetration (screen px) of the quad into this hand (fingers, thumb, palm), forearm and sleeve"""
        C2 = np.asarray(C2, float)
        if (C2[:, 0].max() < self.box[0][0] or C2[:, 0].min() > self.box[1][0] or
                C2[:, 1].max() < self.box[0][1] or C2[:, 1].min() > self.box[1][1]):
            return -1e9
        xy, z = card_points(dict(C2=C2, Z=np.asarray(Z, float)))
        P, G = self.P, self.G
        hs = ZB.hand3_to_handspace(G, ZB.world_to_hand3(P, G, xy, z))
        best = float(_cap_pen(hs, self.caps).max()) * self.u2px
        pd = GR.palm_depth(hs, G.cup)
        if np.isfinite(pd).any():
            best = max(best, float(np.nanmax(np.where(np.isfinite(pd), pd, -1e9))) * self.u2px)
        if self.fac or self.slc:
            p3 = np.c_[screen_to_local_v(P, xy), z / P['s']]
            if self.fac: best = max(best, float(_cap_pen(p3, self.fac).max()) * P['s'] * self.zoom)
            if self.slc: best = max(best, float(_cap_pen(p3, self.slc).max()) * P['s'] * self.zoom)
        return best

def bodies_pen(bodies, Q):
    return max([b.pen(Q[:, :2], Q[:, 2]) for b in bodies] or [-1e9])

def resolve(bodies, ps, tol=0.3, margin=0.8, dirs=(), smax=120.0):
    """the least shift (over a few candidate directions) that takes the card pose clear of every hand and arm by
    `margin` screen px, by the checker's own exact measure; poses already clear are returned untouched"""
    Q = ps['Q']
    p0 = bodies_pen(bodies, Q)
    if p0 <= tol: return ps
    C = Q.mean(0)
    n = np.cross(Q[1] - Q[0], Q[3] - Q[0]); n = n / (np.linalg.norm(n) + 1e-9)
    e1 = Q[1] - Q[0]; e1 = e1 / (np.linalg.norm(e1) + 1e-9)
    e2 = Q[3] - Q[0]; e2 = e2 / (np.linalg.norm(e2) + 1e-9)
    cand = [np.asarray(d, float) for d in dirs]
    for b in bodies:
        d = C - b.hcw
        if np.linalg.norm(d) > 1e-6: cand.append(d)
        dp = d - n * (d @ n)
        if np.linalg.norm(dp) > 1e-6: cand.append(dp)
    cand += [n, -n, np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), e1, -e1, e2, -e2, np.array([0, -1.0, 0])]
    best = None
    for d in cand:
        d = d / (np.linalg.norm(d) + 1e-12)
        hi = smax if best is None else best[0]
        if bodies_pen(bodies, Q + d * hi) > -margin: continue
        lo = 0.0
        for _ in range(12):
            mid = (lo + hi) / 2
            if bodies_pen(bodies, Q + d * mid) > -margin: lo = mid
            else: hi = mid
        if best is None or hi < best[0]: best = (hi, d)
    if best is None: return ps
    return dict(Q=Q + best[1] * best[0])

def check_group(Z, zoom=1.0):
    """returns list of issues: dict(kind, card, hand, value_px, part)"""
    issues = []
    hands = [(hd['P'], hd['side'], 'z') for hd in Z.hands]
    for b in Z.bodies:
        for s in b['hands']:
            hands.append((b['P'], s, 'body'))
    hands = [(P_, s_, l_, (l_ == 'z' and any(hd['P'] is P_ and hd['side'] == s_ and hd['kw'].get('arm') for hd in Z.hands)))
             for (P_, s_, l_) in hands]
    for (P, side, layer, arm_z) in hands:
        G = ZB.hand_geom(P, side)
        caps = GR.capsules(G)
        u2px = G.scale * P['s'] * zoom          # hand units -> screen px
        fac = forearm_caps(P, side)
        slc = sleeve_caps(P, side)
        for cd in Z.cards:
            xy, z = card_points(cd)
            rel = ZB.world_to_hand3(P, G, xy, z)
            hs = ZB.hand3_to_handspace(G, rel)
            cdp = _cap_pen(hs, [(c[0], c[1], c[2], c[3]) for c in caps])
            j = np.unravel_index(int(np.argmax(cdp)), cdp.shape)
            pen = float(cdp[j]); part = ('finger' if caps[j[1]][4] < 4 else 'thumb') + f'{caps[j[1]][4]}.{caps[j[1]][5]}'
            pd = GR.palm_depth(hs, G.cup)
            if np.isfinite(pd).any():
                k = int(np.argmax(np.where(np.isfinite(pd), pd, -1e9)))
                if pd[k] > pen: pen, part = float(pd[k]), 'palm'
            if pen * u2px > TOL:
                issues.append(dict(kind='pen', card=cd['label'], side=side, px=pen * u2px, part=part))
            # forearm (local 3D, no perspective)
            loc = np.array([CJ.screen_to_local(P, q) for q in xy])
            p3 = np.c_[loc, z / P['s']]
            fp = _cap_pen(p3, fac)
            fpen = float(fp.max()) * P['s'] * zoom
            if fpen > TOL:
                issues.append(dict(kind='pen', card=cd['label'], side=side, px=fpen, part='forearm'))
            if slc:
                spen = float(_cap_pen(p3, slc).max()) * P['s'] * zoom
                if spen > TOL:
                    issues.append(dict(kind='pen', card=cd['label'], side=side, px=spen, part='sleeve'))
            # the drawn arm against the draw order: cards behind the body are covered by the arm (must be behind its
            # surface); cards drawn after a painter-drawn arm must be in front of it (a z-buffered arm is exact)
            if cd['layer'] in ('back', 'z', 'ghost') and not (cd['layer'] == 'z' and arm_z):
                cov, fr_, bk_ = arm_front(P, side, loc)
                zl = z / P['s']
                if cov.any():
                    if cd['layer'] == 'back':
                        v = float(np.max(np.where(cov, zl - fr_, -1e9)))
                    else:
                        v = float(np.max(np.where(cov, fr_ - zl, -1e9)))
                    if v * P['s'] * zoom > TOL + 0.5:
                        issues.append(dict(kind='order-arm', card=cd['label'], side=side, px=v * P['s'] * zoom, part='arm'))
            # occlusion consistency
            need = None
            if cd['layer'] == 'back': need = 'behind'
            elif cd['layer'] == 'z' and layer == 'body': need = 'front'
            elif cd['layer'] == 'ghost': need = 'front'     # drawn over everything (the Ace): must truly be in front
            if need:
                zmin, zmax, cov = hand_depth_2d(P, G, loc)
                zl = z / P['s']
                if need == 'behind':
                    bad = cov & (zl > zmin + 0.5)
                    v = float(((zl - zmin) * bad).max()) * P['s'] * zoom if bad.any() else 0.0
                else:
                    bad = cov & (zl < zmax - 0.5)
                    v = float(((zmax - zl) * bad).max()) * P['s'] * zoom if bad.any() else 0.0
                if v > TOL:
                    issues.append(dict(kind='order-' + need, card=cd['label'], side=side, px=v, part='hand'))
    return issues

def check_time(t):
    import shots
    R = shots.frame(t)
    out = []
    cam = R.get('cam')
    zoom = float(cam[2]) if cam is not None and len(cam) > 2 else 1.0
    for Z in R.get('zg', []):
        out += check_group(Z, zoom)
    return out, len(R.get('zg', [])), sum(len(Z.cards) for Z in R.get('zg', []))

if __name__ == '__main__':
    t0, t1 = float(sys.argv[1]), float(sys.argv[2])
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    worst = 0.0; nbad = 0; nfr = 0; ncards = 0
    report = []
    for i in range(int(round(t0 * 24)), int(round(t1 * 24)), step):
        t = i / 24
        iss, ng, nc = check_time(t)
        nfr += 1; ncards += nc
        if iss:
            nbad += 1
            w = max(iss, key=lambda q: q['px'])
            worst = max(worst, w['px'])
            report.append((i, t, w, len(iss)))
            print(f'{i:5d} {t:6.3f}  {len(iss):3d} issues  worst {w["kind"]} {w["px"]:.2f}px  card {w["card"]} side {w["side"]} {w["part"]}')
    print(f'frames {nfr}  cards checked {ncards}  frames with issues {nbad}  worst {worst:.2f}px')
    sys.exit(1 if nbad else 0)
