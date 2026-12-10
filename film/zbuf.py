"""zbuf.py -- a per-pixel depth buffer for the Conjurer's hands and the cards they handle  (v11)

Everything that touches -- the hands and every card in front of the body -- goes into one ZGroup per frame and is
drawn together into a 2x supersampled device-space tile:

  * each hand is drawn twice: once in colour (the normal cel drawing, its own painter order between fingers) and
    once as a flat, un-antialiased part-ID map that paints exactly the same footprint.  Every part has an analytic
    depth model (finger/thumb phalanges are 3D capsules, the palm a slab, rings and jewels sit on the finger), so
    every pixel of a hand knows its depth;
  * cards are true 3D quads (four corners, each with a depth), rasterised on the GPU through their homography
    with mip-mapped, anisotropically filtered textures; every card pixel knows its depth too;
  * per pixel, the hands are slotted in among the cards by depth (near hand, far hand, and the cards in front of,
    between and behind them), so every finger is in front of exactly the cards it is in front of, and behind the
    rest; jewel glow is hidden by the cards that cover it.

The tile is box-filtered down 2x and laid on the cel frame like any other drawing.  The same ZGroup also carries the
3D data the collision checker (zcheck.py) needs: cards that are drawn elsewhere ('back' = behind the body, 'ghost' =
drawn by other code) are registered for the checker without being rasterised here.

Depth convention: 'world depth' = toward the viewer, in stage pixels (character-local units x the character scale s).
"""
import math
import numpy as np
import cairo
import torch
import torch.nn.functional as Fnn
from core import W, H, clamp
import hand as HD
import conjurer as CJ
from cards import CW, CH, make_back, make_face, DECK
import post

DEV = post.DEV
SS = 2
NEG = -1.0e6
SHADE_RGB = (0.08, 0.06, 0.12)

# ------------------------------------------------------------------ textures (GPU mip pyramids)
_TEX = {}

def _surf_t(surf):
    surf.flush()
    h, w, st = surf.get_height(), surf.get_width(), surf.get_stride()
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(h, st // 4, 4)[:, :w]
    return torch.from_numpy(a[..., [2, 1, 0, 3]].copy()).to(DEV).float().permute(2, 0, 1)[None] / 255.0

def tex_pyr(key):
    if key in _TEX: return _TEX[key]
    s = make_back(key[1]) if key[0] == 'back' else make_face(key[1], key[2])
    pyr = [_surf_t(s)]
    while min(pyr[-1].shape[-2:]) > 6:
        pyr.append(Fnn.avg_pool2d(pyr[-1], 2, ceil_mode=True))
    _TEX[key] = pyr
    return pyr

def face_key(idx):
    s, n = DECK[(idx * 7) % len(DECK)]
    return ('face', s, n)

# ------------------------------------------------------------------ geometry helpers
def homography(p):
    """3x3 matrix mapping (u, v, 1) on the unit square to the quad p[0..3] = (0,0), (1,0), (1,1), (0,1)"""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = [tuple(map(float, q)) for q in p]
    dx1, dx2, dx3 = x1 - x2, x3 - x2, x0 - x1 + x2 - x3
    dy1, dy2, dy3 = y1 - y2, y3 - y2, y0 - y1 + y2 - y3
    den = dx1 * dy2 - dx2 * dy1
    if (abs(dx3) < 1e-9 and abs(dy3) < 1e-9) or abs(den) < 1e-12:
        g = h = 0.0
    else:
        g = (dx3 * dy2 - dx2 * dy3) / den
        h = (dx1 * dy3 - dx3 * dy1) / den
    return np.array([[x1 - x0 + g * x1, x3 - x0 + h * x3, x0],
                     [y1 - y0 + g * y1, y3 - y0 + h * y3, y0],
                     [g, h, 1.0]])

def quad_point(C2, Z, u, v):
    """world point + depth of (u, v) on a quad (homography for xy, bilinear depth)"""
    Hm = homography(C2)
    q = Hm @ np.array([u, v, 1.0])
    z = (1 - u) * (1 - v) * Z[0] + u * (1 - v) * Z[1] + u * v * Z[2] + (1 - u) * v * Z[3]
    return q[:2] / q[2], z

def _mat_apply(m, pts):
    pts = np.asarray(pts, float)
    x = m.xx * pts[..., 0] + m.xy * pts[..., 1] + m.x0
    y = m.yx * pts[..., 0] + m.yy * pts[..., 1] + m.y0
    return np.stack([x, y], -1)

def conj_matrix(cm, P):
    m = cairo.Matrix(cm.xx, cm.yx, cm.xy, cm.yy, cm.x0, cm.y0)
    m.translate(P['x'], P['y']); m.rotate(P['rot']); m.scale(P['s'] * P['face'], P['s'])
    return m

# ------------------------------------------------------------------ hand space <-> world
def hand_geom(P, side):
    return CJ.hand_geom_local(P, side)

def hand_to_world(P, G, pts_h):
    """hand-space points (x along the hand, y across (+ = thumb side), z out of the back), in unscaled hand units,
    -> world xy (N,2) and world depth (N,), through the hand's own projection (so they sit exactly on the drawing)"""
    pts_h = np.atleast_2d(np.asarray(pts_h, float))
    out2, outz = [], []
    for p in pts_h:
        P3 = G.to3(p)
        q, _ = G.proj(P3)
        out2.append(CJ.local_to_screen(P, q))
        outz.append((P3[2] + G.wrist_z) * P['s'])
    return np.array(out2), np.array(outz)

def world_to_hand3(P, G, xy, z):
    """world points (N,2) + world depth (N,) -> screen-local 3D relative to the wrist, perspective undone (local
    units), i.e. the space of G's a3/b3 capsule endpoints"""
    xy = np.atleast_2d(np.asarray(xy, float)); z = np.atleast_1d(np.asarray(z, float))
    x0, y0, s, f, r = P['x'], P['y'], P['s'], P['face'], P['rot']
    dx, dy = xy[:, 0] - x0, xy[:, 1] - y0
    cr, sr = math.cos(-r), math.sin(-r)
    lx = (dx * cr - dy * sr) / (s * f); ly = (dx * sr + dy * cr) / s
    Zl = z / s
    k = G.F / np.maximum(G.F - Zl, 60.0)
    rel = np.stack([(lx - G.wrist[0]) / k, (ly - G.wrist[1]) / k, Zl - G.wrist_z], -1)
    return rel

def hand3_to_handspace(G, rel):
    q = (np.asarray(rel, float) @ G.R) / G.scale        # R^T rel
    q[..., 1] *= G.my
    return q


# ------------------------------------------------------------------ card poses in world 3D (x, y, depth; stage px)
# a pose is dict(Q=(4,3) exact corners) -- corners in quad order (C-U-V, C+U-V, C+U+V, C-U+V); poses blend through
# their best-fit rigid frames (slerp), carrying the residual of the exact corners so a blend ends exactly on them.
def pose_from_frame(C, U, V):
    C = np.asarray(C, float); U = np.asarray(U, float); V = np.asarray(V, float)
    return dict(Q=np.array([C - U - V, C + U - V, C + U + V, C - U + V]))

def pose_card(x, y, ang=0.0, scale=1.0, flip=0.0, tilt=0.0, z=0.0, sy=1.0):
    """the 3D pose of an upright card as draw_card draws it (flip about the long axis, tilt about the short)"""
    hw, hh = CW * scale / 2, CH * scale * sy / 2
    ca, sa = math.cos(ang), math.sin(ang)
    cf, sf = math.cos(flip), math.sin(flip)
    ct, st = math.cos(tilt), math.sin(tilt)
    ex = np.array([ca, sa, 0.0]); ey = np.array([-sa, ca, 0.0]); ez = np.array([0.0, 0.0, 1.0])
    U = (ex * cf + ez * sf) * hw
    V = (ey * ct + ez * st) * hh
    return pose_from_frame((x, y, z), U, V)

def pose_hand(P, G, Ch, Uh, Vh, face_dir=None):
    """a card in hand space (centre, half-axes; unscaled hand units) -> world pose through the hand's projection.
    face_dir (hand space): the side the card's face must look to (U is flipped if needed)"""
    Ch, Uh, Vh = (np.asarray(v, float) for v in (Ch, Uh, Vh))
    if face_dir is not None:
        q2, qz = hand_to_world(P, G, np.array([Ch, Ch + Uh, Ch + Vh, Ch + np.asarray(face_dir, float) * 10]))
        Q = np.c_[q2, qz]
        nrm = np.cross(Q[1] - Q[0], Q[2] - Q[0])
        if nrm @ (Q[3] - Q[0]) < 0: Uh = -Uh
    pts = np.array([Ch - Uh - Vh, Ch + Uh - Vh, Ch + Uh + Vh, Ch - Uh + Vh])
    q2, qz = hand_to_world(P, G, pts)
    return dict(Q=np.c_[q2, qz])

def _fit(Q):
    C = Q.mean(0)
    U = (Q[1] + Q[2] - Q[0] - Q[3]) / 4; V = (Q[2] + Q[3] - Q[0] - Q[1]) / 4
    hu, hv = np.linalg.norm(U), np.linalg.norm(V)
    e1 = U / (hu + 1e-12)
    e2 = V - e1 * (V @ e1); e2 /= np.linalg.norm(e2) + 1e-12
    e3 = np.cross(e1, e2)
    return C, np.stack([e1, e2, e3], 1), hu, hv

def _mat2q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)

def _q2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def slerp(q0, q1, t):
    d = float(q0 @ q1)
    if d < 0: q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + (q1 - q0) * t; return q / np.linalg.norm(q)
    th = math.acos(min(d, 1.0)); s = math.sin(th)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / s

def pose_blend(A, B, t, arc=None):
    """A -> B: centre lerped (plus an optional arc offset * sin(pi t)), orientation slerped, residuals carried"""
    t = float(t)
    if t <= 0: return A
    if t >= 1: return B
    Ca, Ra, ua, va = _fit(A['Q']); Cb, Rb, ub, vb = _fit(B['Q'])
    q = slerp(_mat2q(Ra), _mat2q(Rb), t)
    R = _q2mat(q)
    C = Ca * (1 - t) + Cb * t
    if arc is not None: C = C + np.asarray(arc, float) * math.sin(math.pi * t)
    hu, hv = ua * (1 - t) + ub * t, va * (1 - t) + vb * t
    Q = pose_from_frame(C, R[:, 0] * hu, R[:, 1] * hv)['Q']
    resA = A['Q'] - pose_from_frame(Ca, Ra[:, 0] * ua, Ra[:, 1] * va)['Q']
    resB = B['Q'] - pose_from_frame(Cb, Rb[:, 0] * ub, Rb[:, 1] * vb)['Q']
    return dict(Q=Q + resA * (1 - t) + resB * t)

def pose_spin(A, ang, axis='n'):
    """rotate a pose in its own plane (about its normal) by ang"""
    C, R, hu, hv = _fit(A['Q'])
    ca, sa = math.cos(ang), math.sin(ang)
    e1 = R[:, 0] * ca + R[:, 1] * sa; e2 = -R[:, 0] * sa + R[:, 1] * ca
    return pose_from_frame(C, e1 * hu, e2 * hv)

# ------------------------------------------------------------------ the group
class ZGroup:
    def __init__(self, label=''):
        self.label = label
        self.hands = []       # dict(P, side, kw)
        self.cards = []       # dict(C2 (4,2) world, Z (4,) world depth, face, back, alpha, shade, layer, label, order)
        self.bodies = []      # dict(P, hands) -- the conjurer as drawn by the painter (for the checker)

    # ---- registration
    def hand(self, P, side, **kw):
        if P is None or P['s'] < 0.01: return
        self.hands.append(dict(P=P, side=side, kw=kw))

    def body(self, P, hands=()):
        if P is None or P['s'] < 0.01: return
        self.bodies.append(dict(P=P, hands=tuple(hands)))

    def quad(self, C2, Z, idx=0, face=None, back_kind=0, alpha=1.0, shade=None, layer='z', label='', order=None):
        C2 = np.asarray(C2, float).reshape(4, 2); Z = np.asarray(Z, float).reshape(4)
        if shade is None:
            a = np.r_[C2[1] - C2[0], Z[1] - Z[0]]; b = np.r_[C2[3] - C2[0], Z[3] - Z[0]]
            n = np.cross(a, b); n = n / (np.linalg.norm(n) + 1e-9)
            shade = clamp(0.6 - abs(n[2])) * 0.6
        self.cards.append(dict(C2=C2, Z=Z, face=face if face is not None else face_key(idx), back=('back', back_kind),
                               alpha=alpha, shade=shade, layer=layer, label=label or f'card{len(self.cards)}',
                               order=order))
        return self.cards[-1]

    def card(self, x, y, ang=0.0, scale=1.0, flip=0.0, idx=0, z=0.0, back_kind=0, alpha=1.0, sy=1.0, tilt=0.0,
             face=None, shade=True, layer='z', label='', order=None):
        """an upright card as draw_card draws it (turned by `flip` about its long axis, `tilt` about its short
        axis), centred at world depth z"""
        cf, sf = math.cos(flip), math.sin(flip)
        cfx = (1 if cf >= 0 else -1) * max(abs(cf), 0.02)
        ca, sa = math.cos(ang), math.sin(ang)
        hw, hh = CW * scale / 2, CH * scale * sy / 2
        ct, st = math.cos(tilt), math.sin(tilt)
        U2 = np.array([ca, sa]) * cfx * hw; Uz = sf * hw
        V2 = np.array([-sa, ca]) * ct * hh; Vz = st * hh
        c = np.array([x, y], float)
        C2 = np.array([c - U2 - V2, c + U2 - V2, c + U2 + V2, c - U2 + V2])
        Z = np.array([z - Uz - Vz, z + Uz - Vz, z + Uz + Vz, z - Uz + Vz])
        sh = clamp(0.6 - abs(cf * ct)) * 0.6 if shade else 0.0
        return self.quad(C2, Z, idx=idx, face=face, back_kind=back_kind, alpha=alpha, shade=sh, layer=layer,
                         label=label, order=order)

    def card3(self, C, U, V, idx=0, face=None, back_kind=0, alpha=1.0, layer='z', label='', order=None):
        """a card from a world 3D frame: centre C (x, y, depth), half-axes U (width) and V (height) as 3D vectors"""
        C = np.asarray(C, float); U = np.asarray(U, float); V = np.asarray(V, float)
        P4 = np.array([C - U - V, C + U - V, C + U + V, C - U + V])
        return self.quad(P4[:, :2], P4[:, 2], idx=idx, face=face, back_kind=back_kind, alpha=alpha, layer=layer,
                         label=label, order=order)

    def pose(self, ps, **kw):
        Q = ps['Q']
        return self.quad(Q[:, :2], Q[:, 2], **kw)

    def card_hand(self, P, side, Ch, Uh, Vh, G=None, **kw):
        """a card held in a hand: centre and half-axes in hand space (unscaled hand units); projected through the
        hand's own perspective so it sits exactly on the drawing"""
        G = G or hand_geom(P, side)
        Ch, Uh, Vh = (np.asarray(v, float) for v in (Ch, Uh, Vh))
        pts = np.array([Ch - Uh - Vh, Ch + Uh - Vh, Ch + Uh + Vh, Ch - Uh + Vh])
        C2, Z = hand_to_world(P, G, pts)
        return self.quad(C2, Z, **kw)

    # ---- rendering
    def render(self, c, g):
        zc = [cd for cd in self.cards if cd['layer'] == 'z']
        if not self.hands and not zc:
            return
        cm = c.get_matrix()
        dev_scale = math.sqrt(abs(cm.xx * cm.yy - cm.xy * cm.yx))
        # ---- hand geometry + device boxes
        HL = []
        for hd in self.hands:
            P, side = hd['P'], hd['side']
            G = hand_geom(P, side)
            m = conj_matrix(cm, P)
            ds = dev_scale * P['s']
            lw = CJ._lw(ds)
            pts = [G.palm_hull]
            wmax = 4.0
            for (_, _, kind, D) in G.parts:
                if kind == 'run':
                    for s_ in D['segs']:
                        pts.append(np.array([s_['p0'], s_['p1']])); wmax = max(wmax, s_['w0'], s_['w1'])
            if hd['kw'].get('arm'):
                S_ = CJ.sleeve_geom(P, side)
                pts += [S_['top'], S_['bot'], S_['tail'], S_['C']]
                wmax = max(wmax, 60.0)
            dpts = _mat_apply(m, np.vstack(pts))
            pad = (wmax * 0.5 + 6 * lw + 12) * ds + 6
            bx0, by0 = np.floor(dpts.min(0) - pad); bx1, by1 = np.ceil(dpts.max(0) + pad)
            HL.append(dict(hd=hd, G=G, m=m, lw=lw, ds=ds, box=(bx0, by0, bx1, by1)))
            if CJ.DEBUG_HANDS is not None:
                q = _mat_apply(m, np.array(G.palm_center))
                CJ.DEBUG_HANDS.append((side, float(q[0]), float(q[1]), ds * CJ.hand_scale(P, side)))
        CL = []
        for cd in zc:
            if cd['alpha'] <= 0.003: continue
            dq = _mat_apply(cm, cd['C2'])
            CL.append((cd, dq))
        boxes = [h['box'] for h in HL] + [(*np.floor(dq.min(0) - 2), *np.ceil(dq.max(0) + 2)) for _, dq in CL]
        if not boxes: return
        bb = np.array(boxes)
        x0 = int(max(0, bb[:, 0].min())); y0 = int(max(0, bb[:, 1].min()))
        x1 = int(min(W, bb[:, 2].max())); y1 = int(min(H, bb[:, 3].max()))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        tw, th = (x1 - x0) * SS, (y1 - y0) * SS
        # ---- hands: colour, glow and depth layers (full tile)
        hands = []
        for h in HL:
            r = self._hand_layer(h, x0, y0, x1, y1)
            if r is not None: hands.append(r)
        # near / far hand per pixel
        if len(hands) == 0:
            Dn = torch.full((th, tw), NEG, device=DEV); Df = Dn
            Cn = torch.zeros(4, th, tw, device=DEV); Cf = Cn
        elif len(hands) == 1:
            Cn, Dn = hands[0]['C'], hands[0]['D']
            Cf = torch.zeros_like(Cn); Df = torch.full_like(Dn, NEG)
        else:
            A, B = hands[0], hands[1]
            for extra in hands[2:]:             # (never more than two in this film; fold extras into B)
                sel = extra['D'] > B['D']
                B = dict(C=torch.where(sel[None], extra['C'], B['C']), D=torch.where(sel, extra['D'], B['D']),
                         G=B['G'] + extra['G'], Dg=torch.maximum(B['Dg'], extra['Dg']))
            selA = A['D'] >= B['D']
            Cn = torch.where(selA[None], A['C'], B['C']); Cf = torch.where(selA[None], B['C'], A['C'])
            Dn = torch.maximum(A['D'], B['D']); Df = torch.minimum(A['D'], B['D'])
        # ---- cards, far to near, each into the bucket its depth puts it in
        Bk = [torch.zeros(4, th, tw, device=DEV) for _ in range(3)]
        covs = [torch.zeros(th, tw, device=DEV) for _ in hands]
        order = sorted(range(len(CL)), key=lambda k: (CL[k][0]['order'] if CL[k][0]['order'] is not None
                                                      else float(np.mean(CL[k][0]['Z']))))
        for k in order:
            cd, dq = CL[k]
            r = self._raster_card(cd, (dq - np.array([x0, y0])) * SS, tw, th)
            if r is None: continue
            (sx0, sy0, sx1, sy1), col, dep = r
            a = col[3:4]
            dn = Dn[sy0:sy1, sx0:sx1]; df = Df[sy0:sy1, sx0:sx1]
            bucket = (dep > df).long() + (dep > dn).long()
            for b in range(3):
                mb = (bucket == b).float()[None]
                if float(mb.max()) <= 0: continue
                acc = Bk[b][:, sy0:sy1, sx0:sx1]
                Bk[b][:, sy0:sy1, sx0:sx1] = col * mb + acc * (1 - a * mb)
            for j, hh in enumerate(hands):
                fr = (dep > hh['Dg'][sy0:sy1, sx0:sx1]).float()
                cv = covs[j][sy0:sy1, sx0:sx1]
                covs[j][sy0:sy1, sx0:sx1] = a[0] * fr + cv * (1 - a[0] * fr)
        def over(top, bot):
            return top + bot * (1 - top[3:4])
        out = over(Bk[2], over(Cn, over(Bk[1], over(Cf, Bk[0]))))
        self._paint(c, out, x0, y0)
        if g is not None and hands:
            gl = torch.zeros(4, th, tw, device=DEV)
            for j, hh in enumerate(hands):
                gl = over(hh['G'] * (1 - covs[j])[None], gl)
            if float(gl[3].max()) > 0:
                self._paint(g, gl, x0, y0)

    def _paint(self, c, img, x0, y0):
        o = Fnn.avg_pool2d(img[None], SS)[0] if SS > 1 else img
        u8 = (o.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0)[..., [2, 1, 0, 3]].contiguous().cpu().numpy()
        hh, ww = u8.shape[:2]
        st = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, ww)
        buf = np.zeros((hh, st // 4, 4), np.uint8); buf[:, :ww] = u8
        surf = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_ARGB32, ww, hh, st)
        c.save(); c.identity_matrix(); c.set_source_surface(surf, x0, y0); c.paint(); c.restore()
        surf.finish()

    def _hand_layer(self, h, x0, y0, x1, y1):
        hd, G, m, lw = h['hd'], h['G'], h['m'], h['lw']
        P, side, kw = hd['P'], hd['side'], hd['kw']
        bx0, by0, bx1, by1 = h['box']
        bx0, by0 = max(bx0, x0), max(by0, y0); bx1, by1 = min(bx1, x1), min(by1, y1)
        if bx1 - bx0 < 1 or by1 - by0 < 1: return None
        bw, bh = int(bx1 - bx0) * SS, int(by1 - by0) * SS
        base = cairo.Matrix(SS, 0, 0, SS, -SS * bx0, -SS * by0)
        sc = cairo.ImageSurface(cairo.FORMAT_ARGB32, bw, bh); cc = cairo.Context(sc)
        sg = cairo.ImageSurface(cairo.FORMAT_ARGB32, bw, bh); gg = cairo.Context(sg)
        si = cairo.ImageSurface(cairo.FORMAT_RGB24, bw, bh); ci = cairo.Context(si)
        for ctx in (cc, gg, ci):
            ctx.set_matrix(base); ctx.transform(m)
        ci.set_antialias(cairo.ANTIALIAS_NONE)
        k_ = 'L' if side < 0 else 'R'
        HD.draw_hand3d(cc, gg, G, lw=lw, glow_on=kw.get('glow_on', True), silhouette=kw.get('sil', P.get('sil' + k_, 0.0)),
                       alpha=kw.get('alpha', 1.0), jewel_glow=kw.get('glowJ', P.get('glowJ', 1.0)), rim=kw.get('rim', P.get('rim' + k_, 0.0)))
        models = HD.draw_hand3d_ids(ci, G, lw=lw, start=1)
        Cc = _surf_t(sc)[0]; Cg = _surf_t(sg)[0]
        si.flush()
        st = si.get_stride()
        ids = np.frombuffer(si.get_data(), np.uint32).reshape(bh, st // 4)[:, :bw] & 0xFFFFFF
        ids = torch.from_numpy(ids.astype(np.int64)).to(DEV)
        # depth models -> table
        n = len(models)
        T = np.zeros((n + 1, 11), np.float32); T[0, 0] = -1
        for i, md in enumerate(models, 1):
            if md['kind'] == 0:
                T[i, :11] = [0, md['p0'][0], md['p0'][1], md['p1'][0], md['p1'][1], md['z0'], md['z1'], md['w0'], md['w1'], md['r0'], md['r1']]
            elif md['kind'] == 1:
                T[i, :8] = [1, *md['pb'], *md['pp'], md['zmin']]; T[i, 8] = md['zmax']
            else:
                T[i, :2] = [2, md['zc']]
        Tt = torch.from_numpy(T).to(DEV)
        # local coordinates of every pixel centre
        mm = cairo.Matrix(m.xx, m.yx, m.xy, m.yy, m.x0, m.y0).multiply(base)   # local -> surface pixels
        mm.invert()
        yy, xx = torch.meshgrid(torch.arange(bh, device=DEV, dtype=torch.float32) + 0.5,
                                torch.arange(bw, device=DEV, dtype=torch.float32) + 0.5, indexing='ij')
        lx = mm.xx * xx + mm.xy * yy + mm.x0
        ly = mm.yx * xx + mm.yy * yy + mm.y0
        prm = Tt[ids.clamp(0, n)]
        kind = prm[..., 0]
        # capsule
        px0, py0, px1, py1 = prm[..., 1], prm[..., 2], prm[..., 3], prm[..., 4]
        dx, dy = px1 - px0, py1 - py0
        L2 = dx * dx + dy * dy + 1e-9
        t = (((lx - px0) * dx + (ly - py0) * dy) / L2).clamp(0, 1)
        ex, ey = lx - (px0 + t * dx), ly - (py0 + t * dy)
        dist = torch.sqrt(ex * ex + ey * ey)
        w2 = (prm[..., 7] + (prm[..., 8] - prm[..., 7]) * t).clamp(min=0.3)
        r3 = prm[..., 9] + (prm[..., 10] - prm[..., 9]) * t
        zc_ = prm[..., 5] + (prm[..., 6] - prm[..., 5]) * t
        zcap = zc_ + r3 * torch.sqrt((1 - (dist / w2) ** 2).clamp(min=0))
        # palm slab: the face toward the viewer
        zb = prm[..., 1] * lx + prm[..., 2] * ly + prm[..., 3]
        zp = prm[..., 4] * lx + prm[..., 5] * ly + prm[..., 6]
        zpalm = torch.minimum(torch.maximum(torch.maximum(zb, zp), prm[..., 7]), prm[..., 8])
        zflat = prm[..., 1]
        D = torch.where(kind == 0, zcap, torch.where(kind == 1, zpalm, zflat)) * P['s']
        D = torch.where(ids > 0, D, torch.full_like(D, NEG))
        # the antialiased fringe outside the ID footprint takes the depth of its neighbours
        Dd = Fnn.max_pool2d(D[None, None], 5, 1, 2)[0, 0]
        D = torch.where(ids > 0, D, Dd)
        alpha = Cc[3]
        if bool(((alpha > 0) & (D <= NEG / 2)).any()):
            fill = float(D[D > NEG / 2].mean()) if bool((D > NEG / 2).any()) else 0.0
            D = torch.where((alpha > 0) & (D <= NEG / 2), torch.full_like(D, fill), D)
        D = torch.where(alpha > 0, D, torch.full_like(D, NEG))
        # glow depth: the hand's depth spread over the glow's reach
        Dg = Fnn.max_pool2d(D[None, None], (1, 61), 1, (0, 30))
        Dg = Fnn.max_pool2d(Dg, (61, 1), 1, (30, 0))[0, 0]
        if kw.get('arm'):
            # the whole arm -- forearm, then the sleeve over it -- under the hand, in the same layer, with its own depth:
            # the nearest point of its centreline, plus the round of the tube
            sa = cairo.ImageSurface(cairo.FORMAT_ARGB32, bw, bh); ca = cairo.Context(sa)
            ca.set_matrix(base); ca.transform(m)
            pts_a, hw_a, z_a, kc_a, S_ = CJ.arm_axis(P, side)
            CJ.draw_forearm(ca, P, side, S_, lw=lw)
            CJ.draw_sleeve(ca, P, side, S_)
            dk = kw.get('arm_dark', 0.0)
            if dk > 0:
                ca.set_operator(cairo.OPERATOR_ATOP); ca.set_source_rgba(0.02, 0.015, 0.05, dk); ca.paint()
            Ca = _surf_t(sa)[0]; sa.finish()
            dmin = torch.full_like(lx, 1e9); zax = torch.zeros_like(lx); hwp = torch.ones_like(lx)
            for j in range(len(pts_a) - 1):
                ax_, ay_ = float(pts_a[j][0]), float(pts_a[j][1])
                dx_, dy_ = float(pts_a[j + 1][0]) - ax_, float(pts_a[j + 1][1]) - ay_
                L2_ = dx_ * dx_ + dy_ * dy_ + 1e-9
                tt = (((lx - ax_) * dx_ + (ly - ay_) * dy_) / L2_).clamp(0, 1)
                ex_, ey_ = lx - (ax_ + tt * dx_), ly - (ay_ + tt * dy_)
                dd = torch.sqrt(ex_ * ex_ + ey_ * ey_)
                better = dd < dmin
                dmin = torch.where(better, dd, dmin)
                zax = torch.where(better, float(z_a[j]) + float(z_a[j + 1] - z_a[j]) * tt, zax)
                hwp = torch.where(better, float(hw_a[j]) + float(hw_a[j + 1] - hw_a[j]) * tt, hwp)
            Darm = (zax + hwp * torch.sqrt((1 - (dmin / hwp.clamp(min=1e-3)) ** 2).clamp(min=0))) * P['s']
            D = torch.where(D > NEG / 2, D, torch.where(Ca[3] > 0, Darm, torch.full_like(Darm, NEG)))
            Cc = Cc + Ca * (1 - Cc[3:4])
        # into full-tile tensors
        tw, th = (x1 - x0) * SS, (y1 - y0) * SS
        ox, oy = int(bx0 - x0) * SS, int(by0 - y0) * SS
        Cf = torch.zeros(4, th, tw, device=DEV); Gf = torch.zeros(4, th, tw, device=DEV)
        Df = torch.full((th, tw), NEG, device=DEV); Dgf = torch.full((th, tw), NEG, device=DEV)
        Cf[:, oy:oy + bh, ox:ox + bw] = Cc; Gf[:, oy:oy + bh, ox:ox + bw] = Cg
        Df[oy:oy + bh, ox:ox + bw] = D; Dgf[oy:oy + bh, ox:ox + bw] = Dg
        sc.finish(); sg.finish(); si.finish()
        return dict(C=Cf, G=Gf, D=Df, Dg=Dgf)

    def _raster_card(self, cd, q, tw, th):
        """q: device corners at SS (tile coords). Returns (box, premult rgba (4,h,w), depth (h,w)) or None"""
        q = np.array(q, float)
        # never thinner than ~1.5 output px (an edge-on card is a sliver, as draw_card draws it)
        minw = 1.5 * SS
        mu = (q[1] + q[2]) / 2 - (q[0] + q[3]) / 2; mv = (q[2] + q[3]) / 2 - (q[0] + q[1]) / 2
        Lu, Lv = np.linalg.norm(mu), np.linalg.norm(mv)
        if Lu < minw and Lv > 1e-6:
            n = np.array([-mv[1], mv[0]]) / Lv
            if mu @ n < 0: n = -n
            dlt = (minw - (mu @ n)) / 2 * n
            q[0] -= dlt; q[3] -= dlt; q[1] += dlt; q[2] += dlt
        if Lv < minw and Lu > 1e-6:
            n = np.array([-mu[1], mu[0]]) / Lu
            if mv @ n < 0: n = -n
            dlt = (minw - (mv @ n)) / 2 * n
            q[0] -= dlt; q[1] -= dlt; q[2] += dlt; q[3] += dlt
        sx0, sy0 = np.floor(q.min(0)).astype(int); sx1, sy1 = np.ceil(q.max(0)).astype(int) + 1
        sx0, sy0 = max(sx0, 0), max(sy0, 0); sx1, sy1 = min(sx1, tw), min(sy1, th)
        if sx1 - sx0 < 1 or sy1 - sy0 < 1: return None
        Hm = homography(q)
        try:
            Hi = np.linalg.inv(Hm)
        except np.linalg.LinAlgError:
            return None
        front = ((q[1] - q[0])[0] * (q[3] - q[0])[1] - (q[1] - q[0])[1] * (q[3] - q[0])[0]) > 0
        pyr = tex_pyr(cd['face'] if front else cd['back'])
        Th, Tw = pyr[0].shape[-2:]
        # texture footprint at the centre (texels per tile pixel), for the mip level and anisotropic taps
        cen = Hm @ np.array([0.5, 0.5, 1.0]); cen = cen[:2] / cen[2]
        def uv(p):
            r = Hi @ np.array([p[0], p[1], 1.0]); return r[:2] / r[2]
        e = 0.5
        J = np.stack([(uv(cen + [e, 0]) - uv(cen - [e, 0])) / (2 * e), (uv(cen + [0, e]) - uv(cen - [0, e])) / (2 * e)], 1)
        J = J * np.array([[Tw], [Th]])
        Uj, Sj, _ = np.linalg.svd(J)
        s1, s2 = max(Sj[0], 1e-6), max(Sj[1], 1e-6)
        ntap = int(clamp(math.ceil(s1 / s2 - 0.01), 1, 5))
        lam = clamp(math.log2(max(s1 / ntap, s2)), 0.0, len(pyr) - 1.001)
        l0 = int(lam); fr = lam - l0
        maj = Uj[:, 0] * s1 / np.array([Tw, Th])          # major axis of the footprint in uv
        yy, xx = torch.meshgrid(torch.arange(sy0, sy1, device=DEV, dtype=torch.float32) + 0.5,
                                torch.arange(sx0, sx1, device=DEV, dtype=torch.float32) + 0.5, indexing='ij')
        Hit = torch.tensor(Hi, device=DEV, dtype=torch.float32)
        uu = Hit[0, 0] * xx + Hit[0, 1] * yy + Hit[0, 2]
        vv = Hit[1, 0] * xx + Hit[1, 1] * yy + Hit[1, 2]
        ww = Hit[2, 0] * xx + Hit[2, 1] * yy + Hit[2, 2]
        ww = torch.where(ww.abs() < 1e-9, torch.full_like(ww, 1e-9), ww)
        uu = uu / ww; vv = vv / ww
        Z = cd['Z']
        dep = (1 - uu) * (1 - vv) * Z[0] + uu * (1 - vv) * Z[1] + uu * vv * Z[2] + (1 - uu) * vv * Z[3]
        ut = uu if front else 1 - uu
        col = 0
        for j in range(ntap):
            o = ((j + 0.5) / ntap - 0.5)
            gx = 2 * (ut + o * maj[0] * (1 if front else -1)) - 1
            gy = 2 * (vv + o * maj[1]) - 1
            grid = torch.stack([gx, gy], -1)[None]
            a0 = Fnn.grid_sample(pyr[l0], grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0]
            if fr > 1e-3:
                a1 = Fnn.grid_sample(pyr[l0 + 1], grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0]
                a0 = a0 * (1 - fr) + a1 * fr
            col = col + a0
        col = col / ntap
        inside = ((uu > -0.02) & (uu < 1.02) & (vv > -0.02) & (vv < 1.02)).float()
        col = col * inside[None] * cd['alpha']
        if cd['shade'] > 0:
            s_ = cd['shade']
            sh = torch.tensor(SHADE_RGB, device=DEV)[:, None, None]
            col = torch.cat([col[:3] * (1 - s_) + sh * s_ * col[3:4], col[3:4]], 0)
        return (sx0, sy0, sx1, sy1), col, dep
