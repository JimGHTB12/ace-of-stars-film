"""The Ace of Stars: a little playing card whose crimson star pip is its face. Stick limbs."""
import math
import numpy as np
import cairo
from core import *
from cards import CW, CH, make_back, card_outline, rrect

ADEF = dict(x=960, y=540, s=1.0, ang=0.0, flip=0.0, sx=1.0, sy=1.0, bendc=0.0,
            eye=1.0, pup=(0.0, 0.0), brow=0.0, smile=0.5, mopen=0.0, blink=0.0,
            armL=(-95, 10), armR=(95, 10), elbL=1.0, elbR=-1.0,
            legL=(-28, 125), legR=(28, 125), kneeL=1.0, kneeR=-1.0, limbs=1.0, alpha=1.0,
            wave=0.0, glow=0.6)

def apose(**kw):
    p = dict(ADEF); p.update(kw); return p

def _limb(c, a, b, bend, col, lw, n=14):
    a = np.array(a, float); b = np.array(b, float)
    d = b - a; L = np.linalg.norm(d) + 1e-9
    nrm = np.array([-d[1], d[0]]) / L
    m = (a + b) / 2 + nrm * bend * L * 0.25
    C = catmull([a, m, b], n)
    stroke_path(c, C, PAL['ivory'], lw + 4.5)
    stroke_path(c, C, col, lw)
    return C

def draw_ace(c, g, A):
    if A['s'] < 0.01: return
    cf = math.cos(A['flip'])
    face = cf >= 0
    sx = A['s'] * max(abs(cf), 0.03) * A['sx']
    sy = A['s'] * A['sy']
    ink = PAL['ink']
    c.save(); c.translate(A['x'], A['y']); c.rotate(A['ang'])
    if g is not None:
        g.save(); g.translate(A['x'], A['y']); g.rotate(A['ang'])
    # limbs are drawn in an unflipped frame scaled by s, attached to card edges
    lim = A['limbs']
    if lim > 0:
        c.save(); c.scale(A['s'], A['s'])
        lw = 5.5
        ex = CW / 2 * max(abs(cf), 0.03) * A['sx']
        ey = CH / 2 * A['sy']
        # arms from side edges
        for side, key_, eb in ((-1, 'armL', 'elbL'), (1, 'armR', 'elbR')):
            sh = (side * ex * 0.98, -4 * A['sy'])
            tgt = np.array(A[key_]) * np.array([1, 1])
            tgt = sh + (tgt - np.array([side * CW / 2, 0])) * lim
            C = _limb(c, sh, tgt, A[eb], ink, lw)
            # white glove
            circle(c, tgt[0], tgt[1], 9, ink); circle(c, tgt[0], tgt[1], 7, PAL['white'])
        for side, key_, kb in ((-1, 'legL', 'kneeL'), (1, 'legR', 'kneeR')):
            hp = np.array((side * ex * 0.45, ey * 0.97))
            tgt = np.array(A[key_], float)
            tgt = hp + (tgt - np.array([side * 28, CH / 2])) * lim
            _limb(c, hp, tgt, A[kb], ink, lw)
            # shoe
            d = side if True else 1
            ellipse(c, tgt[0] + 7 * side, tgt[1] + 1, 15.5, 9.5, 0, PAL['ivory']); ellipse(c, tgt[0] + 7 * side, tgt[1] + 1, 13, 7, 0, ink)
        c.restore()
    # card body
    c.save()
    c.scale(sx, sy)
    if A['bendc']:
        c.transform(cairo.Matrix(1, 0, A['bendc'], 1, 0, 0))
    if face:
        card_outline(c); c.set_source_rgba(*PAL['white']); c.fill_preserve()
        c.set_source_rgba(*PAL['ink']); c.set_line_width(3.0 / max(sx, 0.2) * A['s']); c.stroke()
        # thin inner frame
        rrect(c, -CW / 2 + 6, -CH / 2 + 6, CW - 12, CH - 12, 6); c.set_source_rgba(*PAL['star'][:3], 0.55); c.set_line_width(1.2); c.stroke()
        c.select_font_face('Liberation Serif', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        c.set_font_size(17)
        for sgn in (1, -1):
            c.save(); c.rotate(0 if sgn == 1 else math.pi)
            c.set_source_rgba(*PAL['star'])
            c.move_to(-CW / 2 + 7, -CH / 2 + 22); c.show_text('A')
            star_path(c, -CW / 2 + 12, -CH / 2 + 33, 5.5, 2.5); c.fill()
            c.restore()
        # star face
        wv = A['wave']
        star_path(c, 0, 2, 40, 19, rot=-math.pi / 2 + 0.06 * math.sin(wv)); c.set_source_rgba(*PAL['star']); c.fill()
        if g is not None:
            g.save(); g.scale(sx, sy); star_path(g, 0, 2, 42, 20); g.set_source_rgba(*PAL['star'][:3], A['glow'] * 0.5); g.fill(); g.restore()
        # eyes
        eo = A['eye'] * (1 - A['blink'])
        pdx, pdy = A['pup']
        for ex_ in (-8.5, 8.5):
            ry = 7.5 * max(eo, 0.08) * (1 + 0.25 * max(A['brow'], 0))
            ellipse(c, ex_, -2, 5.6, ry, 0, PAL['white'])
            if eo > 0.2:
                circle(c, ex_ + pdx * 2.2, -2 + pdy * 3 + (1 - eo) * 2, 2.9, ink)
            # brows
            b = A['brow']
            stroke_path(c, [(ex_ - 5, -12 - 3 * b + (2.5 * ex_ / 8.5 if b < 0 else 0)), (ex_ + 5, -12 - 3 * b - (2.5 * ex_ / 8.5 if b < 0 else 0))], ink, 1.8)
        # mouth
        sm, mo = A['smile'], A['mopen']
        if mo > 0.05:
            ellipse(c, 0, 12, 5 + 2 * sm, 2 + 6 * mo, 0, (0.3, 0.04, 0.1, 1))
        else:
            stroke_path(c, catmull([(-6, 10 - 2 * sm), (0, 12 + 2 * sm), (6, 10 - 2 * sm)], 10), ink, 1.8)
    else:
        c.translate(-CW / 2, -CH / 2); c.scale(0.25, 0.25)
        c.set_source_surface(make_back(0), 0, 0); c.get_source().set_filter(cairo.FILTER_GOOD); c.paint()
    c.restore()
    c.restore()
    if g is not None: g.restore()

def run_cycle(t, speed=2.2, stride=40, lift=24, dir=1):
    """returns dict updates for a little running card (facing dir). t in seconds"""
    u = _run_cycle(t, speed, stride, lift)
    if dir < 0:
        for k in ('legL', 'legR', 'armL', 'armR'):
            u[k] = (-u[k][0], u[k][1])
        u['legL'], u['legR'] = u['legR'], u['legL']
        u['armL'], u['armR'] = u['armR'], u['armL']
        u['ang'] = -u['ang']
    return u

def _run_cycle(t, speed=2.2, stride=40, lift=24):
    ph = t * speed * 2 * math.pi
    s1, c1 = math.sin(ph), math.cos(ph)
    upd = dict(
        legL=(-28 + stride * s1, 125 - lift * max(0, c1)), legR=(28 - stride * s1, 125 - lift * max(0, -c1)),
        kneeL=1.0, kneeR=1.0,
        armL=(-95 - 30 * s1, 10 + 25 * s1), armR=(95 + 30 * s1, 10 - 25 * s1),
        ang=0.12, sy=1.0 + 0.05 * abs(c1), bob=-abs(c1) * 10,
    )
    return upd
