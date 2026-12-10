"""Playing cards: textures for backs and faces, and an affine 'cel' card drawer."""
import math
import cairo
import numpy as np
from core import *

CW, CH = 100.0, 140.0     # card size in local units
TEX = 4                   # texture px per unit
_cache = {}

def moon_path(c, x, y, r):
    c.new_sub_path(); c.arc(x, y, r, 0, 2 * math.pi)
    c.new_sub_path(); c.arc_negative(x + r * 0.45, y - r * 0.2, r * 0.82, 2 * math.pi, 0)

def sun_path(c, x, y, r):
    n = 12
    for i in range(2 * n):
        rr = r if i % 2 == 0 else r * 0.68
        a = i * math.pi / n
        (c.move_to if i == 0 else c.line_to)(x + rr * math.cos(a), y + rr * math.sin(a))
    c.close_path()

def pip(c, suit, x, y, r, rot=0.0):
    if suit == 0:
        star_path(c, x, y, r, r * 0.45, rot=-math.pi / 2 + rot); c.set_source_rgba(*PAL['star'])
    elif suit == 1:
        c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); moon_path(c, x, y, r * 0.85); c.set_source_rgba(*PAL['lining'])
    else:
        sun_path(c, x, y, r * 0.95); c.set_source_rgba(*PAL['gold_dk'])
    c.fill(); c.set_fill_rule(cairo.FILL_RULE_WINDING)

PIPS = {
    2: [(0, -.3), (0, .3)], 3: [(0, -.33), (0, 0), (0, .33)],
    4: [(-.22, -.3), (.22, -.3), (-.22, .3), (.22, .3)],
    5: [(-.22, -.3), (.22, -.3), (0, 0), (-.22, .3), (.22, .3)],
    6: [(-.22, -.3), (.22, -.3), (-.22, 0), (.22, 0), (-.22, .3), (.22, .3)],
    7: [(-.22, -.3), (.22, -.3), (0, -.15), (-.22, 0), (.22, 0), (-.22, .3), (.22, .3)],
    8: [(-.22, -.33), (.22, -.33), (-.22, -.11), (.22, -.11), (-.22, .11), (.22, .11), (-.22, .33), (.22, .33)],
    9: [(-.22, -.33), (.22, -.33), (-.22, -.11), (.22, -.11), (0, 0), (-.22, .11), (.22, .11), (-.22, .33), (.22, .33)],
}

def card_outline(c):
    rrect(c, -CW / 2, -CH / 2, CW, CH, 9)

def make_back(kind=0):
    k = ('back', kind)
    if k in _cache: return _cache[k]
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(CW * TEX), int(CH * TEX))
    c = cairo.Context(s); c.scale(TEX, TEX); c.translate(CW / 2, CH / 2)
    card_outline(c); c.set_source_rgba(*PAL['ivory']); c.fill()
    m = 7
    c.save(); rrect(c, -CW / 2 + m, -CH / 2 + m, CW - 2 * m, CH - 2 * m, 5); c.clip()
    c.set_source_rgba(*PAL['back']); c.paint()
    # concentric squares (op-art) -- the motif of the whole palace
    hw, hh = CW / 2 - m, CH / 2 - m
    n = 9
    for i in range(n):
        f = 1 - i / n
        if i % 2 == 0:
            c.rectangle(-hw * f + 2, -hh * f + 2, 2 * hw * f - 4, 2 * hh * f - 4)
            c.set_source_rgba(*PAL['ivory']); c.fill()
        else:
            c.rectangle(-hw * f + 2, -hh * f + 2, 2 * hw * f - 4, 2 * hh * f - 4)
            c.set_source_rgba(*PAL['back']); c.fill()
    # checker band around border
    sq = 5.2
    for ix in range(-12, 13):
        for iy in range(-16, 17):
            x0, y0 = ix * sq, iy * sq
            if abs(x0) < hw - sq * 1.0 and abs(y0) < hh - sq * 1.0: continue
            if (ix + iy) % 2 == 0:
                c.rectangle(x0 - sq / 2, y0 - sq / 2, sq, sq); c.set_source_rgba(*PAL['ink']); c.fill()
    star_path(c, 0, 0, 9, 4); c.set_source_rgba(*PAL['star']); c.fill()
    c.restore()
    _cache[k] = s
    return s

def make_face(suit, num):
    k = ('face', suit, num)
    if k in _cache: return _cache[k]
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(CW * TEX), int(CH * TEX))
    c = cairo.Context(s); c.scale(TEX, TEX); c.translate(CW / 2, CH / 2)
    card_outline(c); c.set_source_rgba(*PAL['white']); c.fill()
    col = [PAL['star'], PAL['lining'], PAL['gold_dk']][suit]
    c.select_font_face('Liberation Serif', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    c.set_font_size(17)
    lab = {1: 'A', 11: 'J', 12: 'Q', 13: 'K'}.get(num, str(num))
    for sgn in (1, -1):
        c.save(); c.rotate(0 if sgn == 1 else math.pi)
        c.set_source_rgba(*col)
        ext = c.text_extents(lab)
        c.move_to(-CW / 2 + 12 - ext.width / 2 - ext.x_bearing, -CH / 2 + 22); c.show_text(lab)
        pip(c, suit, -CW / 2 + 12, -CH / 2 + 33, 5.5)
        c.restore()
    if num in PIPS:
        for (px, py) in PIPS[num]:
            pip(c, suit, px * CW * 1.05, py * CH * 0.95, 10.5)
    else:
        pip(c, suit, 0, 0, 26)
    _cache[k] = s
    return s

DECK = [(s, n) for n in range(2, 10) for s in range(3)]

def face_for(i):
    s, n = DECK[(i * 7) % len(DECK)]
    return make_face(s, n)

def draw_card(c, x, y, ang=0.0, scale=1.0, flip=0.0, idx=0, back_kind=0, alpha=1.0, sy=1.0, skew=0.0,
              face=None, shade=True):
    """flip: rotation about card's vertical axis (radians). cos>0 shows face, cos<0 shows back."""
    cf = math.cos(flip)
    sx = scale * cf
    if abs(sx) < 0.02 * scale:
        sx = 0.02 * scale * (1 if sx >= 0 else -1)
    showing_face = cf >= 0
    tex = (face if face is not None else face_for(idx)) if showing_face else make_back(back_kind)
    c.save()
    c.translate(x, y); c.rotate(ang)
    if skew: c.transform(cairo.Matrix(1, 0, skew, 1, 0, 0))
    c.scale(abs(sx), scale * sy)
    c.translate(-CW / 2, -CH / 2); c.scale(1 / TEX, 1 / TEX)
    c.set_source_surface(tex, 0, 0)
    c.get_source().set_filter(cairo.FILTER_GOOD)
    if alpha >= 1: c.paint()
    else: c.paint_with_alpha(alpha)
    c.restore()
    if shade and abs(cf) < 0.6:
        # edge-on darkening like a turning cel
        c.save(); c.translate(x, y); c.rotate(ang); c.scale(abs(sx), scale * sy)
        card_outline(c); c.set_source_rgba(0.08, 0.06, 0.12, (0.6 - abs(cf)) * 0.6 * alpha); c.fill(); c.restore()
