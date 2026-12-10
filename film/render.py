"""Frame renderer: python3 render.py --t0 0 --t1 65 --step 1 --out DIR --fmt jpg|raw --workers 12"""
import os, sys, math, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

def render_frame(i, fmt, out):
    import torch, cv2
    from core import FPS, new_layer, layer_np, W, H
    import post, shots
    t = i / FPS
    R = shots.frame(t)
    img = R['bg']
    s, c = new_layer(); gs, g = new_layer()
    cam = R.get('cam')
    if cam:
        cx, cy, z = cam[:3]; rot = cam[3] if len(cam) > 3 else 0.0
        for cc in (c, g):
            cc.translate(960, 540); cc.rotate(rot); cc.scale(z, z); cc.translate(-cx, -cy)
    hl = os.environ.get('HANDLOG')
    if hl:
        import conjurer, json
        conjurer.DEBUG_HANDS = []
    for fn in R['draw']:
        fn(c, g)
    if hl:
        with open(os.path.join(out, f'{i:05d}.hands.json'), 'w') as fh:
            json.dump(conjurer.DEBUG_HANDS, fh)
        conjurer.DEBUG_HANDS = None
    img = post.over(img, layer_np(s))
    img = post.add_glow(img, layer_np(gs), R.get('glow', 0.7))
    if R.get('postfx') is not None:
        img = R['postfx'](img)
    img = post.film_look(img, t, **R.get('look', {}))
    sh = R.get('shake')
    if sh:
        img = torch.roll(img, shifts=(int(sh[1]), int(sh[0])), dims=(0, 1))
    u8 = post.to_u8(img)
    if fmt == 'jpg':
        cv2.imwrite(os.path.join(out, f'{i:05d}.jpg'), u8[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        u8.tofile(os.path.join(out, f'{i:05d}.rgb'))

def worker(args):
    idxs, fmt, out = args
    for i in idxs:
        render_frame(i, fmt, out)
    return len(idxs)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--t0', type=float, default=0); ap.add_argument('--t1', type=float, default=65)
    ap.add_argument('--step', type=int, default=1); ap.add_argument('--out', default='/dev/shm/frames')
    ap.add_argument('--fmt', default='jpg'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--frames', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.frames:
        idx = [int(x) for x in a.frames.split(',')]
    else:
        idx = list(range(int(round(a.t0 * 24)), int(round(a.t1 * 24)), a.step))
    t0 = time.time()
    if a.workers <= 1:
        worker((idx, a.fmt, a.out))
    else:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        chunks = [idx[k::a.workers] for k in range(a.workers)]
        with ctx.Pool(a.workers) as pool:
            pool.map(worker, [(ch, a.fmt, a.out) for ch in chunks if ch])
    print(f'rendered {len(idx)} frames in {time.time() - t0:.1f}s')
