"""Keyed head turns from turned references.

A Live2D rigger keys each part of the head at Angle X / Angle Y ±30: the
shape the part takes when the head has turned that far. Here those shapes
are measured. The front portrait and four turned drawings of it (the head
turned toward image right and left, raised and lowered, about 30 degrees,
the body unchanged and lined up) are decomposed alike; each part of the
front decomposition is fitted onto the same part of each turned one.

A key is a backward lattice over the part's bounds in the turned picture:
for each lattice point, how far back to where it was at rest. Its runtime
(Myriad's turnKeyforms) inverts it per vertex.

What a turn uncovers is taken from the turned drawings themselves: for each
hidden pixel of the back hair, front hair and ears, the key says where
it lands; where the turned decomposition shows that same part on top there,
its pixel is baked into the front layer. The face under the hair stays as it
is (skin only, the runtime's to clean).

Rigid accessories (hair clips, earrings) are matched on the illustrations
themselves when they are given: the front picture and the four turned ones
that were decomposed. A decomposition can drop a small piece altogether (an
earring the front decomposition missed, which Myriad's import recovers from
the illustration); such pieces are found where the front picture has art
and no layer does, and are keyed with the rest.

  turn_keyforms.py <front.psd> <right.psd> <left.psd> <up.psd> <down.psd> <out.json> <out.psd>
                   [<front.png> <right.png> <left.png> <up.png> <down.png>]
"""
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

SIDES = ('plus', 'minus', 'up', 'down')

# Myriad part families by See-through layer name. A See-through "-r" part is
# the character's right, drawn on the image's left: Myriad's side "L".
FAMILIES = {
    'face': ['face'],
    # The iris moves inside the white as the head turns: an eye kept on the
    # viewer sits toward the far corner, which one lattice over the whole eye
    # cannot draw (it squeezes the iris against the near corner instead). The
    # iris has a key of its own; the eye's is fitted on the whole eye, iris
    # too, as a decomposition can split white and iris badly in one turn
    # (white and lashes alone then fit at IoU 0.37 where the whole eye does 0.88).
    # Listed first, an iris layer turns by its own key (family_of).
    'iris:L': ['irides-r'],
    'iris:R': ['irides-l'],
    'eye:L': ['eyewhite-r', 'irides-r', 'eyelash-r'],
    'eye:R': ['eyewhite-l', 'irides-l', 'eyelash-l'],
    'brow:L': ['eyebrow-r'],
    'brow:R': ['eyebrow-l'],
    'nose': ['nose'],
    'mouth': ['mouth'],
    'ears': ['ears-r', 'ears-l', 'ears'],
    'neck': ['neck'],
    'neckwear': ['neckwear'],
    'back-hair': ['back hair'],
    'front-hair': ['front hair'],
}
# Finer keys where the drawing holds, coarser where the turned drawing redraws.
GRID = {'face': 17, 'eye:L': 13, 'eye:R': 13, 'ears': 13, 'neck': 13, 'neckwear': 13, 'back-hair': 17, 'headwear': 13}
COARSE_GRID = 9
FRONT_HAIR_GRID = 5
ACCESSORIES = ['headwear', 'earwear']
# Headwear as big as the head (headphones, a hood, a hat) is no clip: it turns
# in depth, its near side growing and its far side going behind the head, which
# no rigid move draws. When it covers BIG_HEADWEAR of the face's area and every
# turned decomposition has it at about its size (BIG_HEADWEAR_RATIO), it is
# fitted on them as a part of its own, like the face.
BIG_HEADWEAR = 0.5
BIG_HEADWEAR_RATIO = (0.5, 2.0)
# A turned decomposition can drop most of it (headphones kept at a tenth of
# their size): fitted under BIG_HEADWEAR_IOU, or not there at its size, it
# starts from the head's own move (the face key's affine part, over the
# headwear's box and HEAD_KEY_PAD around it) and is fitted on the pictures.
BIG_HEADWEAR_IOU = 0.8
# An iris fitted under IRIS_FIT_IOU (0.98-0.99 on every set so far) rides its
# eye: the eye's key, refined on the whole eye. So does one whose eye fits
# under EYE_SPLIT_IOU (0.94-0.98 on clean turns), the turned decomposition
# having split white and iris wrong: the white then rests on the iris's
# place in the picture (0.86-0.88 where a turn dropped half the white).
IRIS_FIT_IOU = 0.9
EYE_SPLIT_IOU = 0.9
HEAD_KEY_PAD = 60


def head_key(face_key, box, face, grid=13):
    """
    A backward lattice over `box` moving as the face key does on the whole (its
    affine part), read where the key draws the face (`face`: its front alpha);
    the lattice off the face holds nothing.
    """
    fx0, fy0, fx1, fy1 = face_key['box']
    g = face_key['grid']
    back = np.asarray(face_key['back'], np.float64).reshape(g * g, 2)
    yy, xx = np.meshgrid(np.linspace(fy0, fy1, g), np.linspace(fx0, fx1, g), indexing='ij')
    P = np.stack([xx.reshape(-1), yy.reshape(-1), np.ones(g * g)], 1)
    sx = np.clip(np.round(P[:, 0] + back[:, 0]).astype(int), 0, face.shape[1] - 1)
    sy = np.clip(np.round(P[:, 1] + back[:, 1]).astype(int), 0, face.shape[0] - 1)
    on = face[sy, sx] > 0.5
    if on.sum() >= 6:
        P, back = P[on], back[on]
    M, *_ = np.linalg.lstsq(P, back, rcond=None)
    x0, y0, x1, y1 = box
    yy, xx = np.meshgrid(np.linspace(y0, y1, grid), np.linspace(x0, x1, grid), indexing='ij')
    out = np.stack([xx.reshape(-1), yy.reshape(-1), np.ones(grid * grid)], 1) @ M
    return dict(box=[float(v) for v in box], grid=grid, back=[float(v) for v in out.reshape(-1)])


def big_headwear(dec):
    """The headwear layer's area over the face's when it is as big as BIG_HEADWEAR, else None."""
    if 'headwear' not in dec.layers or 'face' not in dec.layers:
        return None
    face = (dec.layers['face'][..., 3] > 0.5).sum()
    area = (dec.layers['headwear'][..., 3] > 0.5).sum()
    return area if face and area >= BIG_HEADWEAR * face else None


def is_hat(front, name):
    """
    Whether headwear layer `name` is a hat or a piece of one (its brim's front
    drawn apart): it, or a headwear layer it overlaps, is as big as
    BIG_HEADWEAR of the face. A clip is not.
    """
    if family_of(name) != 'headwear' or 'face' not in front.layers:
        return False
    face = (front.layers['face'][..., 3] > 0.5).sum()
    drawn = front.layers[name][..., 3] > 0.5
    for other in front.order:
        if family_of(other) != 'headwear':
            continue
        it = front.layers[other][..., 3] > 0.5
        if it.sum() >= BIG_HEADWEAR * face and (other == name or (it & drawn).any()):
            return True
    return False
# The neck is not taken from the turned drawings: each is lit its own way, and
# under the chin they patch into bands. The decomposition's own inpainting is
# one smooth cylinder of skin with the chin's shadow, which the neck's key
# carries up with the chin.
BAKED = {'back hair': 'back-hair', 'front hair': 'front-hair', 'ears-r': 'ears', 'ears-l': 'ears', 'ears': 'ears'}
# The front hair as locks (hair_locks.py): layers 'front hair-1'.., families
# 'front-hair:1'.., each fitted against the turned decompositions' whole front hair.
LOCK_LAYER = re.compile(r'front hair-(\d+)$')


def lock_family(name):
    m = LOCK_LAYER.match(name)
    return f'front-hair:{m.group(1)}' if m else None


def turned_names(family):
    """The layers that draw a family in a turned decomposition, which keeps its front hair whole."""
    return ['front hair'] if family.startswith('front-hair:') else FAMILIES[family]


# ---------------------------------------------------------------- layers

def drawn_box(layer):
    """The pixel box (xa, ya, xb, yb) a layer has any coverage in; None for an empty one.
    Outside it the layer leaves whatever it is drawn over as it was, to the bit."""
    a = layer[..., 3] > 0
    ys = np.flatnonzero(a.any(1))
    if not len(ys):
        return None
    xs = np.flatnonzero(a.any(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


class Decomposition:
    def __init__(self, path):
        self.psd = PSDImage.open(path)
        self.W, self.H = self.psd.size
        self.order = []
        self.layers = {}
        for layer in self.psd.descendants():
            if layer.is_group():
                continue
            canvas = np.zeros((self.H, self.W, 4), np.float32)
            image = np.asarray(layer.topil().convert('RGBA')).astype(np.float32) / 255
            y0, x0 = max(0, layer.top), max(0, layer.left)
            y1 = min(self.H, layer.top + image.shape[0]); x1 = min(self.W, layer.left + image.shape[1])
            canvas[y0:y1, x0:x1] = image[y0 - layer.top:y1 - layer.top, x0 - layer.left:x1 - layer.left]
            self.order.append(layer.name)
            self.layers[layer.name] = canvas

    def family(self, names):
        out = np.zeros((self.H, self.W, 4), np.float32)
        for name in self.order:
            if name in names:
                box = drawn_box(self.layers[name])
                if box is None:
                    continue
                xa, ya, xb, yb = box
                layer, part = self.layers[name][ya:yb, xa:xb], out[ya:yb, xa:xb]
                a = layer[..., 3]
                na = 1 - a
                for c in range(3):
                    part[..., c] = part[..., c] * na + layer[..., c] * a
                part[..., 3] = a + part[..., 3] * na
        return out

    def composite(self):
        out = np.ones((self.H, self.W, 3), np.float32)
        for name in self.order:
            box = drawn_box(self.layers[name])
            if box is not None:
                xa, ya, xb, yb = box
                out[ya:yb, xa:xb] = over(out[ya:yb, xa:xb], self.layers[name][ya:yb, xa:xb])
        return out

    def owner(self):
        top = np.full((self.H, self.W), len(self.order), np.int32)
        for i, name in enumerate(self.order):
            top[self.layers[name][..., 3] > 0.5] = i
        return np.array(list(self.order) + [''], dtype=object)[top]


# ---------------------------------------------------------------- lattices

def bilinear_weights(px, py, xs, ys):
    n = len(xs)
    gx = np.clip((px - xs[0]) / (xs[-1] - xs[0]) * (n - 1), 0, n - 1 - 1e-6)
    gy = np.clip((py - ys[0]) / (ys[-1] - ys[0]) * (n - 1), 0, n - 1 - 1e-6)
    i = np.floor(gx).astype(int); j = np.floor(gy).astype(int)
    tx = gx - i; ty = gy - j
    idx = np.stack([j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1], 1)
    w = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return idx, w


def sample(offsets, xs, ys, px, py):
    idx, w = bilinear_weights(px, py, xs, ys)
    return (offsets[idx, 0] * w).sum(1), (offsets[idx, 1] * w).sum(1)


def warp_forward(img, offsets, xs, ys):
    """Each pixel x lands at x + forward(x); resampled by inverting the lattice."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx, sy = xx.ravel().copy(), yy.ravel().copy()
    for _ in range(12):
        ox, oy = sample(offsets, xs, ys, sx, sy)
        sx = xx.ravel() - ox; sy = yy.ravel() - oy
    return remap(img, sx.reshape(H, W), sy.reshape(H, W))


# Channel by channel throughout: over (H, W, 3) numpy's inner loop is the three
# channels, a pixel at a time; over one channel's plane it is the whole plane.

def premultiplied(img):
    """A layer with its colours weighted by its coverage, as it is resampled."""
    pm = np.empty(img.shape, np.float32)
    a = img[..., 3]
    for c in range(3):
        np.multiply(img[..., c], a, out=pm[..., c], casting='same_kind')
    pm[..., 3] = a
    return pm


def unpremultiply(out):
    """A resampled layer's colours divided back by its coverage, in place: none where there is next to no coverage."""
    a = out[..., 3]
    den = np.where(a > 1e-4, a, np.float32(np.inf))
    for c in range(3):
        out[..., c] /= den
    return out


def over(rgb, layer):
    """layer drawn over rgb."""
    a = layer[..., 3]
    na = 1 - a
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = rgb[..., c] * na + layer[..., c] * a
    return out


def colour_gap(P, Q):
    """Per pixel, the mean absolute difference of two drawings' colours."""
    s = np.abs(P[..., 0] - Q[..., 0])
    s += np.abs(P[..., 1] - Q[..., 1])
    s += np.abs(P[..., 2] - Q[..., 2])
    s /= np.float32(3)
    return s


def remap(img, sx, sy, pm=None):
    """img drawn where (sx, sy) says each pixel comes from. pm: img premultiplied, when the caller keeps it."""
    if pm is None:
        pm = premultiplied(img)
    out = cv2.remap(pm, np.asarray(sx, np.float32), np.asarray(sy, np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return unpremultiply(out)


def metrics(P, Q):
    pa, qa = P[..., 3] > 0.5, Q[..., 3] > 0.5
    iou = (pa & qa).sum() / max(1, (pa | qa).sum())
    ep = cv2.Canny(pa.astype(np.uint8) * 255, 50, 150) > 0
    eq = cv2.Canny(qa.astype(np.uint8) * 255, 50, 150) > 0
    if not ep.any() or not eq.any():
        return dict(iou=float(iou), outline=float('inf'), outline95=float('inf'))
    dq = cv2.distanceTransform((~eq).astype(np.uint8), cv2.DIST_L2, 5)
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 5)
    return dict(iou=round(float(iou), 4), outline=round(float(0.5 * (dq[ep].mean() + dp[eq].mean())), 3),
                outline95=round(float(max(np.percentile(dq[ep], 95), np.percentile(dp[eq], 95))), 2))


def score(m):
    return m['outline'] + 0.1 * m['outline95']


# ---------------------------------------------------------------- fitting

def coarse_forward(A, B, grid, search_steps=()):
    """Forward lattice: centre and extent onto the reference's, dense flow for
    the rest, least squares with smoothness; optionally a coordinate search."""
    h, w = A.shape[:2]
    xs = np.linspace(0, w - 1, grid); ys = np.linspace(0, h - 1, grid)

    def frame(img):
        a = img[..., 3]
        yy, xx = np.nonzero(a > 0.5)
        m = a[yy, xx]
        c = np.array([(xx * m).sum() / m.sum(), (yy * m).sum() / m.sum()])
        ext = np.array([np.percentile(xx, 97) - np.percentile(xx, 3), np.percentile(yy, 97) - np.percentile(yy, 3)])
        return c, np.maximum(ext, 1)

    cA, eA = frame(A); cB, eB = frame(B)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    init = (cB + (pts - cA) * (eB / eA) - pts).astype(np.float32)
    A1 = warp_forward(A, init, xs, ys)

    def gray(img):
        rgb = img[..., :3] * img[..., 3:4] + 0.5 * (1 - img[..., 3:4])
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    dis.setFinestScale(0); dis.setPatchSize(12); dis.setPatchStride(3)
    dis.setGradientDescentIterations(30); dis.setVariationalRefinementIterations(20)
    fwd = dis.calc(gray(A1), gray(B), None)
    bwd = dis.calc(gray(B), gray(A1), None)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    back = cv2.remap(bwd, xx + fwd[..., 0], yy + fwd[..., 1], cv2.INTER_LINEAR)
    sel = (A1[..., 3] > 0.05) & (np.linalg.norm(fwd + back, axis=2) < 2.0)
    py, px = np.nonzero(sel)
    if len(px) < 50:
        py, px = np.nonzero(A1[..., 3] > 0.05)
    step = max(1, len(px) // 40000)
    px, py = px[::step], py[::step]
    qx, qy = px.astype(np.float32), py.astype(np.float32)
    for _ in range(10):
        ox, oy = sample(init, xs, ys, qx, qy)
        qx, qy = px - ox, py - oy
    ox, oy = sample(init, xs, ys, qx, qy)
    target = fwd[py, px] + np.stack([ox, oy], 1)
    idx, wts = bilinear_weights(qx, qy, xs, ys)
    n = grid * grid
    M = np.zeros((len(px), n), np.float32)
    np.put_along_axis(M, idx, wts, 1)
    M = np.vstack([M, laplacian(grid) * 0.5 * np.sqrt(len(px) / n)])
    offsets = np.zeros((n, 2), np.float32)
    for c in range(2):
        rhs = np.concatenate([target[:, c], np.zeros(M.shape[0] - len(px), np.float32)])
        offsets[:, c] = np.linalg.lstsq(M, rhs, rcond=None)[0]

    def cost(off):
        # Rendered through the inverse lattice: the forward warp itself is slow.
        P = full_backward(A, to_backward(off, xs, ys, grid * 2 - 1, w, h), pm)
        pa, qa = P[..., 3], B[..., 3]
        region = (pa > 0.02) | (qa > 0.02)
        return (np.abs(pa - qa)[region].mean() * 4 +
                (colour_gap(P, B) * np.minimum(pa, qa))[region].mean())

    if search_steps:
        pm = premultiplied(A)
        best = cost(offsets)
        for size in search_steps:
            for _ in range(2):
                improved = False
                for k in range(n):
                    for c in range(2):
                        for sign in (1, -1):
                            trial = offsets.copy(); trial[k, c] += sign * size
                            e = cost(trial)
                            if e < best - 1e-6:
                                best, offsets, improved = e, trial, True
                                break
                if not improved:
                    break
    return offsets, xs, ys


def laplacian(grid):
    n = grid * grid
    rows = []
    for j in range(grid):
        for i in range(grid):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < grid and j + dj < grid:
                    r = np.zeros(n, np.float32); r[j * grid + i] = -1; r[(j + dj) * grid + i + di] = 1
                    rows.append(r)
    return np.array(rows)


def to_backward(forward, fxs, fys, grid, w, h):
    """The backward lattice of a forward one: at each turned lattice point t, s - t with s + f(s) = t."""
    xs = np.linspace(0, w - 1, grid); ys = np.linspace(0, h - 1, grid)
    gx, gy = np.meshgrid(xs, ys)
    tx, ty = gx.ravel().astype(np.float32), gy.ravel().astype(np.float32)
    sx, sy = tx.copy(), ty.copy()
    for _ in range(30):
        ox, oy = sample(forward, fxs, fys, sx, sy)
        sx, sy = tx - ox, ty - oy
    return np.stack([sx - tx, sy - ty], 1).reshape(grid, grid, 2).astype(np.float32)


_GRID_MAPS = {}


def _grid_maps(h, w, grid, region):
    """Per pixel of the region, its place on the lattice (corner-aligned), cached."""
    key = (h, w, grid, region)
    # Parts of one direction are fitted on threads of their own, and the cache is theirs together.
    # No lock is held over it: a process forked while another thread held one (the Space fits a
    # front hair on a thread of the process that forks the whole fit's) would wait on it for good.
    # Looking a key up and putting one in are each one step to the interpreter; two threads that
    # both miss make the same maps, and the one that is put in last stays.
    maps = _GRID_MAPS.get(key)
    if maps is None:
        xa, ya, xb, yb = region
        cw, ch = (w - 1) / (grid - 1), (h - 1) / (grid - 1)
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        maps = (xx, yy, np.clip(xx / cw, 0, grid - 1).astype(np.float32),
                np.clip(yy / ch, 0, grid - 1).astype(np.float32))
        _GRID_MAPS[key] = maps
        if len(_GRID_MAPS) > 64:
            try:
                _GRID_MAPS.pop(next(iter(_GRID_MAPS)), None)
            except (RuntimeError, StopIteration):
                pass  # another thread put one in or took one out meanwhile: it goes next time
    return maps


def render_backward(A, back, region, cw=None, ch=None, pm=None):
    h, w = A.shape[:2]
    xx, yy, gx, gy = _grid_maps(h, w, back.shape[0], tuple(int(v) for v in region))
    o = cv2.remap(np.ascontiguousarray(back, np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return remap(A, xx + o[..., 0], yy + o[..., 1], pm)


def refine_backward(A, B, back, smooth=0.0005, steps=(8.0, 4.0, 2.0, 1.0, 0.5), rounds=4):
    """Coordinate descent on the lattice, many points at once: points three
    apart touch cells that do not overlap, so each of the nine classes moves
    together, judged on the cells around each point from one render.

    A trial moves only its class's points, and a point moves only the cells
    around it: a trial is drawn there alone, over the error the lattice had,
    and the error of the lattice a class leaves is put together from the
    trials its points took. The sums are the same running sums over the whole
    error either way, so the search goes exactly as when every trial was
    drawn whole."""
    grid = back.shape[0]
    h, w = A.shape[:2]
    cw, ch = (w - 1) / (grid - 1), (h - 1) / (grid - 1)
    Q = B
    # The pixel box of the cells around each lattice point.
    x0 = np.clip(((np.arange(grid) - 1) * cw).astype(int), 0, w)
    x1 = np.clip(((np.arange(grid) + 1) * cw + 1).astype(int), 0, w)
    y0 = np.clip(((np.arange(grid) - 1) * ch).astype(int), 0, h)
    y1 = np.clip(((np.arange(grid) + 1) * ch + 1).astype(int), 0, h)
    pm = premultiplied(A)
    xx, yy, gx, gy = _grid_maps(h, w, grid, (0, 0, w, h))

    def error(P, Q):
        pa, qa = P[..., 3], Q[..., 3]
        return np.abs(pa - qa) * 4 + colour_gap(P, Q) * np.minimum(pa, qa)

    # The boxes' sums are differences of the error's running sums, down the
    # columns and then along the rows. They are read only on the rows the
    # boxes start and end on, so only those rows are summed along: the same
    # float32 sums as over the whole picture.
    rows_read = np.unique(np.concatenate([y0, y1]))
    at_y0, at_y1 = np.searchsorted(rows_read, y0), np.searchsorted(rows_read, y1)

    def sums(E):
        down = E.cumsum(0)
        S = np.zeros((len(rows_read), w + 1), np.float64)
        below = rows_read > 0
        S[below, 1:] = down[rows_read[below] - 1].cumsum(1)
        return (S[at_y1][:, x1] - S[at_y0][:, x1] - S[at_y1][:, x0] + S[at_y0][:, x0])

    def smoothness(lattice):
        padded = np.pad(lattice, ((1, 1), (1, 1), (0, 0)), mode='edge')
        mean = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4
        return smooth * ((lattice - mean) ** 2).sum(2) * cw * ch

    # The error of the lattice as it stands, kept up as it moves.
    E = error(render_backward(A, back, (0, 0, w, h), cw, ch, pm), Q)
    # Only points with something to fit nearby take part.
    live = sums(E) > 0
    alpha = np.maximum(A[..., 3], Q[..., 3])
    S = np.zeros((h + 1, w + 1)); S[1:, 1:] = (alpha > 0.02).cumsum(0).cumsum(1)
    live |= (S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]) > 0

    # With cells under a pixel wide the boxes of points three apart overlap, and a trial cannot be
    # drawn or kept box by box: every trial, and the lattice after each class, is then drawn whole.
    whole = cw < 1 or ch < 1

    def bands(lo, hi, taking):
        """The pixel runs [lo, hi) of the lattice lines taking part, and where each starts when they are laid end to end."""
        runs, at = [], 0
        for k in np.nonzero(taking)[0]:
            if hi[k] > lo[k]:
                runs.append((int(lo[k]), int(hi[k]), at))
                at += int(hi[k] - lo[k])
        return runs

    classes = []
    for cj in range(3):
        for ci in range(3):
            mask = np.zeros((grid, grid), bool)
            mask[cj::3, ci::3] = True
            mask &= live
            if not mask.any():
                classes.append(None)
                continue
            rows, cols = ([(0, h, 0)], [(0, w, 0)]) if whole else (bands(y0, y1, mask.any(1)), bands(x0, x1, mask.any(0)))
            ry = np.concatenate([np.arange(a, b) for a, b, _ in rows])
            rx = np.concatenate([np.arange(a, b) for a, b, _ in cols])
            pick = np.ix_(ry, rx)
            classes.append((mask, rows, cols, np.ascontiguousarray(xx[pick]), np.ascontiguousarray(yy[pick]),
                            np.ascontiguousarray(gx[pick]), np.ascontiguousarray(gy[pick]), np.ascontiguousarray(Q[pick])))

    stood = None
    for step in steps:
        for _ in range(rounds):
            moved = 0
            for cls in classes:
                if cls is None:
                    continue
                mask, rows, cols, sxx, syy, sgx, sgy, sQ = cls
                if stood is None:
                    # As the lattice stands: the same for the next class too when this one moves nothing.
                    stood = sums(E)
                base = stood + smoothness(back)
                best = base.copy()
                best_move = np.zeros((grid, grid, 2), np.float32)
                took = np.full((grid, grid), -1, int)
                trials = []
                for c in range(2):
                    for sign in (1, -1):
                        trial = back.copy()
                        trial[..., c][mask] += sign * step
                        o = cv2.remap(np.ascontiguousarray(trial, np.float32), sgx, sgy, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
                        part = error(remap(A, sxx + o[..., 0], syy + o[..., 1], pm), sQ)
                        Et = E.copy()
                        for ya, yb, ty in rows:
                            for xa, xb, tx in cols:
                                Et[ya:yb, xa:xb] = part[ty:ty + yb - ya, tx:tx + xb - xa]
                        cost = sums(Et) + smoothness(trial)
                        better = mask & (cost < best - 1e-6)
                        best[better] = cost[better]
                        best_move[better] = 0
                        best_move[..., c][better] = sign * step
                        took[better] = len(trials)
                        trials.append(Et)
                changed = mask & (best < base - 1e-6)
                if changed.any():
                    back[changed] += best_move[changed]
                    moved += int(changed.sum())
                    if whole:
                        E = error(render_backward(A, back, (0, 0, w, h), cw, ch, pm), Q)
                    else:
                        for j, i in zip(*np.nonzero(changed)):
                            E[y0[j]:y1[j], x0[i]:x1[i]] = trials[took[j, i]][y0[j]:y1[j], x0[i]:x1[i]]
                    stood = None
            if moved == 0:
                break
    return back


def full_backward(A, back, pm=None):
    grid = back.shape[0]
    h, w = A.shape[:2]
    return render_backward(A, back, (0, 0, w, h), (w - 1) / (grid - 1), (h - 1) / (grid - 1), pm)


def fit_family(front, turned, names, family, log):
    A = front.family(names)
    B = turned.family(names)
    if (A[..., 3] > 0.5).sum() < 150 or (B[..., 3] > 0.5).sum() < 150:
        return None
    ys_, xs_ = np.nonzero((A[..., 3] > 0.05) | (B[..., 3] > 0.05))
    pad = 24
    x0, y0 = max(0, xs_.min() - pad), max(0, ys_.min() - pad)
    x1, y1 = min(front.W - 1, xs_.max() + pad), min(front.H - 1, ys_.max() + pad)
    A = np.ascontiguousarray(A[y0:y1 + 1, x0:x1 + 1]); B = np.ascontiguousarray(B[y0:y1 + 1, x0:x1 + 1])
    h, w = A.shape[:2]
    t0 = time.time()
    if family == 'front-hair':
        # The turned drawing redraws the locks: a low-order warp searched whole.
        forward, fxs, fys = coarse_forward(A, B, FRONT_HAIR_GRID, search_steps=(6.0, 3.0, 1.5))
        back = to_backward(forward, fxs, fys, COARSE_GRID, w, h)
        chosen = metrics(full_backward(A, back), B)
    else:
        forward, fxs, fys = coarse_forward(A, B, COARSE_GRID)
        grid = GRID.get(family, COARSE_GRID)
        seed = to_backward(forward, fxs, fys, grid, w, h)
        seed_m = metrics(full_backward(A, seed), B)
        back = refine_backward(A, B, seed.copy())
        chosen = metrics(full_backward(A, back), B)
        if score(seed_m) < score(chosen):
            back, chosen = seed, seed_m
    log(f'{family:11s} {chosen} ({time.time() - t0:.0f}s)')
    return dict(box=[float(x0), float(y0), float(x1), float(y1)], grid=int(back.shape[0]),
                back=[float(v) for v in back.reshape(-1)], fit=chosen)


# ---------------------------------------------------------------- accessories

def picture_distance(rgb, picture):
    """Per pixel, how far a drawing is from the picture (RGB distance, 0..441)."""
    return np.linalg.norm(rgb - picture, axis=-1) * 255


def composite_of(front, names):
    """
    The given layers drawn back to front over white: RGB, which of them is on
    top (its index in front.order, -1 where none), and their alpha together.
    """
    names = set(names)
    rgb = np.ones((front.H, front.W, 3), np.float32)
    top = np.full((front.H, front.W), -1, np.int32)
    alpha = np.zeros((front.H, front.W), np.float32)
    for i, name in enumerate(front.order):
        if name in names:
            box = drawn_box(front.layers[name])
            if box is None:
                continue
            xa, ya, xb, yb = box
            layer = front.layers[name][ya:yb, xa:xb]
            rgb[ya:yb, xa:xb] = over(rgb[ya:yb, xa:xb], layer)
            top[ya:yb, xa:xb][layer[..., 3] > 0.5] = i
            alpha[ya:yb, xa:xb] = np.maximum(alpha[ya:yb, xa:xb], layer[..., 3])
    return rgb, top, alpha


# The importer's own thresholds (Myriad psdReconciliation): art is this far
# (RGB distance) from a flat background; a layer showing art this far from the
# illustration's holds different art; pieces smaller than this are fringe.
BACKGROUND_DISTANCE = 28
MISMATCH_DISTANCE = 98
MIN_MISSING_AREA = 400


def placing(sw, sh, W, H):
    """Where a sw x sh picture lies on the W x H canvas: (x, y, w, h)."""
    scale = min(W / sw, H / sh)
    w, h = min(W, int(np.floor(sw * scale + 0.5))), min(H, int(np.floor(sh * scale + 0.5)))
    return (W - w) // 2, (H - h) // 2, w, h


def placed_illustration(path, W, H):
    """
    An illustration where its decomposition put it: scaled by one factor to fit
    the canvas and centred (See-through's fit_pad_resize). Returns RGB in 0..1
    over white, and where it has art: its alpha, or else its distance from the
    background colour read off its border.
    """
    img = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32) / 255
    sh, sw = img.shape[:2]
    x, y, w, h = placing(sw, sh, W, H)
    interpolation = cv2.INTER_AREA if w * h < sw * sh else cv2.INTER_LINEAR
    img = cv2.resize(img, (w, h), interpolation=interpolation) if (w, h) != (sw, sh) else img
    rgb = np.ones((H, W, 3), np.float32)
    art = np.zeros((H, W), bool)
    a = img[..., 3:4]
    rgb[y:y + h, x:x + w] = img[..., :3] * a + (1 - a)
    if (a < 0.5).mean() > 0.02:
        art[y:y + h, x:x + w] = a[..., 0] > 0.3
    else:
        border = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]])
        background = np.median(border, 0)
        art[y:y + h, x:x + w] = np.linalg.norm(img[..., :3] - background, axis=-1) * 255 > BACKGROUND_DISTANCE
    return rgb, art


def missing_pieces(front, rgb, art):
    """
    Pieces of the head the front picture has and no front layer does: art no
    layer covers, or covers with other art (an earring the decomposition drew
    as hair). Myriad's import lifts these from the illustration as they are.
    """
    alpha = np.zeros((front.H, front.W), np.float32)
    for name in front.order:
        a = front.layers[name][..., 3]
        alpha = a + alpha * (1 - a)
    covered = cv2.dilate((alpha > 0.3).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    other = np.linalg.norm(front.composite() - rgb, axis=-1) * 255 > MISMATCH_DISTANCE
    miss = cv2.morphologyEx((art & (~covered | other)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # The head itself; back hair long enough to reach the waist would take in
    # the body (an obi the decomposition left out is not on the head).
    head = np.zeros((front.H, front.W), bool)
    for name in front.order:
        if name.split('-')[0] in ('face', 'front hair', 'ears', 'headwear', 'earwear'):
            head |= front.layers[name][..., 3] > 0.3
    if not head.any() or not miss.any():
        return []
    ys, xs = np.nonzero(head)
    zone = (xs.min() - 40, ys.min() - 40, xs.max() + 40, ys.max() + 40)
    # What hangs from the hair reaches out of that (a bow with its ribbons):
    # it is the head's too when it touches the head or the back hair above the
    # chin and is mostly above the chin (Myriad's import mounts it so).
    face = front.layers.get('face')
    chin = np.nonzero(face[..., 3] > 0.5)[0].max() if face is not None and (face[..., 3] > 0.5).any() else front.H
    held = head.copy()
    if 'back hair' in front.layers:
        held[:chin] |= front.layers['back hair'][:chin, :, 3] > 0.3
    held = cv2.dilate(held.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cv2.dilate(miss, np.ones((9, 9), np.uint8)))
    pieces = []
    for k in range(1, n):
        cx, cy = cents[k]
        inside = zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]
        if not inside and not (cy < chin and (held & (lab == k)).any()):
            continue
        mask = (lab == k) & (miss > 0)
        if mask.sum() >= MIN_MISSING_AREA:
            pieces.append(mask)
    return pieces


def accessory_pieces(front):
    pieces = []
    for name in front.order:
        if name.split('-')[0] not in ACCESSORIES:
            continue
        a = (front.layers[name][..., 3] > 0.3).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(a, np.ones((9, 9), np.uint8)))
        if n < 2:
            continue
        big = stats[1:, 4].max()
        for k in range(1, n):
            if stats[k, 4] >= big * 0.05:
                pieces.append(((lab == k) & (a > 0), name))
    return pieces


# A piece rides what holds it (an earring the ear, a clip the hair): it is
# looked for this far around where that host's key carries it (a share of the
# piece's size, at least ACCESSORY_REACH px), and stays there when nothing in
# reach looks like it (mean squared colour error per pixel over this). The
# reach is what keeps a match from the wrong piece (an earring found on the
# other ear matched at 0.05); a right one foreshortened by the turn can match
# at 0.1 (a hair clip on the far side).
ACCESSORY_REACH = 30
ACCESSORY_REACH_SHARE = 0.5
ACCESSORY_MATCH_ERROR = 0.12
# An earring's hook lies within this many px of the ear.
EAR_HOOK_REACH = 15
# A piece of the outfit rides the neck when this share of its rim is the neck.
ACCESSORY_NECK_SHARE = 0.1


# Pieces this close are one accessory (a hairpin and the tassels the
# decomposition dropped, which the import recovers on their own): they move
# as one. Matched apart, each lands a little elsewhere and the lattice
# between them smears the accessory.
ACCESSORY_GROUP_GAP = 12


def group_pieces(front, pieces):
    """
    Pieces (mask, earring) that touch within ACCESSORY_GROUP_GAP, merged, with
    the host of each (accessory_host). Pieces of the outfit stay apart.
    earring: True for a drawn earring, False for a drawn hair ornament, None
    for a recovered piece; a group with a drawn hair ornament is not an
    earring.
    """
    hosts = [accessory_host(front, mask, earring) for mask, earring in pieces]
    worn = [piece for piece, host in zip(pieces, hosts) if host is not None]
    outfit = [piece for piece, host in zip(pieces, hosts) if host is None]
    if len(worn) >= 2:
        k = 2 * (ACCESSORY_GROUP_GAP // 2) + 1
        near = np.zeros(worn[0][0].shape, np.uint8)
        for mask, _ in worn:
            near |= cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8))
        _, lab = cv2.connectedComponents(near)
        groups = {}
        for mask, earring in worn:
            g = int(np.bincount(lab[mask]).argmax())
            groups[g] = (groups[g][0] | mask, joined(groups[g][1], earring)) if g in groups else (mask, earring)
        worn = list(groups.values())
        hosts = [accessory_host(front, mask, earring) for mask, earring in worn] + [None] * len(outfit)
    else:
        hosts = [host for host in hosts if host is not None] + [None] * len(outfit)
    return worn + outfit, hosts


def hangs_from_ear(front, mask):
    """Whether a piece hangs from an ear: the top of it (the hook) is at the ear."""
    ears = np.zeros((front.H, front.W), np.uint8)
    for name in FAMILIES['ears']:
        if name in front.layers:
            ears |= (front.layers[name][..., 3] > 0.3).astype(np.uint8)
    if not ears.any():
        return False
    ys, _ = np.nonzero(mask)
    top = mask.copy()
    top[int(ys.min() + 0.15 * (ys.max() - ys.min() + 1)):] = False
    near = cv2.dilate(ears, np.ones((2 * EAR_HOOK_REACH + 1, 2 * EAR_HOOK_REACH + 1), np.uint8)) > 0
    return (top & near).sum() >= 10


def joined(a, b):
    """The earring flag of two pieces as one: a drawn hair ornament wins, then a drawn earring."""
    if a is False or b is False:
        return False
    return True if a or b else None


def accessory_host(front, mask, earring=None):
    """
    The ear for an earring that hangs from it; else the part
    around a piece the most (its rim's owners), which it rides; the face if
    only the background is around it. When the body is around it the
    most it is part of the outfit: on the neck (a choker's charm) it rides the
    neck, elsewhere (None) it stays put.
    """
    if earring is not False and hangs_from_ear(front, mask):
        return 'ears'
    owner = front.owner()
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~mask
    counts, body = {}, 0
    for name in owner[ring]:
        family = family_of(name) if name else None
        if family and family not in ACCESSORIES:
            counts[family] = counts.get(family, 0) + 1
        elif name and not family and name.split('-')[0] not in ACCESSORIES:
            body += 1
    if body > sum(counts.values()):
        neck = {f: counts.get(f, 0) for f in ('neckwear', 'neck')}
        if sum(neck.values()) < ACCESSORY_NECK_SHARE * ring.sum():
            return None
        # Drawn over the neckwear (a choker's charm the decomposition drew in both), it rides the neckwear.
        if 'neckwear' in front.layers and (front.layers['neckwear'][..., 3][mask] > 0.5).mean() >= 0.3:
            return 'neckwear'
        return max(neck, key=neck.get)
    return max(counts, key=counts.get) if counts else 'face'


# Under a clip the decomposition did not draw (the import recovers it from the
# illustration) the hair it sits on has a hole with the face's skin under it;
# when the clip moves on its own key the hole comes out as a patch of skin. The
# hair is filled in under it from the hair around (inpainting), over at most
# this much of the piece's rim's width.
UNDER_PIECE_RADIUS = 6


# A decomposition can order an accessory under what it sits on (a clip drawn
# under the bun it holds): the picture shows it on top. Myriad's import then
# erases the hair over it, and when the hair and the clip turn by their own
# keys the erased hole comes out. The part of the accessory the picture shows
# on top (its colour within BURIED_MATCH of the picture, the composite past
# MISMATCH_DISTANCE from it) is moved to a layer of its own over the others,
# whole (its holes filled) and coloured as the picture shows it.
BURIED_MATCH = 40


RAISED_INSET = 4


def raise_buried_accessories(front, picture, log):
    """Moves the parts of accessory layers the picture shows on top to a layer over the others."""
    owner = front.owner()
    composite = front.composite()
    for name in list(front.order):
        if name.split('-')[0] not in ACCESSORIES:
            continue
        layer = front.layers[name]
        own = picture_distance(layer[..., :3], picture) < BURIED_MATCH
        off = picture_distance(composite, picture) > MISMATCH_DISTANCE
        buried = (layer[..., 3] > 0.5) & (owner != name) & own & off
        buried = cv2.morphologyEx(buried.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(buried, np.ones((9, 9), np.uint8)))
        keep = np.isin(lab, [k for k in range(1, n) if (buried * (lab == k)).sum() >= MIN_MISSING_AREA])
        if not keep.any():
            continue
        # The whole of the drawing there, its soft edge too, and what it encloses.
        part = keep & (layer[..., 3] > 0)
        _, gaps = cv2.connectedComponents((~part).astype(np.uint8))
        outside = np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))
        part |= ~np.isin(gaps, outside)
        raised = np.zeros_like(layer)
        raised[part, :3] = picture[part]
        raised[part, 3] = np.where(layer[part, 3] > 0, np.maximum(layer[part, 3], 0.0), 1.0)
        inner = cv2.erode(part.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        raised[inner, 3] = 1.0
        # What stays runs on beneath the whole raised part, short of the raised
        # part's other edges (by RAISED_INSET px, where what lies under it shows
        # through its soft rim): where the two part on a nod or a tilt, however
        # far, the seam shows the part, not what is behind it. It takes the
        # raised part's colours there (the picture's), not the decomposition's
        # guess.
        # Given back when the edges are finished (finish_edges).
        rest = (layer[..., 3] > 0.5) & ~part
        inset = np.ones((2 * RAISED_INSET + 1, 2 * RAISED_INSET + 1), np.uint8)
        other = ~part & ~rest
        beneath = part & ~(cv2.dilate(other.astype(np.uint8), inset) > 0)
        finishing(front).append((name, beneath, raised[beneath, :3].copy(), np.ones(int(beneath.sum()), np.float32), None))
        layer[part, 3] = 0
        # Numbered, as Myriad reads a further drawing of the same part.
        number = 2
        while f'{name.split("-")[0]}-{number}' in front.layers:
            number += 1
        new = f'{name.split("-")[0]}-{number}'
        front.layers[new] = raised
        front.order.append(new)
        log(f'raised {int(part.sum())} px of {name} over the layers that covered it')


# A decomposition redraws an ornament: a choker's star comes out smaller,
# with a smudge for a facet. Near an ornament (RESTORE_REACH px around it) the
# picture says what the ornament is at rest: where it differs from what the
# other layers show there (by RESTORE_DIFFERENT, or RESTORE_DIFFERENT_DRAWN
# where the decomposition drew the ornament), it is the ornament, taken as
# the picture has it; where it does not, the ornament has none.
RESTORE_LAYERS = ('headwear', 'earwear', 'neckwear')
RESTORE_REACH = 6
RESTORE_DIFFERENT = 40
RESTORE_DIFFERENT_DRAWN = 15
RESTORE_AREA = (0.5, 2.0)
RESTORE_HOLE = 0.2
# An ornament can be drawn hidden under the parts over it (a hat's opening
# drawn whole, flat, behind the face and hair): the picture shows those parts
# there, nearer their drawing than the ornament's over most of it (under
# HIDDEN_SHARE; 0-0.05 on hats, where a necklace the decomposition put under
# the shirt, which the picture has on top, is 0.64-0.88). Where the picture
# differs from them there, the decomposition drew them otherwise (an eye
# redrawn, the seams between locks): no evidence of the ornament, and taken
# from the picture an eye rides on the hat as the head turns. There (seams
# closed up to RESTORE_SEAM) the ornament is the picture only where that is
# nearer the ornament as it shows around (RESTORE_AROUND) than the parts over
# it (COVER_AROUND): its brim between the locks.
HIDDEN_SHARE = 0.5
RESTORE_SEAM = 25
RESTORE_AROUND = 31
COVER_AROUND = 15


def colour_around(rgb, alpha, k):
    """Each pixel's colour of what `alpha` draws around it (a Gaussian over k px), and how much is drawn there."""
    weight = cv2.GaussianBlur(alpha, (k, k), 0)
    return cv2.GaussianBlur(rgb * alpha[..., None], (k, k), 0) / np.maximum(weight, 1e-4)[..., None], weight


def hidden_ornament(front, name, picture, near):
    """
    Where `name` (within `near`) lies hidden under the layers over it, and of
    that where the picture is nearer `name` as it shows around than them.
    """
    layer = front.layers[name]
    rgb, _, alpha = composite_of(front, front.order[front.order.index(name) + 1:])
    seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (RESTORE_SEAM, RESTORE_SEAM))
    covered = (cv2.morphologyEx((alpha > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, seam) > 0) & near
    hidden = np.zeros_like(covered)
    if not covered.any():
        return hidden, hidden
    # Drawn over white: their own colour is (rgb - (1 - alpha)) / alpha.
    own = (rgb - (1 - alpha[..., None])) / np.maximum(alpha, 1e-3)[..., None]
    theirs = picture_distance(layer[..., :3], picture) >= picture_distance(own, picture)
    under = (layer[..., 3] > 0.3) & (alpha > 0.9)
    n, parts = cv2.connectedComponents(covered.astype(np.uint8))
    for k in range(1, n):
        part = parts == k
        if (part & under).any() and theirs[part & under].mean() > 1 - HIDDEN_SHARE:
            hidden |= part
    if not hidden.any():
        return hidden, hidden
    cover, _ = colour_around(own, alpha, COVER_AROUND)
    shown, weight = colour_around(layer[..., :3], layer[..., 3] * ~covered, RESTORE_AROUND)
    nearer = hidden & (weight > 0.02) & (picture_distance(shown, picture) < picture_distance(cover, picture))
    return hidden, nearer


# An ornament taken from the picture by a cut mask keeps, on its rim, the
# picture's blend of it and what lies under it: a pale halo over the page or a
# pale part, a dark one over dark hair, and a stair of hard steps as it moves.
# On the rim (MATTE_RIM px either side of the cut) the picture is read as the
# ornament's own colour as it shows just inside, over what lies under it there:
# how much of each gives the rim's alpha, and the rim takes the ornament's
# colour. Where the two colours are too alike to tell apart (closer than
# MATTE_CONTRAST), the cut stays; so it does along another piece of the same
# part (a hat's brim raised over the hair): two soft edges laid together let
# what is under both show through the seam.
MATTE_RIM = 1
MATTE_CONTRAST = 0.08


def matte_rim(art, picture, under, kin):
    """
    The rim of `art` with the alpha and colour the picture shows there over
    `under`, away from `kin` (where another piece of the part is drawn): the
    rim set, its colours and its alphas.
    """
    k = 2 * MATTE_RIM + 1
    inner = cv2.erode(art.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    rim = (cv2.dilate(art.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~inner
    own, weight = colour_around(picture, inner.astype(np.float32), 2 * k + 1)
    span = own - under
    reach = (span * span).sum(-1)
    alpha = np.clip(((picture - under) * span).sum(-1) / np.maximum(reach, 1e-6), 0, 1)
    seam = cv2.dilate(kin.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    sure = rim & ~seam & (weight > 0.05) & (reach > MATTE_CONTRAST ** 2)
    return sure, own[sure], alpha[sure]


def enclosed_by(art):
    """What `art` encloses: its holes, each under RESTORE_HOLE of its area."""
    n, gaps, stats, _ = cv2.connectedComponentsWithStats((~art).astype(np.uint8))
    border = set(np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]])))
    return np.isin(gaps, [g for g in range(1, n) if g not in border and stats[g, 4] < RESTORE_HOLE * art.sum()])


def restore_ornaments(front, picture, log):
    """Redraws each ornament layer as the picture shows it at rest."""
    report = {}
    for name in list(front.order):
        if name.split('-')[0] not in RESTORE_LAYERS:
            continue
        layer = front.layers[name]
        drawn = layer[..., 3] > 0.3
        if drawn.sum() < 50:
            continue
        k = 2 * RESTORE_REACH + 1
        near = cv2.dilate(drawn.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        under, _, _ = composite_of(front, [n for n in front.order if n != name])
        differs = picture_distance(under, picture)
        # Where the decomposition drew it, slight evidence will do (a pale gold on pale skin).
        art = near & ((differs > RESTORE_DIFFERENT) | (drawn & (differs > RESTORE_DIFFERENT_DRAWN)))
        art = cv2.morphologyEx(art.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        # What the ornament encloses is the ornament (a highlight as pale as the skin under it).
        art |= enclosed_by(art)
        # Beyond its drawing the picture differs from the other layers also
        # where the decomposition redrew them (the strands of hair around an
        # earring). An earring swings on its own, and hair taken as it swings
        # off the hair: there it is the picture only where that is nearer the
        # earring as it shows around than what lies under it, or what the rest
        # of it encloses. An ornament that goes with the head keeps all of it
        # (the rest as the picture has it; a moon's pearl as pale as the hair).
        if name.split('-')[0] == 'earwear':
            mine, _ = colour_around(layer[..., :3], drawn.astype(np.float32), RESTORE_AROUND)
            theirs, _ = colour_around(under, (~drawn).astype(np.float32), RESTORE_AROUND)
            kept = art & (drawn | (picture_distance(mine, picture) <= picture_distance(theirs, picture)))
            art &= kept | enclosed_by(kept)
        hidden, nearer = hidden_ornament(front, name, picture, near)
        if (art & hidden & ~nearer).any():
            kept = cv2.morphologyEx((art & nearer).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            art = (art & ~hidden) | kept
        # What lies hidden says nothing of how much of it the picture shows.
        ratio = (art & ~hidden).sum() / max((drawn & ~hidden).sum(), 1)
        if not RESTORE_AREA[0] <= ratio <= RESTORE_AREA[1]:
            continue
        layer[art, :3] = picture[art]
        layer[art, 3] = 1.0
        layer[near & ~art, 3] = 0.0
        kin = np.any([front.layers[n][..., 3] > 0.5 for n in front.order
                      if n != name and n.split('-')[0] == name.split('-')[0]] + [np.zeros_like(art)], 0)
        sure, rgb, alpha = matte_rim(art, picture, under, kin & ~art)
        finishing(front).append((name, sure, rgb, alpha, layer[sure, 3].copy()))
        report[name] = round(float(ratio), 2)
    log(f'ornaments redrawn from the picture {report}')
    return report


def fill_under_piece(front, mask, family, log):
    """
    Fills the hair a piece riding `family` sits on where it has a hole under
    the piece. Under a clip on the back hair the decomposition paints the
    scalp's flat guess, not a hole: all of it is hidden at rest, so all of it
    is drawn again from the hair around. What of the piece hangs past the back
    hair (a ribbon's tails) has no hair under it: filled, it would swing out
    from under the ribbon as a ribbon of hair.
    """
    names = [n for n in front.order if (family_of(n) or '').split(':')[0] == family]
    if not names or family not in ('front-hair', 'back-hair'):
        return 0
    # The layer around the piece the most.
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~mask
    name = max(names, key=lambda n: (front.layers[n][..., 3][ring] > 0.5).sum())
    layer = front.layers[name]
    bare = layer[..., 3] < 0.5
    if family == 'front-hair':
        hole = mask & bare
    else:
        # A bare part under the piece that runs out to bare ground beside it is past the hair, not a hole in it.
        _, parts = cv2.connectedComponents(bare.astype(np.uint8), connectivity=8)
        past = np.isin(parts, np.unique(parts[bare & ~mask]))
        hole = mask & ~(bare & past)
    if hole.sum() < 50 or (layer[..., 3][ring] > 0.5).mean() < 0.5:
        return 0
    # Around the piece, every transparent pixel is unknown, so only the hair itself
    # is read (a transparent pixel's colour is black: read, it darkens the fill).
    ys, xs = np.nonzero(mask)
    pad = 8 * UNDER_PIECE_RADIUS
    y0, y1 = max(0, ys.min() - pad), min(front.H, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(front.W, xs.max() + 1 + pad)
    part = layer[y0:y1, x0:x1]
    rgb = (np.clip(part[..., :3], 0, 1) * 255).astype(np.uint8)
    unknown = (part[..., 3] < 0.5) | hole[y0:y1, x0:x1]
    filled = cv2.inpaint(rgb, unknown.astype(np.uint8), UNDER_PIECE_RADIUS, cv2.INPAINT_TELEA)
    inside = hole[y0:y1, x0:x1]
    part[inside, :3] = filled[inside].astype(np.float32) / 255
    part[inside, 3] = 1.0
    log(f'filled {hole.sum()} px of {name} under a piece')
    return int(hole.sum())


def match_piece(mask, front_rgb, turned_rgb, side, earring, center=None):
    """
    Where a piece went in the turned picture: the best match of its drawing,
    squeezed or widened as the turn foreshortens it, near `center` (where its
    host's key carries it); at `center` itself when nothing near looks like it.
    Which side of the head turns away differs between generated pictures (b00:
    a bun clip right of the face widened to 1.15 on plus, and matched only
    narrowed it took the pink of the ear), so a piece may do either.
    """
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    tmpl = front_rgb[y0:y1, x0:x1].astype(np.float32)
    m = mask[y0:y1, x0:x1].astype(np.float32)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if side in ('plus', 'minus'):
        squeeze = (0.85, 1.05) if earring else (0.6, 1.15)
        reach = (260, 120)
    else:
        squeeze, reach = (0.9, 1.1), (30, 90)
    if center is not None:
        r = max(ACCESSORY_REACH, ACCESSORY_REACH_SHARE * max(x1 - x0, y1 - y0))
        reach = (r, r)
        cx, cy = center
    H, W = turned_rgb.shape[:2]
    best = None
    for s in np.linspace(0.85, 1.1, 6):
        for q in np.linspace(squeeze[0], squeeze[1], 10):
            tw, th = max(4, int((x1 - x0) * s * q)), max(4, int((y1 - y0) * s))
            t = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
            sx0, sy0 = int(max(0, cx - tw / 2 - reach[0])), int(max(0, cy - th / 2 - reach[1]))
            sx1, sy1 = int(min(W, cx + tw / 2 + reach[0])), int(min(H, cy + th / 2 + reach[1]))
            region = turned_rgb[sy0:sy1, sx0:sx1].astype(np.float32)
            if region.shape[0] < th or region.shape[1] < tw:
                continue
            r = cv2.matchTemplate(region, t, cv2.TM_SQDIFF, mask=np.repeat(mk[..., None], 3, 2)) / max(1.0, mk.sum())
            _, _, mn, _ = cv2.minMaxLoc(r)
            if best is None or r[mn[1], mn[0]] < best[0]:
                best = (r[mn[1], mn[0]], s, q, sx0 + mn[0] + tw / 2, sy0 + mn[1] + th / 2)
    source = ((x0 + x1) / 2, (y0 + y1) / 2)
    if best is None or (center is not None and best[0] > ACCESSORY_MATCH_ERROR):
        return dict(source=source, target=(float(cx), float(cy)), scale=1.0, squeeze=1.0,
                    box=(int(x0), int(y0), int(x1), int(y1)), matched=False,
                    error=None if best is None else float(best[0]))
    error, s, q, tx, ty = best
    return dict(source=source, target=(tx, ty), scale=float(s), squeeze=float(q),
                box=(int(x0), int(y0), int(x1), int(y1)), matched=True, error=float(error))


def accessory_lattice(found, grid=25):
    """Backward lattice over where the pieces went: each turned point comes from its piece, undone."""
    tos = []
    for g in found:
        bx0, by0, bx1, by1 = g['box']
        hw = (bx1 - bx0) / 2 * g['scale'] * g['squeeze']; hh = (by1 - by0) / 2 * g['scale']
        tos.append((g['target'][0] - hw, g['target'][1] - hh, g['target'][0] + hw, g['target'][1] + hh))
    tos = np.array(tos)
    x0, y0 = tos[:, 0].min() - 20, tos[:, 1].min() - 20
    x1, y1 = tos[:, 2].max() + 20, tos[:, 3].max() + 20
    back = []
    for y in np.linspace(y0, y1, grid):
        for x in np.linspace(x0, x1, grid):
            d = [max(0, b[0] - x, x - b[2]) ** 2 + max(0, b[1] - y, y - b[3]) ** 2 for b in tos]
            g = found[int(np.argmin(d))]
            sx = g['source'][0] + (x - g['target'][0]) / (g['scale'] * g['squeeze'])
            sy = g['source'][1] + (y - g['target'][1]) / g['scale']
            back += [float(sx - x), float(sy - y)]
    return dict(box=[float(x0), float(y0), float(x1), float(y1)], grid=grid, back=back)


# A closed mouth is a short line in a turned drawing: no fit of its shape holds
# (IoU ~0.2), and without a key it rides the face's surface, which carries it
# 20-35 px short of where the turned drawings put it at 30 degrees. It lies
# deeper than the face's surface and less deep than the nose's tip: halfway
# between where their keys carry it is where the drawings have it (within 2-11
# px on the 2026-10-10 figure). Its width shrinks as the drawings have it.
MOUTH_FIT_IOU = 0.6
MOUTH_TRUST = 25          # px: a turned decomposition's mouth this near the midpoint is believed
MOUTH_MIN_PIXELS = 30
MOUTH_SQUEEZE = (0.7, 1.1)


def place_mouth(front, turned, keys, log):
    """Keys the mouth by where it goes on each side its shape could not be fitted."""
    if 'mouth' not in front.layers or 'face' not in keys or 'nose' not in keys:
        return
    alpha = front.layers['mouth'][..., 3] > 0.5
    if alpha.sum() < MOUTH_MIN_PIXELS:
        return
    ys, xs = np.nonzero(alpha)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    width = box[2] - box[0]
    placed = {}
    for side, t in turned.items():
        own = keys.get('mouth', {}).get(side)
        if own is not None and (own.get('fit') or {}).get('iou', 0) >= MOUTH_FIT_IOU:
            continue
        face, nose = keys['face'].get(side), keys['nose'].get(side)
        if face is None or nose is None:
            continue
        fx, fy = turned_position(face, np.float32([cx]), np.float32([cy]))
        nx, ny = turned_position(nose, np.float32([cx]), np.float32([cy]))
        target = ((float(fx[0]) + float(nx[0])) / 2, (float(fy[0]) + float(ny[0])) / 2)
        squeeze = 1.0
        drawn = t.layers.get('mouth')
        if drawn is not None and (drawn[..., 3] > 0.5).sum() >= MOUTH_MIN_PIXELS:
            ty_, tx_ = np.nonzero(drawn[..., 3] > 0.5)
            seen = ((tx_.min() + tx_.max() + 1) / 2, (ty_.min() + ty_.max() + 1) / 2)
            if np.hypot(seen[0] - target[0], seen[1] - target[1]) <= MOUTH_TRUST:
                target = (float(seen[0]), float(seen[1]))
                squeeze = float(np.clip((tx_.max() - tx_.min() + 1) / width, *MOUTH_SQUEEZE))
        key = accessory_lattice([dict(source=(cx, cy), target=target, scale=1.0, squeeze=squeeze, box=box, matched=True)])
        keys.setdefault('mouth', {})[side] = key
        placed[side] = (round(target[0]), round(target[1]), round(squeeze, 2))
    if placed:
        log(f'mouth placed {placed}')


# The face is skin: fitted on its outline, the inside of its key follows only
# the lattice's smoothness. Raised, a face foreshortens: the oc-witch eyes,
# nose and mouth rose 55-80 px in the turned drawing where the face key moved
# them 0-16 px (the nose came to 12 px under the eyes from 37). The nose and
# mouth, too small to key, turn with the face and stayed down; the eyes, keyed,
# rose off the face, and the face's own drawing under them (lash shadows) was
# left on the cheeks. So on a nod the features say where the inside goes: the
# eyes by their keys, the nose, mouth and brows where the turned decomposition
# has them (FEATURE_MIN_PIXELS; the mouth by its ends too, MOUTH_END, and with
# the MOUTH_BAND px above and below it unstretched: by its centre alone the
# stretch below bent its line), and the chin where the turned picture has it:
# the first line under the mouth (CHIN_DROP darker than the skin above it),
# believed where the front picture has it within CHIN_TRUST of the face's
# bottom and where it folds the jaw by no more than CHIN_FOLD of its length
# (past that the line is a shadow or a collar: h02 and h12 found one 130 px
# off). The lattice is fitted to them in one least-squares solve, held where
# the outline is (FEATURE_HOLD, on nodes within a cell and FEATURE_TAPER px of
# it) and kept from bending (FEATURE_BEND, second differences: a fitted
# polynomial bent 190 px past the brows and folded the nose onto the forehead;
# a spline through the anchors folded the cheek). The outline holds above the
# eyes, and below them on a nod down unless the chin is more than CHIN_MOVED of
# the eyes' span from where the key has it (raised with the mouth where the
# picture keeps the jaw, h01's jaw bared the back hair behind it); raised, the
# jaw is the picture's wherever its line shows (by the chin's column alone,
# missed under a shadow, h09's pointed chin stayed pointed where the picture
# has it broad). Then the jaw goes where the picture has it: along the face's
# outline below the mouth, every JAW_STEP of the span from the chin's point
# where the front picture shows that outline as skin's edge (JAW_SKIN, within
# CHIN_TRUST), the point the features carried it to moves along the ray from
# between the eyes to the turned picture's edge within JAW_REACH of the span
# (along the outline's normals the rays fanned out at the chin's point, its
# neighbours landed 30 px apart and the lattice between them rounded it). The
# edge is where the picture starts to darken (JAW_EDGE: a lit rim inside b07's
# line is lighter, and its jaw was pulled in to it) nearest the point (a lock
# across h13's cheek further in pulled its jaw in), halfway up the step that
# follows within JAW_RISE px (h00's faint shade 5 px above its line was a
# bump). A point that moves JAW_ODD of the span apart from its neighbours found
# another line; one not found, with found ones on both sides within JAW_GAP
# steps, goes on the line between them (h14's decomposition has a notch its
# picture does not). Each move is the median of its own and JAW_MED neighbours'
# each way, then smoothed along the line (JAW_SOFT of the span): each edge
# found is a few px off its own way, and pinned as found they were bumps;
# smoothed as places, every point the line turns at came out round. The line
# takes the chin over and is pinned JAW_PULL times harder than the features'
# centres (the bending kept the point down). The band JAW_BAND px inside it
# moves with it, so the line stays as thin as drawn (seen from below the lower
# face stretches 1.45x, at its edge 2.5x, and the chin's 2 px line had become a
# 6 px fringe). The oc-witch pointed chin is then a wide flat jaw from ear to
# ear, rounder than the lattice's 26 px cells draw: the key is refitted on
# FEATURE_FINE nodes (the same map, then as stiff as before; the runtime takes
# up to 64). A turn is left as fitted: the decomposition has its silhouette,
# and a field moving its inside folded the cheek. A field that would cut into
# the face (face lost with face still past it: below, or on both sides, more
# than FEATURE_DIP px from what it draws) is scaled down until it does not, by
# halves (FEATURE_CUT px); past the jaw's line where the picture has it is not
# face (the oc-witch chin rises in the middle, with face on both sides of it).
FEATURE_MIN_PIXELS = 30
FEATURE_TAPER = 40
FEATURE_HOLD = 3.0
FEATURE_BEND = 0.3
FEATURE_CUT = 20
FEATURE_DIP = 4
FEATURE_FINE = 64
FEATURE_EYES = {'eye:L': ['eyewhite-r', 'irides-r', 'eyelash-r'], 'eye:R': ['eyewhite-l', 'irides-l', 'eyelash-l']}
FEATURE_SEEN = {'nose': ['nose'], 'mouth': ['mouth'], 'brow:L': ['eyebrow-r'], 'brow:R': ['eyebrow-l']}
MOUTH_END = 3
MOUTH_BAND = 6
CHIN_DROP = 0.05
CHIN_TRUST = 8
CHIN_FOLD = 0.5
CHIN_MOVED = 0.1
JAW_TANGENT = 6
JAW_WIDTH = 2
JAW_INSIDE = 6
JAW_EDGE = 0.06
JAW_RISE = 16
JAW_SKIN = 0.12
JAW_REACH = 0.25
JAW_STEP = 0.035
JAW_GAP = 3
JAW_ODD = 0.1
JAW_MED = 1
JAW_SOFT = 0.015
JAW_BAND = 8
JAW_PULL = 3.0


def feature_centre(dec, names):
    """The centre of the given layers' pixels, None under FEATURE_MIN_PIXELS."""
    drawn = np.zeros((dec.H, dec.W), bool)
    for name in names:
        if name in dec.layers:
            drawn |= dec.layers[name][..., 3] > 0.5
    if drawn.sum() < FEATURE_MIN_PIXELS:
        return None
    ys, xs = np.nonzero(drawn)
    return float(xs.mean()), float(ys.mean())


def mouth_ends(dec):
    """The mouth's left and right ends, None under FEATURE_MIN_PIXELS."""
    if 'mouth' not in dec.layers:
        return None
    ys, xs = np.nonzero(dec.layers['mouth'][..., 3] > 0.5)
    if len(xs) < FEATURE_MIN_PIXELS:
        return None
    left, right = xs <= xs.min() + MOUTH_END, xs >= xs.max() - MOUTH_END
    return (float(xs[left].mean()), float(ys[left].mean())), (float(xs[right].mean()), float(ys[right].mean()))


def chin_row(picture, x, y, reach):
    """The first row under (x, y) where the picture darkens from the skin there, None when it does not."""
    x, y = int(round(x)), int(round(y))
    band = picture[y + 8:y + int(reach), max(0, x - 12):x + 13].mean(-1).mean(1)
    if len(band) < 16:
        return None
    below = np.nonzero(band < np.median(band[:8]) - CHIN_DROP)[0]
    return y + 8 + int(below[0]) if len(below) else None


def feature_anchors(front, t, keys, side, pictures):
    """Each feature's (front point, turned point)."""
    found = {}
    for family, names in FEATURE_EYES.items():
        p, key = feature_centre(front, names), keys.get(family, {}).get(side)
        if p is not None and key is not None:
            qx, qy = turned_position(key, np.float32([p[0]]), np.float32([p[1]]))
            found[family] = (p, (float(qx[0]), float(qy[0])))
    for family, names in FEATURE_SEEN.items():
        p, q = feature_centre(front, names), feature_centre(t, names)
        if p is not None and q is not None:
            found[family] = (p, q)
    # The mouth's corners too: its line bends with the face below it.
    ends = [mouth_ends(d) for d in (front, t)]
    if 'mouth' in found and None not in ends:
        found['mouth:l'], found['mouth:r'] = (ends[0][0], ends[1][0]), (ends[0][1], ends[1][1])
        # And as thin as drawn: the face around it stretches, the mouth's line does not.
        (px, py), (qx, qy) = found['mouth']
        found['mouth:a'], found['mouth:b'] = ((px, py - MOUTH_BAND), (qx, qy - MOUTH_BAND)), ((px, py + MOUTH_BAND), (qx, qy + MOUTH_BAND))
    if pictures and 'mouth' in found:
        (px, py), (qx, qy) = found['mouth']
        column = np.nonzero(front.layers['face'][:, int(round(px)), 3] > 0.5)[0]
        if len(column) and column.max() > py:
            bottom = int(column.max())
            reach = 2.5 * (bottom - py)
            seen = chin_row(pictures[0], px, py, reach)
            there = chin_row(pictures[1], qx, qy, reach) if seen is not None and abs(seen - bottom) <= CHIN_TRUST else None
            # A jaw folds no more than half its length: past that the line found is another (a shadow, a collar).
            if there is not None and abs((there - seen) - (qy - py)) <= CHIN_FOLD * (bottom - py):
                found['chin'] = ((px, float(bottom)), (qx, float(there + bottom - seen)))
    return found


def jaw_anchors(front, found, pictures, span, key):
    """
    The jaw's outline where the turned picture has it: (front point, turned
    point) along the face's outline below the mouth, each point carried by
    `key` and moved, on the ray from between the eyes, to the picture's edge.
    """
    (px, py), (qx, qy) = found['mouth']
    face = (front.layers['face'][..., 3] > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    line = max(contours, key=len)[:, 0].astype(np.float64)
    ahead, behind = np.roll(line, -JAW_TANGENT, 0), np.roll(line, JAW_TANGENT, 0)
    normal = np.stack([(ahead - behind)[:, 1], -(ahead - behind)[:, 0]], 1)
    normal /= np.maximum(np.hypot(*normal.T), 1e-9)[:, None]
    # Outward: off the face.
    probe = np.clip(np.round(line + 4 * normal).astype(int), 0, [front.W - 1, front.H - 1])
    normal[face[probe[:, 1], probe[:, 0]] > 0] *= -1

    def colour(picture, points):
        ix = np.clip(np.round(points[..., 0]).astype(int), 0, picture.shape[1] - 1)
        iy = np.clip(np.round(points[..., 1]).astype(int), 0, picture.shape[0] - 1)
        return picture[iy, ix]

    def edge(picture, point, n, inside, reach):
        """How far along n the picture darkens from the colour it has `inside` px in, nearest the point; None if it does not."""
        steps = np.arange(-inside, reach + 1)
        across = np.arange(-JAW_WIDTH, JAW_WIDTH + 1)
        side = np.array([-n[1], n[0]])
        points = point + steps[:, None, None] * n + across[None, :, None] * side
        profile = colour(picture, points).mean(1)
        start = profile[:JAW_INSIDE].mean(0)
        # Darker: a lit rim inside the line is lighter.
        dark = -(profile - start).mean(1)
        off = np.nonzero(dark > JAW_EDGE)[0]
        off = off[off >= JAW_INSIDE]
        if not len(off):
            return start, None
        # Where it starts to darken nearest the point: a lock across the cheek further in is not the edge.
        rising = off[(off == JAW_INSIDE) | (dark[off - 1] <= JAW_EDGE)]
        first = rising[np.argmin(np.abs(steps[rising]))]
        # Halfway up the step it starts: a faint shade before the line is not the line.
        ahead = dark[first:first + JAW_RISE + 1]
        return start, float(steps[first + np.nonzero(ahead >= ahead.max() / 2)[0][0]])

    skin = [colour(pictures[0], np.array([px, py + 12])), colour(pictures[1], np.array([qx, qy + 12]))]
    centre = [np.mean([found[e][k] for e in FEATURE_EYES], 0) for k in (0, 1)]
    reach = JAW_REACH * span
    out = {}
    below = np.nonzero(line[:, 1] > py)[0]
    # Out from the chin's point both ways: the point itself is one of them.
    tip = below[np.argmax(line[below, 1])]
    step = max(1, int(round(JAW_STEP * span)))
    sampled = below[(below - tip) % step == 0]
    for i in sampled:
        # On rays from between the eyes: along the outline's normals they fanned out at the chin's
        # point, its neighbours landed 30 px apart, and the lattice between them rounded it.
        p = line[i]
        n = (p - centre[0]) / np.hypot(*(p - centre[0]))
        start, seen = edge(pictures[0], p, n, JAW_INSIDE + CHIN_TRUST, 2 * CHIN_TRUST)
        # Seen as the face's edge in the front picture: skin inside, and the edge at the outline.
        if seen is None or abs(seen) > CHIN_TRUST or np.abs(start - skin[0]).max() > JAW_SKIN:
            continue
        tx, ty = turned_position(key, np.float32([p[0]]), np.float32([p[1]]))
        q = np.array([tx[0], ty[0]], np.float64)
        n = (q - centre[1]) / np.hypot(*(q - centre[1]))
        start, there = edge(pictures[1], q, n, reach, reach)
        if there is None or np.abs(start - skin[1]).max() > JAW_SKIN:
            continue
        out[i] = (p, q, n, there - seen)
    # A jaw's line moves smoothly along it: a point off from its neighbours found another line.
    at = list(out)
    moved = np.array([out[i][1] + out[i][3] * out[i][2] - out[i][0] for i in at]).reshape(-1, 2)
    at = np.array([i for j, i in enumerate(at)
                   if len(others := np.r_[moved[max(0, j - 3):j], moved[j + 1:j + 4]]) >= 3
                   and np.hypot(*(moved[j] - np.median(others, 0))) <= JAW_ODD * span])
    keep = {}
    if not len(at):
        return keep
    # And the edges found are a few px off each their own way: the line is their run, an odd one
    # out by the median of its neighbours and the rest smoothed (JAW_SOFT). Smoothed as places,
    # every point the line turns at was rounded; as moves along the rays, the chin's point,
    # which moves the most, keeps its share.
    d = np.array([out[i][3] for i in at])
    d = np.array([np.median(d[max(0, j - JAW_MED):j + JAW_MED + 1]) for j in range(len(d))])
    to = {}
    for i in at:
        near = np.exp(-0.5 * ((at - i) / (JAW_SOFT * span)) ** 2)
        _, q, n, _ = out[i]
        to[i] = q + (near * d).sum() / near.sum() * n
    for i in sampled:
        if i not in to:
            # Not found (a notch the picture does not have, a lock over it): on the line between its neighbours.
            a, b = at[at < i], at[at > i]
            if not len(a) or not len(b) or i - a.max() > JAW_GAP * step or b.min() - i > JAW_GAP * step:
                continue
            a, b = a.max(), b.min()
            to[i] = to[a] + (i - a) / (b - a) * (to[b] - to[a])
        (fx, fy), (tx, ty), n = line[i], to[i], normal[i]
        keep[f'jaw:{i}'] = ((float(fx), float(fy)), (float(tx), float(ty)))
        # Its line as thin as it was drawn: the band inside the outline moves with it, unstretched.
        keep[f'band:{i}'] = ((fx - JAW_BAND * n[0], fy - JAW_BAND * n[1]), (float(tx - JAW_BAND * n[0]), float(ty - JAW_BAND * n[1])))
    return keep


def hold_face_to_features(front, t, keys, side, log, pictures=None):
    """On a nod, moves the face key's inside to where the turned drawing has the features; pictures: (front, turned) RGB."""
    key = keys.get('face', {}).get(side)
    if side not in ('up', 'down') or key is None or 'face' not in t.layers or 'face' not in front.layers:
        return None
    found = feature_anchors(front, t, keys, side, pictures)
    eyes = [found[f] for f in FEATURE_EYES if f in found]
    if len(eyes) < 2 or len(found) < 3:
        return None
    span = np.hypot(eyes[0][0][0] - eyes[1][0][0], eyes[0][0][1] - eyes[1][0][1])
    low = min(q[1] for _, q in eyes)
    face_t = (t.layers['face'][..., 3] > 0.5).astype(np.uint8)
    edge = (face_t > 0) & (cv2.erode(face_t, np.ones((3, 3), np.uint8)) == 0)
    rows = np.arange(t.H)[:, None]
    x0, y0, x1, y1 = key['box']
    g = key['grid']
    xs, ys = np.linspace(x0, x1, g), np.linspace(y0, y1, g)
    jaw = False
    if 'chin' in found:
        (px, py), (qx, qy) = found['chin']
        bx, by = sample(np.asarray(key['back'], np.float32).reshape(-1, 2), xs, ys, np.float32([qx]), np.float32([qy]))
        jaw = np.hypot(px - qx - bx[0], py - qy - by[0]) > CHIN_MOVED * span
    first = {}
    if side == 'up' and pictures is not None and 'mouth' in found:
        # Raised, the jaw's line is the picture's wherever it shows: by the chin's column alone
        # (missed under a shadow or a lock) a pointed chin stayed pointed where the picture has it broad.
        first = jaw_anchors(front, found, pictures, span, key)
        jaw = jaw or bool(first)
    fitted = key
    if jaw:
        # A raised chin's shape is finer than the lattice's cells: the same map on a finer one.
        fine = int(FEATURE_FINE)
        fx, fy = np.meshgrid(np.linspace(x0, x1, fine), np.linspace(y0, y1, fine))
        bx, by = sample(np.asarray(key['back'], np.float32).reshape(-1, 2), xs, ys, fx.ravel().astype(np.float32), fy.ravel().astype(np.float32))
        key = dict(key, grid=fine, back=[float(v) for v in np.stack([bx, by], 1).ravel()])
        g = fine
        xs, ys = np.linspace(x0, x1, g), np.linspace(y0, y1, g)
    free = (rows >= low) & jaw
    held = edge & ~free
    inside = cv2.distanceTransform((~held).astype(np.uint8), cv2.DIST_L2, 5) * ((face_t > 0) | free)
    gy, gx = np.meshgrid(ys, xs, indexing='ij')
    nodes = np.stack([gx.ravel(), gy.ravel()], 1)
    # A lattice node one cell from the held outline still draws it.
    cell = max(x1 - x0, y1 - y0) / (g - 1)

    def taper(points, margin=0.0):
        ix = np.clip(np.round(points[:, 0]).astype(int), 0, t.W - 1)
        iy = np.clip(np.round(points[:, 1]).astype(int), 0, t.H - 1)
        return np.clip((inside[iy, ix] - margin) / FEATURE_TAPER, 0, 1)

    names = list(found)
    P = np.array([found[n][0] for n in names])
    Q = np.array([found[n][1] for n in names])
    back = np.asarray(key['back'], np.float64).reshape(-1, 2)
    old = back.copy()

    def missed(b, P, Q):
        bx, by = sample(b.astype(np.float32), xs, ys, Q[:, 0].astype(np.float32), Q[:, 1].astype(np.float32))
        return P - (Q + np.stack([bx, by], 1))

    def bilinear(points):
        """Each point's weights on the lattice's nodes."""
        fx = np.clip((points[:, 0] - x0) / (x1 - x0) * (g - 1), 0, g - 1 - 1e-6)
        fy = np.clip((points[:, 1] - y0) / (y1 - y0) * (g - 1), 0, g - 1 - 1e-6)
        ix, iy = fx.astype(int), fy.astype(int)
        ax, ay = fx - ix, fy - iy
        S = np.zeros((len(points), g * g))
        for dy, dx, w in ((0, 0, (1 - ax) * (1 - ay)), (0, 1, ax * (1 - ay)), (1, 0, (1 - ax) * ay), (1, 1, ax * ay)):
            np.add.at(S, (np.arange(len(points)), (iy + dy) * g + ix + dx), w)
        return S

    # Second differences across the lattice, down and across: what keeps it from bending, and so from folding.
    second = np.diff(np.eye(g), 2, axis=0)
    bend = np.kron(np.eye(g), second.T @ second) + np.kron(second.T @ second, np.eye(g))
    wn = taper(nodes, cell)[:, None]

    def carry(back, P, Q):
        # One least-squares fit on the lattice: the anchors, held where the outline is, smooth throughout.
        # The jaw's line is drawn where the picture has it: pinned harder than the features' centres.
        w = taper(Q, cell) * np.where([n.split(':')[0] in ('jaw', 'band') for n in names], JAW_PULL, 1.0)
        S = bilinear(Q) * w[:, None]
        hold = np.diag((FEATURE_HOLD * (wn[:, 0] == 0)) ** 2)
        # As stiff as on the lattice fitted: a finer one's second differences are smaller.
        stiff = (FEATURE_BEND * (g - 1) / (fitted['grid'] - 1)) ** 2
        return back + np.linalg.solve(S.T @ S + hold + stiff * bend, S.T @ (missed(back, P, Q) * w[:, None]))

    back = carry(back, P, Q)
    if jaw:
        # The jaw's line where the picture has it, found from where the features carried it.
        # (Carried past the picture's edge by more than the reach, as found from where the key had it.)
        outline = jaw_anchors(front, found, pictures, span, dict(key, back=[float(v) for v in back.ravel()])) or first
        if outline:
            # The line has the chin: one point of it found apart would be a step in it.
            rest = [j for j, n in enumerate(names) if n != 'chin']
            names[:] = [names[j] for j in rest] + list(outline)
            P = np.r_[P[rest], [p for p, _ in outline.values()]]
            Q = np.r_[Q[rest], [q for _, q in outline.values()]]
        back = carry(back, P, Q)
    face = front.layers['face']

    def drawn(b):
        return remap(face, *lattice_maps(dict(key, back=b.ravel()), t.W, t.H))[..., 3] > 0.5

    def cut(a):
        below = np.flip(np.maximum.accumulate(np.flip(a, 0), 0), 0)
        left, right = np.maximum.accumulate(a, 1), np.flip(np.maximum.accumulate(np.flip(a, 1), 1), 1)
        # An outline moved a few px is not a cut.
        near = cv2.dilate(a.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FEATURE_DIP + 1,) * 2)) > 0
        return int((was & ~a & ~near & ~past & (below | (left & right))).sum())

    was = drawn(old)
    # Past the jaw's line where the picture has it is not face: a chin that rises there cuts nothing.
    past = np.zeros((t.H, t.W), np.uint8)
    jawline = [q for n, q in zip(names, Q) if n.startswith('jaw:')]
    if jawline:
        cv2.fillPoly(past, [np.round(np.r_[jawline, [[jawline[-1][0], t.H], [jawline[0][0], t.H]]]).astype(np.int32)], 1)
    past = past > 0
    share = 1.0
    while share > 0.1:
        trial = old + share * (back - old)
        a = drawn(trial)
        if cut(a) <= FEATURE_CUT:
            break
        share /= 2
    if share <= 0.1:
        log(f'{side:5s} face not held to the features: it would cut into the face')
        return None
    back = old + share * (back - old)
    before, after = np.hypot(*missed(old, P, Q).T), np.hypot(*missed(back, P, Q).T)
    fitted.update(grid=g, back=[float(v) for v in back.ravel()])
    log(f'{side:5s} face held to the features x{share:g}: ' + ', '.join(f'{n} {b:.0f}->{a:.0f}' for n, b, a in zip(names, before, after)))
    return dict(zip(names, (round(float(a), 1) for a in after)))


# ---------------------------------------------------------------- the picture itself

# The decompositions say which part is which; the turned picture says where it
# is. A decomposition can redraw an outline (a raised chin drawn lower than the
# picture has it), and a key fitted to that inherits it. So the keys are
# rendered together, as the runtime draws them, and compared with the picture
# by dense flow; each part's lattice takes up the flow where that part shows.
#
# Dense flow finds a far move badly on a repeated pattern: a hat 50 px from
# where the picture has it, with a band of stars ~55 px apart, has some of its
# stars matched to the next star, both ways alike. Those samples bent the hat's
# lattice into a fold there (a star drawn as a smear with a tail), and whether
# they passed the check hung on pixels far off: 291 px of an earring moved the
# hat 46 px (2026-11-02 witch). So the first round takes up only the broad move
# (PICTURE_FIRST_SMOOTH times as smooth), which such a patch cannot bend; the
# rounds after it find what is left from near, where the stars match their own.
PICTURE_ROUNDS = 4
PICTURE_STRIDE = 3
PICTURE_SMOOTH = 0.5
PICTURE_FIRST_SMOOTH = 8
PICTURE_HOLD = 0.05
# A hat is carried by the affine change its measured points make only when
# they spread at least this share of its box both ways (refit_lattice).
WHOLE_SPREAD = 0.05


def family_of(name):
    lock = lock_family(name)
    if lock:
        return lock
    for family, names in FAMILIES.items():
        if name in names:
            return family
    base = name.split('-')[0]
    return base if base in ACCESSORIES else None


def lattice_maps(key, W, H, region=None):
    """Per canvas pixel, the backward offset of a key (its lattice clamped at the box, as the runtime samples it).
    region: (xa, ya, xb, yb), those pixels alone."""
    x0, y0, x1, y1 = key['box']
    g = key['grid']
    back = np.asarray(key['back'], np.float32).reshape(g, g, 2)
    xa, ya, xb, yb = region or (0, 0, W, H)
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    gx = np.clip((xx - x0) / max(1e-6, x1 - x0) * (g - 1), 0, g - 1).astype(np.float32)
    gy = np.clip((yy - y0) / max(1e-6, y1 - y0) * (g - 1), 0, g - 1).astype(np.float32)
    o = cv2.remap(back, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return xx + o[..., 0], yy + o[..., 1]


def render_keys(layers, keys, side, W, H, kept=None):
    """The front layers drawn at one key, back to front: RGB over white and which layer is on top.

    A layer is drawn only where it can show: within its own box, or, moved by
    a key, within that box grown by the key's largest offset (a lattice moves
    no pixel further than its furthest point). Elsewhere it has no coverage
    and leaves what is under it as it is. kept: a dict the caller keeps while
    the layers stay as they are, for their boxes and weighted colours."""
    rgb = np.ones((H, W, 3), np.float32)
    top = np.full((H, W), -1, np.int32)
    kept = {} if kept is None else kept
    for i, (name, family, layer) in enumerate(layers):
        if i not in kept:
            box = drawn_box(layer)
            if box is None:
                kept[i] = None
            else:
                # A box that starts on the second column or row is read from the first: a sample between
                # the two would be taken at a coordinate less than one below the box's start, where the
                # subtraction is not exact (further in or out it is, or reads nothing either way).
                xa, ya, xb, yb = box
                box = (0 if xa <= 1 else xa, 0 if ya <= 1 else ya, xb, yb)
                xa, ya, xb, yb = box
                kept[i] = (box, premultiplied(layer[ya:yb, xa:xb]))
        if kept[i] is None:
            continue
        (xa, ya, xb, yb), weighted = kept[i]
        key = keys.get(family, {}).get(side) if family else None
        if key is None:
            region, piece = (xa, ya, xb, yb), layer[ya:yb, xa:xb]
        else:
            reach = int(np.ceil(np.abs(np.asarray(key['back'], np.float32)).max())) + 2
            region = (max(0, xa - reach), max(0, ya - reach), min(W, xb + reach), min(H, yb + reach))
            sx, sy = lattice_maps(key, W, H, region)
            # The layer's own box is all of it there is to read: past it there is nothing, as on the whole canvas.
            out = cv2.remap(weighted, sx - xa, sy - ya, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            piece = unpremultiply(out)
        ra, rb, rc, rd = region
        rgb[rb:rd, ra:rc] = over(rgb[rb:rd, ra:rc], piece)
        top[rb:rd, ra:rc][piece[..., 3] > 0.5] = i
    return rgb, top


def picture_flow(render, picture):
    """For each picture pixel p, where the same thing is in the render (p + f), and whether both ways agree."""
    gray = lambda img: cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    f = dis.calc(gray(picture), gray(render), None)
    r = dis.calc(gray(render), gray(picture), None)
    H, W = f.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    back = cv2.remap(r, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR)
    return f, np.linalg.norm(f + back, axis=2) < 1.5


def head_edges(rgb):
    return cv2.Canny(cv2.cvtColor(cv2.GaussianBlur((np.clip(rgb, 0, 1) * 255).astype(np.uint8), (3, 3), 0),
                                  cv2.COLOR_RGB2GRAY), 60, 140) > 0


def edge_distance(a, b, region, found=None):
    """found: a dict the caller keeps while the pictures stay as they are, for their outlines (by the array itself)."""
    if found is None:
        ea, eb = head_edges(a) & region, head_edges(b) & region
    else:
        for picture in (a, b):
            if id(picture) not in found:
                found[id(picture)] = (picture, head_edges(picture))
        ea, eb = found[id(a)][1] & region, found[id(b)][1] & region
    if ea.sum() < 20 or eb.sum() < 20:
        return 0.0
    da = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 5)[ea]
    db = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 5)[eb]
    return 0.5 * (float(da.mean()) + float(db.mean()))


def headwear_error(front, keys, side, key, picture, box):
    """How far the picture's outlines are from the front drawn at `side`'s keys with `key` for the headwear, around `box`."""
    layers = [(name, family_of(name), front.layers[name]) for name in front.order]
    trial = {f: {side: v[side]} for f, v in keys.items() if side in v and f != 'headwear'}
    trial['headwear'] = {side: key}
    rgb, _ = render_keys(layers, trial, side, front.W, front.H)
    region = np.zeros((front.H, front.W), bool)
    x0, y0, x1, y1 = (int(v) for v in box)
    region[y0:y1 + 1, x0:x1 + 1] = True
    return edge_distance(rgb, picture, region)


def refit_lattice(key, px, py, target, smooth=PICTURE_SMOOTH, whole=False):
    """Least squares of a lattice through backward offsets measured at turned points, smooth, held near the old one.

    A piece that moves whole (`whole`: a hat) takes only the one affine change
    the measured points make of it: a brim measured only where it shows past
    the hair (its two edges) otherwise moves there and stays behind between,
    and its lining comes apart from it; and a lattice fitted cell by cell to
    the flow over a plain white hat crumples, its edge drawn in steps.

    Solved by its normal equations: a measured point weighs on the four lattice
    points around it and no other, so the n x n system is summed straight from
    the points (in float64) instead of factoring the points x n matrix. The
    lattice comes out the same to about its last float32 bit."""
    x0, y0, x1, y1 = key['box']
    g = key['grid']
    n = g * g
    if not len(px):
        # Nothing measured: every row of the system is zero, and its least squares the zero lattice.
        return dict(key, back=[0.0] * (n * 2))
    old = np.asarray(key['back'], np.float32).reshape(n, 2).astype(np.float64)
    xs = np.linspace(x0, x1, g); ys = np.linspace(y0, y1, g)
    idx, wts = bilinear_weights(px, py, xs, ys)
    w = wts.astype(np.float32).astype(np.float64)
    if whole:
        was = (old[idx] * w[..., None]).sum(1)
        moved = target.astype(np.float64) - was
        cx, cy = px.astype(np.float64) - px.mean(), py.astype(np.float64) - py.mean()
        # Measured along a strip (one edge of a brim), how it turns or
        # stretches across it is not known: then only how far it moved.
        spread = np.sqrt(max(np.linalg.eigvalsh(np.cov(np.stack([cx, cy]))).min(), 0.0)) if len(px) >= 3 else 0.0
        if spread < WHOLE_SPREAD * min(x1 - x0, y1 - y0):
            old = old + moved.mean(0)
        else:
            gx, gy = np.meshgrid(xs, ys)
            gx, gy = gx.ravel() - px.mean(), gy.ravel() - py.mean()
            change, *_ = np.linalg.lstsq(np.stack([cx, cy, np.ones_like(cx)], 1), moved, rcond=None)
            old = old + np.stack([gx, gy, np.ones(n)], 1) @ change
        return dict(key, back=[float(v) for v in old.astype(np.float32).reshape(-1)])
    scale = np.sqrt(len(px) / n)
    L = laplacian(g).astype(np.float64) * (smooth * scale)
    hold = (PICTURE_HOLD * scale) ** 2
    N = np.zeros(n * n)
    for i in range(4):
        for j in range(4):
            N += np.bincount(idx[:, i] * n + idx[:, j], weights=w[:, i] * w[:, j], minlength=n * n)
    N = N.reshape(n, n) + L.T @ L + np.eye(n) * hold
    r = np.zeros((n, 2))
    for c in range(2):
        t = target[:, c].astype(np.float64)
        for i in range(4):
            r[:, c] += np.bincount(idx[:, i], weights=w[:, i] * t, minlength=n)
    r += L.T @ (L @ old) + old * hold
    out = np.linalg.solve(N, r).astype(np.float32)
    return dict(key, back=[float(v) for v in out.reshape(-1)])


def riding_iris(keys, family, side):
    """The iris family that rides `family` (an eye) at `side` with the eye's own key, else None."""
    if not family.startswith('eye:'):
        return None
    iris = 'iris:' + family[4:]
    return iris if keys.get(iris, {}).get(side, {}).get('rides') == 'eye' else None


def members_of(keys, family, side):
    """The families whose drawings a key is refined on: an eye's takes in an iris riding it."""
    iris = riding_iris(keys, family, side)
    return (family, iris) if iris else (family,)


def refine_on_picture(front, keys, side, picture, extra, log, own=()):
    """
    Moves each keyed part toward where the turned picture has it. extra:
    (name, family, layer) pieces drawn above the front layers (recovered art).
    Keys change in place; a part keeps a change only where it draws closer.
    """
    W, H = front.W, front.H
    layers = [(name, family_of(name), front.layers[name]) for name in front.order] + list(extra)
    head = np.zeros((H, W), bool)
    for name, family, layer in layers:
        if family and family in keys:
            head |= layer[..., 3] > 0.3
    ys, xs = np.nonzero(head)
    if not len(xs):
        return None
    region = np.zeros((H, W), bool)
    region[max(0, ys.min() - 60):ys.max() + 60, max(0, xs.min() - 60):xs.max() + 60] = True
    kept = {}
    rgb, top = render_keys(layers, keys, side, W, H, kept)
    found = {}
    start = before = edge_distance(rgb, picture, region, found)
    for round_ in range(PICTURE_ROUNDS):
        smooth = PICTURE_SMOOTH * (PICTURE_FIRST_SMOOTH if round_ == 0 else 1)
        flow, agree = picture_flow(rgb, picture)
        yy, xx = np.mgrid[0:H:PICTURE_STRIDE, 0:W:PICTURE_STRIDE]
        fx, fy = flow[yy, xx, 0], flow[yy, xx, 1]
        tx = np.clip(np.round(xx + fx).astype(int), 0, W - 1); ty = np.clip(np.round(yy + fy).astype(int), 0, H - 1)
        shown = top[ty, tx]
        ok = agree[yy, xx] & region[yy, xx] & (shown >= 0)
        trial = dict(keys)
        for family in {f for _, f, _ in layers if f and f in keys and side in keys[f]}:
            if family in ACCESSORIES and family not in own:
                continue
            if keys[family][side].get('rides'):
                continue
            mine = np.array([i for i, (_, f, _) in enumerate(layers) if f in members_of(keys, family, side)])
            sel = ok & np.isin(shown, mine)
            if sel.sum() < 200:
                continue
            key = keys[family][side]
            px, py = xx[sel].astype(np.float32), yy[sel].astype(np.float32)
            qx, qy = px + fx[sel], py + fy[sel]
            x0, y0, x1, y1 = key['box']
            g = key['grid']
            bx, by = sample(np.asarray(key['back'], np.float32).reshape(-1, 2), np.linspace(x0, x1, g), np.linspace(y0, y1, g), qx, qy)
            target = np.stack([fx[sel] + bx, fy[sel] + by], 1)
            inside = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            if inside.sum() < 200:
                continue
            whole = any(is_hat(front, name) for name, f, _ in layers if f == family and name in front.layers)
            trial[family] = dict(keys[family], **{side: refit_lattice(key, px[inside], py[inside], target[inside], smooth, whole)})
            iris = riding_iris(keys, family, side)
            if iris:
                trial[iris] = dict(keys[iris], **{side: dict(trial[family][side], rides='eye')})
        new_rgb, new_top = render_keys(layers, trial, side, W, H, kept)
        # Each part keeps its change only if its own outline draws closer.
        accepted = []
        for family in [f for f in trial if trial[f] is not keys[f] and not trial[f][side].get('rides')]:
            iris = riding_iris(keys, family, side)
            mine = np.array([i for i, (_, f, _) in enumerate(layers) if f in members_of(keys, family, side)])
            near = cv2.dilate((np.isin(top, mine) | np.isin(new_top, mine)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            old_d = edge_distance(rgb, picture, region & near, found)
            new_d = edge_distance(new_rgb, picture, region & near, found)
            if new_d < old_d - 0.02:
                keys[family] = trial[family]
                if iris:
                    keys[iris] = trial[iris]
                accepted.append(f'{family} {old_d:.2f}->{new_d:.2f}')
        if not accepted:
            break
        rgb, top = render_keys(layers, keys, side, W, H, kept)
        # The drawings of the round gone by are not read again.
        found = {k: v for k, v in found.items() if v[0] is picture}
        after = edge_distance(rgb, picture, region, found)
        log(f'{side:5s} picture: {before:.2f} -> {after:.2f} ({", ".join(accepted)})')
        before = after
    log(f'{side:5s} picture total {start:.2f} -> {before:.2f}')
    return [round(start, 3), round(before, 3)]


# ---------------------------------------------------------------- locks

LOCK_GRID = 9


def sub_lattice(key, box, grid=LOCK_GRID):
    """The same backward field, on a lattice over a smaller box."""
    g = key['grid']
    x0, y0, x1, y1 = key['box']
    back = np.asarray(key['back'], np.float32).reshape(-1, 2)
    gx, gy = np.meshgrid(np.linspace(box[0], box[2], grid), np.linspace(box[1], box[3], grid))
    bx, by = sample(back, np.linspace(x0, x1, g), np.linspace(y0, y1, g), gx.ravel(), gy.ravel())
    return dict(box=[float(v) for v in box], grid=grid, back=[float(v) for p in zip(bx, by) for v in p])


# Where two locks meet, the one over feathers its edge (a Gaussian of
# LOCK_FEATHER px across the seam) and the one under runs on beneath it
# (LOCK_UNDER px), both with the hair's own colour there. At rest the two
# give the drawing back; as they part on a turn the seam is soft and has hair
# behind it, where a cut mask left a stair of hard steps over what lies under.
# The locks are fitted as cut and softened once the keys are found
# (finish_edges), before the bake that fills what of them lies hidden.
# A slit the lock under closes around (up to LOCK_CLOSE px across: a strand
# cut off from it by the lock over) it runs on beneath whole, so a tilt that
# parts them shows hair there, not the hat's lining behind.
LOCK_FEATHER = 0.8
LOCK_UNDER = 6
LOCK_CLOSE = 12


def split_front_hair(front, keys, log):
    """
    The front hair as locks (hair_locks.py): one layer per lock in its place in
    the order, and one key per lock, the whole front hair's to begin with. The
    keys are then refined lock by lock on the pictures. Returns the lock count.
    """
    import hair_locks
    if 'front hair' not in front.layers or 'front-hair' not in keys:
        return 0
    L = front.layers['front hair']
    ys, xs = np.nonzero(L[..., 3] > 0.02)
    if not len(ys):
        return 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lab, info = hair_locks.split_locks(L[y0:y1, x0:x1, :3], L[y0:y1, x0:x1, 3])
    if info['locks'] < 2:
        return info['locks']
    full = np.zeros(L.shape[:2], np.int32)
    full[y0:y1, x0:x1] = lab
    # The soft rim joins the lock next to it.
    soft = L[..., 3] > 0
    for _ in range(24):
        if not (soft & (full == 0)).any():
            break
        grown = cv2.dilate(full.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        full = np.where((full == 0) & soft, grown, full)
    # Locks nearer the parting lie over the ones to the sides.
    cx = info['crown'][1] + x0
    ids = [k for k in range(1, full.max() + 1) if (full == k).any()]
    ids.sort(key=lambda k: -abs(np.nonzero(full == k)[1].mean() - cx))
    at = front.order.index('front hair')
    del front.layers['front hair']
    front.order.pop(at)
    # The whole front hair's key stays: a figure keyed by its head (figure_head)
    # keeps its own front hair whole.
    whole = keys['front-hair']
    under_disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LOCK_UNDER + 1, 2 * LOCK_UNDER + 1))
    close_disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LOCK_CLOSE + 1, 2 * LOCK_CLOSE + 1))
    near = np.ones((5, 5), np.uint8)
    front.lock_seams = {}
    for n, k in enumerate(ids, 1):
        name = f'front hair-{n}'
        mine = full == k
        over = np.isin(full, ids[n:])
        under = np.isin(full, ids[:n - 1])
        fade = np.ones(mine.shape, np.float32)
        seam = (cv2.dilate(mine.astype(np.uint8), near) > 0) & (cv2.dilate(under.astype(np.uint8), near) > 0) & mine
        fade[seam] = cv2.GaussianBlur(mine.astype(np.float32), (0, 0), LOCK_FEATHER)[seam]
        closed = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_CLOSE, close_disc) > 0
        beneath = ((cv2.dilate(mine.astype(np.uint8), under_disc) > 0) | closed) & over
        front.lock_seams[name] = (fade, L[..., 3] * beneath, [f'front hair-{m}' for m in range(n + 1, len(ids) + 1)])
        layer = L.copy()
        layer[..., 3] *= mine
        front.layers[name] = layer
        front.order.insert(at + n - 1, name)
        ly, lx = np.nonzero(layer[..., 3] > 0.02)
        box = (float(lx.min() - 30), float(ly.min() - 30), float(lx.max() + 30), float(ly.max() + 30))
        keys[lock_family(name)] = {side: sub_lattice(key, box) for side, key in whole.items()}
    log(f'front hair: {len(ids)} locks')
    return len(ids)


def finishing(front):
    """
    What the edges get once the keys are found (finish_edges): (layer, where,
    colour, alpha, the alpha found there then or None). Until then every
    layer keeps its cut edges, so the fits see what they always saw.
    """
    if not hasattr(front, 'edges'):
        front.edges = []
    return front.edges


def finish_edges(front, log):
    """
    Gives the layers their finished edges: a raised piece's part runs on
    beneath it, an ornament's rim takes the picture's blend, locks soften
    where they meet. What a later step changed there since is left as it is.
    """
    done = 0
    for name, where, rgb, alpha, found in finishing(front):
        if name not in front.layers:
            continue
        layer = front.layers[name]
        if found is None:
            # Beneath another piece: only where nothing was drawn since.
            ok = layer[where, 3] < 0.02
        else:
            ok = np.abs(layer[where, 3] - found) < 0.02
        ys, xs = np.nonzero(where)
        ys, xs = ys[ok], xs[ok]
        layer[ys, xs, :3] = rgb[ok]
        layer[ys, xs, 3] = alpha[ok]
        done += len(ys)
    front.edges = []
    log(f'finished {done} px of edges')
    soften_lock_seams(front, log)


def soften_lock_seams(front, log):
    """
    Feathers each lock where it lies over another and runs it on beneath the
    locks over it, where they are still drawn (not cut by the picture).
    """
    seams = getattr(front, 'lock_seams', {})
    for name, (fade, beneath, over) in seams.items():
        if name in front.layers:
            cover = np.max([front.layers[n][..., 3] for n in over if n in front.layers] + [np.zeros_like(fade)], 0)
            layer = front.layers[name]
            layer[..., 3] = np.maximum(layer[..., 3] * fade, beneath * (cover > 0.5))
    if seams:
        log(f'softened the seams of {len(seams)} locks')


LOCK_FEATURES = ('eyewhite', 'irides', 'eyelash', 'eyebrow', 'nose', 'mouth')
LOCK_STEPS = (16.0, 8.0, 4.0, 2.0)
LOCK_COARSE = 3
LOCK_FEATURE_WEIGHT = 4.0
LOCK_SCALE = 0.5
LOCK_MIN_DET = 0.35


def folds(back, box, min_det=LOCK_MIN_DET):
    """Whether a backward lattice squeezes a cell flat or turns it over (the local area ratio below min_det)."""
    g = back.shape[0]
    hx, hy = (box[2] - box[0]) / (g - 1), (box[3] - box[1]) / (g - 1)
    dbx = np.diff(back, axis=1) / hx
    dby = np.diff(back, axis=0) / hy
    det = (1 + dbx[:-1, :, 0]) * (1 + dby[:, :-1, 1]) - dby[:, :-1, 0] * dbx[:-1, :, 1]
    return float(det.min()) < min_det


def _over(rgb, a, src):
    return over(rgb, src), src[..., 3] + a * (1 - src[..., 3])


def fit_locks_on_turned(front, turned, keys, side, log):
    """
    Each lock of the front hair moved on its own until the locks together cover
    what the turned decomposition draws as front hair, and nothing it shows on
    top of the face (eyes, brows, nose, mouth). The whole front hair's key is
    one low-order warp of a drawing the turned picture redraws; a lock that
    inherits it can end up across an eye. Each lock's key takes a smooth
    correction (LOCK_COARSE x LOCK_COARSE over its box), searched coordinate
    by coordinate at half size, never folding. Returns the moved keys.
    """
    names = [n for n in front.order if lock_family(n) and lock_family(n) in keys and side in keys[lock_family(n)]]
    if len(names) < 2 or 'front hair' not in turned.layers:
        return {}
    T = turned.layers['front hair']
    owner = turned.owner()
    feature = np.isin(owner, [n for n in turned.order if n.split('-')[0] in LOCK_FEATURES])
    ys, xs = np.nonzero((T[..., 3] > 0.02) | np.any([front.layers[n][..., 3] > 0.02 for n in names], 0))
    cx0, cy0 = max(0, xs.min() - 80), max(0, ys.min() - 80)
    cx1, cy1 = min(front.W, xs.max() + 80), min(front.H, ys.max() + 80)
    small = lambda img: cv2.resize(img, None, fx=LOCK_SCALE, fy=LOCK_SCALE, interpolation=cv2.INTER_AREA)
    Ta = small(T[cy0:cy1, cx0:cx1, 3])
    Trgb = small(T[cy0:cy1, cx0:cx1, :3])
    F = small(feature[cy0:cy1, cx0:cx1].astype(np.float32))
    layers = {n: small(front.layers[n]) for n in names}
    weighted = {n: premultiplied(layers[n]) for n in names}
    h, w = Ta.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px = cx0 + (xx + 0.5) / LOCK_SCALE - 0.5
    py = cy0 + (yy + 0.5) / LOCK_SCALE - 0.5
    corr = {n: np.zeros((LOCK_COARSE, LOCK_COARSE, 2), np.float32) for n in names}

    def lattice(n):
        key = keys[lock_family(n)][side]
        g = key['grid']
        back = np.asarray(key['back'], np.float32).reshape(g, g, 2)
        return key, back + cv2.resize(corr[n], (g, g), interpolation=cv2.INTER_LINEAR)

    def on_lattice(n):
        """Where each pixel sits on a lock's lattice: the same through the whole search."""
        key = keys[lock_family(n)][side]
        x0, y0, x1, y1 = key['box']
        g = key['grid']
        return (np.clip((px - x0) / max(1e-6, x1 - x0) * (g - 1), 0, g - 1).astype(np.float32),
                np.clip((py - y0) / max(1e-6, y1 - y0) * (g - 1), 0, g - 1).astype(np.float32))

    placed = {n: on_lattice(n) for n in names}

    def render(n):
        key, back = lattice(n)
        gx, gy = placed[n]
        o = cv2.remap(back, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return remap(layers[n], (px + o[..., 0] + 0.5) * LOCK_SCALE - 0.5, (py + o[..., 1] + 0.5) * LOCK_SCALE - 0.5, weighted[n])

    def cost(rgb, a):
        both = np.minimum(a, Ta)
        return float((np.abs(a - Ta) * 4 + colour_gap(rgb, Trgb) * both + a * F * LOCK_FEATURE_WEIGHT).mean())

    rendered = {n: render(n) for n in names}
    rgb, a = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for n in names:
        rgb, a = _over(rgb, a, rendered[n])
    best = start = cost(rgb, a)
    for step in LOCK_STEPS:
        for _ in range(2):
            moved = 0
            for k, n in enumerate(names):
                # What lies under and over this lock stays put while it moves.
                below_rgb, below_a = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
                for m in names[:k]:
                    below_rgb, below_a = _over(below_rgb, below_a, rendered[m])
                above_rgb, above_a = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
                for m in names[k + 1:]:
                    above_rgb, above_a = _over(above_rgb, above_a, rendered[m])
                clear = 1 - above_a
                for j in range(LOCK_COARSE):
                    for i in range(LOCK_COARSE):
                        for c in range(2):
                            for sign in (1, -1):
                                corr[n][j, i, c] += sign * step
                                key, back = lattice(n)
                                if not folds(back, key['box']):
                                    r = render(n)
                                    mid_rgb, mid_a = _over(below_rgb, below_a, r)
                                    for channel in range(3):
                                        mid_rgb[..., channel] = mid_rgb[..., channel] * clear + above_rgb[..., channel]
                                    e = cost(mid_rgb, above_a + mid_a * clear)
                                    if e < best - 1e-7:
                                        best = e
                                        rendered[n] = r
                                        moved += 1
                                        break
                                corr[n][j, i, c] -= sign * step
            if not moved:
                break
    log(f'{side:5s} locks on the turned front hair: {start:.4f} -> {best:.4f}')
    return {lock_family(n): dict(lattice(n)[0], back=[float(v) for v in lattice(n)[1].reshape(-1)]) for n in names}


# A moved lock is kept where the picture agrees: its outline no further off
# than this without covering this much more of the face's features, or the
# features it covered at least halved.
LOCK_KEEP_SLACK = 0.15
LOCK_KEEP_COVER = 200


def keep_where_picture_agrees(front, turned, keys, moved, side, picture, log):
    """
    The turned decomposition says where the front hair is, not which lock is
    which: a lock can end up filling for another. Each moved lock is checked on
    the turned picture itself and kept only if its outline is no further off,
    or if it uncovers a face feature the old key had it across.
    """
    if not moved:
        return moved
    W, H = front.W, front.H
    layers = [(name, family_of(name), front.layers[name]) for name in front.order]
    old_rgb, old_top = render_keys(layers, keys, side, W, H)
    trial = {family: dict(sides, **({side: moved[family]} if family in moved else {})) for family, sides in keys.items()}
    new_rgb, new_top = render_keys(layers, trial, side, W, H)
    owner = turned.owner()
    feature = np.isin(owner, [n for n in turned.order if n.split('-')[0] in LOCK_FEATURES])
    kept = {}
    for i, (name, family, _) in enumerate(layers):
        if family not in moved:
            continue
        near = cv2.dilate(((old_top == i) | (new_top == i)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        old_d = edge_distance(old_rgb, picture, near)
        new_d = edge_distance(new_rgb, picture, near)
        old_cover = int(((old_top == i) & feature).sum())
        new_cover = int(((new_top == i) & feature).sum())
        uncovers = old_cover > LOCK_KEEP_COVER and new_cover <= old_cover / 2
        covers = new_cover > old_cover + LOCK_KEEP_COVER
        if (new_d <= old_d + LOCK_KEEP_SLACK and not covers) or uncovers:
            kept[family] = moved[family]
        log(f'{side:5s} {family}: outline {old_d:.2f} -> {new_d:.2f}, over the face {old_cover} -> {new_cover} px, '
            f'{"kept" if family in kept else "left"}')
    return kept


def _fit_locks_direction(front_path, keys, side, turned_path, picture_path=None):
    lines = []
    front, turned = Decomposition(front_path), Decomposition(turned_path)
    moved = fit_locks_on_turned(front, turned, keys, side, lines.append)
    if picture_path:
        picture, _ = placed_illustration(picture_path, front.W, front.H)
        moved = keep_where_picture_agrees(front, turned, keys, moved, side, picture, lines.append)
    return moved, lines


# ---------------------------------------------------------------- baking

def turned_position(key, qx, qy):
    x0, y0, x1, y1 = key['box']
    g = key['grid']
    back = np.array(key['back'], np.float32).reshape(g, g, 2)
    xs = np.linspace(x0, x1, g); ys = np.linspace(y0, y1, g)
    offsets = back.reshape(-1, 2)
    tx, ty = qx.astype(np.float32).copy(), qy.astype(np.float32).copy()
    for _ in range(30):
        bx, by = sample(offsets, xs, ys, tx, ty)
        tx, ty = qx - bx, qy - by
    return tx, ty


# A decomposition paints a part's hidden side whole, and some parts lie over
# others they should not cover: the face's crown over back hair the front hair
# does not reach (a band of skin across the top of the head); the front hair's
# pale wash where it guessed hair over the hair behind (h13: a grey patch
# beside an earring, which swung out from the earring and parted from the dark
# hair on a turn). The picture says what is on top: where such a part is on
# top, the picture is far from it (RGB distance over CUT_DIFFERENT) and close
# to what lies under it (under CUT_MATCH, and nearer by CUT_GAIN), the part is
# cut away.
PAINTED_OVER = ('face', 'neck', 'ears-r', 'ears-l', 'ears', 'topwear')
CUT_DIFFERENT = 35
CUT_MATCH = 30
CUT_GAIN = 20
CUT_MIN_AREA = 30
CUT_RIM = 4


# A decomposition redraws what it separates: a clip's star comes out soft and
# off-colour. What shows of a layer at rest is the picture itself, so its
# interior there (opaque, nothing over it, PICTURE_INSET px in from where
# another layer begins, which keeps the edges' blend) takes the picture's
# colours, where it is the same art redrawn (within PICTURE_MATCH). Other art
# (an earring the decomposition drew as hair) is left for the import to
# recover as its own piece, and so are the pieces found missing (`keep`).
PICTURE_INSET = 2
PICTURE_MATCH = 60
# Between an earring's arms and links (its notches, closed up to SWING_NOTCH
# px) the hair shows at rest, cut to the earring's outline: taken from the
# picture, those cut-outs stay on the hair as the earring swings away, pale
# hooks among the decomposition's strands. There the hair keeps its own.
SWING_NOTCH = 15


def paint_from_picture(front, picture, log, keep=None):
    """Gives each layer's interior that shows at rest the picture's colours where it is the same art."""
    over = np.zeros((front.H, front.W), np.float32)
    earrings = np.zeros((front.H, front.W), np.uint8)
    for name in front.order:
        if name.split('-')[0] == 'earwear':
            earrings |= (front.layers[name][..., 3] > 0.05).astype(np.uint8)
    notch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SWING_NOTCH, SWING_NOTCH))
    notches = cv2.morphologyEx(earrings, cv2.MORPH_CLOSE, notch) > 0
    report = {}
    for name in reversed(front.order):
        layer = front.layers[name]
        same = picture_distance(layer[..., :3], picture) < PICTURE_MATCH
        shows = (layer[..., 3] > 0.95) & (over < 0.05) & same
        if keep is not None:
            shows &= ~keep
        if name.split('-')[0] != 'earwear':
            shows &= ~notches
        shows = cv2.erode(shows.astype(np.uint8), np.ones((2 * PICTURE_INSET + 1, 2 * PICTURE_INSET + 1), np.uint8)) > 0
        if shows.any():
            layer[shows, :3] = picture[shows]
            report[name] = int(shows.sum())
        over = np.maximum(over, layer[..., 3])
    log(f'painted from the picture {sum(report.values())} px')
    return report


def cut_garment_under_face(front, log):
    """
    The garment a decomposition guesses under the chin (a collar's edge the
    face hides at rest) comes out when the chin rises, over the neck's faded
    top: no garment reaches up behind the face, so it goes.
    """
    face = front.layers.get('face')
    if face is None or 'topwear' not in front.layers:
        return 0
    li = front.order.index('face')
    if front.order.index('topwear') > li:
        return 0
    hidden = (face[..., 3] > 0.5) & (front.layers['topwear'][..., 3] > 0)
    front.layers['topwear'][..., 3] *= ~hidden
    log(f'cut the garment under the face: {int(hidden.sum())} px')
    return int(hidden.sum())


# A hole the picture cuts in a garment (cut_by_picture), smaller than this
# share of it, where the picture shows a front lock's colour more than the
# garment's and the lock touches it, is that lock hanging over the garment.
HAIR_HOLE = 0.01
HAIR_GARMENTS = ('topwear', 'neckwear')
# Where the picture's hair goes on past the hole, over this share of a band
# just outside it (HAIR_HOLE_BAND), the hole is a torn-off piece of a strand the
# decomposition put in the coat: on the lock it would be a block of its own.
HAIR_HOLE_TORN = 0.3
HAIR_HOLE_BAND = 9
# Hair or garment there is told by the picture's colour: nearer the lock's or
# one of the garment's main colours around the hole (HAIR_HOLE_COLOURS within
# HAIR_HOLE_RING, a colour with less than HAIR_HOLE_MINOR of the ring not one).
HAIR_HOLE_RING = 15
HAIR_HOLE_COLOURS = 3
HAIR_HOLE_MINOR = 0.2


def hair_through_garment(front, picture, uncut, log):
    """
    The picture shows a lock over the coat where the decomposition has it
    behind, in the back hair: cutting the coat there leaves a hole, which
    reads as the lock at rest, but the lock turns and the hole stays, back
    hair in the coat. The coat gets back what the cut took (`uncut`, its
    alpha before), and the lock it touches takes what of the hole the picture
    shows as hair, in the picture's colours (not the back hair's, a block of
    another shade), unless that hair goes on past the hole.
    """
    locks = [n for n in front.order if n == 'front hair' or LOCK_LAYER.match(n)]
    if not locks:
        return 0
    moved = {}
    for name in [n for n in front.order if n in uncut]:
        garment = front.layers[name]
        gi = front.order.index(name)
        above = [l for l in locks if front.order.index(l) > gi]
        if not above:
            continue
        drawn = garment[..., 3] > 0.5
        n, gaps, stats, _ = cv2.connectedComponentsWithStats((~drawn).astype(np.uint8), connectivity=4)
        border = set(np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]])))
        below = np.full((front.H, front.W), '', dtype=object)
        for under in front.order[:gi]:
            below[front.layers[under][..., 3] > 0.5] = under
        for g in range(1, n):
            if g in border or stats[g, 4] >= HAIR_HOLE * drawn.sum():
                continue
            hole = gaps == g
            if (below[hole] == 'back hair').mean() < 0.5 or (uncut[name][hole] > 0.5).mean() < 0.5:
                continue
            x0, y0, w, h = stats[g, :4]
            k = 2 * max(w, h) + 1
            around = cv2.dilate(hole.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            count, lock = max((int((around & (front.layers[l][..., 3] > 0.95)).sum()), l) for l in above)
            if not count:
                continue
            ring = (cv2.dilate(hole.astype(np.uint8), np.ones((HAIR_HOLE_RING, HAIR_HOLE_RING), np.uint8)) > 0) & ~hole & (garment[..., 3] > 0.98)
            if ring.sum() < HAIR_HOLE_COLOURS:
                continue
            _, which, centres = cv2.kmeans(garment[ring, :3].astype(np.float32), HAIR_HOLE_COLOURS, None,
                                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3), 3, cv2.KMEANS_PP_CENTERS)
            main = centres[np.bincount(which.ravel(), minlength=HAIR_HOLE_COLOURS) / len(which) >= HAIR_HOLE_MINOR]
            L = front.layers[lock]
            hair = np.median(L[around & (L[..., 3] > 0.95), :3], axis=0)
            seen = (cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (garment[..., 3] < uncut[name])
            band = ((cv2.dilate(hole.astype(np.uint8), np.ones((HAIR_HOLE_BAND, HAIR_HOLE_BAND), np.uint8)) > 0)
                    & ~seen & (garment[..., 3] > 0.98) & (L[..., 3] < 0.5))
            py, px = np.nonzero(seen | band)
            hairlike = np.zeros_like(seen)
            hairlike[py, px] = (np.linalg.norm(picture[py, px] - hair, axis=-1)
                                < np.linalg.norm(picture[py, px, None] - main, axis=-1).min(-1))
            if hairlike[hole].mean() < 0.5:
                continue
            torn = band.any() and hairlike[band].mean() > HAIR_HOLE_TORN
            garment[seen, 3] = uncut[name][seen]
            if not torn:
                cover = cv2.GaussianBlur((hairlike & seen).astype(np.float32), (0, 0), 0.7) * seen
                onto = cover > L[..., 3]
                L[onto, :3] = picture[onto]
                L[onto, 3] = cover[onto]
            moved.setdefault(name, []).append((int(x0 + w // 2), int(y0 + h // 2), int(hole.sum()), 'closed' if torn else lock))
    if moved:
        log(f'hair through the garment (x, y, px, lock or closed) {moved}')
    return sum(len(v) for v in moved.values())


def cut_by_picture(front, picture, log, lift=False):
    """
    Cuts each of PAINTED_OVER and the front hair where the picture shows what
    lies under it instead. With `lift`, an ornament under it the picture shows
    on top is not uncovered by a hole that would open as it moves: it goes over
    the part, which is filled from around under it.
    """
    report = {}
    hair = [n for n in front.order if n == 'front hair' or LOCK_LAYER.match(n)]
    owner = now = None
    for name in [n for n in PAINTED_OVER if n in front.layers] + hair:
        if owner is None:
            # As the front stands: the same for every part until one is cut.
            owner = front.owner()
            now = picture_distance(front.composite(), picture)
        stale = False
        on_top = owner == name
        under, below, _ = composite_of(front, [n for n in front.order if n != name])
        then = picture_distance(under, picture)
        cut = on_top & (now > CUT_DIFFERENT) & (then < CUT_MATCH) & (now - then > CUT_GAIN)
        # Thin strokes too (a guessed edge under the chin): the picture shows what lies under them.
        cut = cv2.morphologyEx(cut.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cut)
        cut = np.isin(lab, [k for k in range(1, n) if stats[k, 4] >= CUT_MIN_AREA])
        if lift and cut.any():
            cut = lift_ornaments(front, name, cut, below, log)
            # It may have moved an ornament over the part and filled under it.
            stale = True
        if cut.any():
            # The cut's rim, the two drawings blended, goes too where the picture is nearer what lies under.
            k = 2 * CUT_RIM + 1
            rim = (cv2.dilate(cut.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~cut & (front.layers[name][..., 3] > 0)
            cut |= rim & (then < now)
            soft = cv2.GaussianBlur(cv2.dilate(cut.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (5, 5), 0)
            front.layers[name][..., 3] *= 1 - np.clip(soft, 0, 1)
            report[name] = int(cut.sum())
            stale = True
        if stale:
            owner = now = None
    log(f'cut by the picture {report}')
    return report


# An ornament the decomposition put under a part (a choker under the chest's
# skin) shows through where the part is cut, and the hole opens as soon as the
# ornament moves on its own key. The picture shows it on top: it goes over the
# part, and the part is filled from around under it (LIFT_RADIUS). Where the
# part covers it more than the picture shows it on top (LIFT_SHOWN), the
# ornament does pass under the part (a pendant under a shirt): neither moves,
# and the part is not cut there.
LIFT_RADIUS = 6
LIFT_SHOWN = 0.5


def lift_ornaments(front, name, cut, below, log):
    """Takes out of `cut` what uncovers an ornament, lifting the ornament over `name` where the picture says so."""
    layer = front.layers[name]
    for i in sorted(set(np.unique(below[cut])) - {-1}):
        other = front.order[i]
        if other.split('-')[0] not in RESTORE_LAYERS or i > front.order.index(name):
            continue
        shown = cut & (below == i)
        cut &= ~shown
        if shown.sum() < CUT_MIN_AREA:
            continue
        overlap = (front.layers[other][..., 3] > 0.5) & (layer[..., 3] > 0.5)
        if shown.sum() < LIFT_SHOWN * overlap.sum():
            log(f'{other} stays under {name}: the picture shows {int(shown.sum())} of {int(overlap.sum())} px on top')
            continue
        hidden = cv2.dilate((overlap | shown).astype(np.uint8), np.ones((2 * CUT_RIM + 1, 2 * CUT_RIM + 1), np.uint8)) > 0
        # The part's own holes under it (where only the ornament was drawn) close too.
        k = 4 * LIFT_RADIUS + 1
        closed = cv2.morphologyEx(layer[..., 3], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        layer[..., 3] = np.where(hidden, np.maximum(layer[..., 3], closed), layer[..., 3])
        inside = hidden & (layer[..., 3] > 0)
        if inside.any():
            # Only the part itself is read: a transparent pixel's colour is black, and
            # read beside an ornament hanging past the part's edge it blackens the fill.
            ys, xs = np.nonzero(inside)
            pad = 8 * LIFT_RADIUS
            y0, y1 = max(0, ys.min() - pad), min(front.H, ys.max() + 1 + pad)
            x0, x1 = max(0, xs.min() - pad), min(front.W, xs.max() + 1 + pad)
            part, mine = layer[y0:y1, x0:x1], inside[y0:y1, x0:x1]
            rgb = (np.clip(part[..., :3], 0, 1) * 255).astype(np.uint8)
            unknown = mine | (part[..., 3] < 0.5)
            filled = cv2.inpaint(rgb, unknown.astype(np.uint8), LIFT_RADIUS, cv2.INPAINT_TELEA)
            part[mine, :3] = filled[mine].astype(np.float32) / 255
        cut &= ~hidden
        front.order.remove(other)
        front.order.insert(front.order.index(name) + 1, other)
        log(f'lifted {other} over {name} ({int(shown.sum())} px shown on top), filled {int(inside.sum())} px under it')
    return cut


# A decomposition draws the eyes whole and over the front hair (eyes drawn
# through the bangs, as much art has them). Where the picture shows the hair
# over an eye instead (a lock hanging over it), the lock goes over the eyes:
# it does when over HAIR_OVER_EYES of where it and the eyes overlap the picture
# is nearer the lock's colour than the eyes' (by HAIR_OVER_EYES_MARGIN).
HAIR_OVER_EYES = 0.5
HAIR_OVER_EYES_MARGIN = 10
EYE_PARTS = ('eyewhite', 'irides', 'eyelash', 'eyebrow')


def raise_hair_over_eyes(front, picture, log):
    """Moves the front hair the picture shows over the eyes above them."""
    eyes = [n for n in front.order if n.split('-')[0] in EYE_PARTS]
    locks = [n for n in front.order if n == 'front hair' or LOCK_LAYER.match(n)]
    if not eyes or not locks:
        return []
    eye_rgb, _, eye_a = composite_of(front, eyes)
    top = max(front.order.index(n) for n in eyes)
    raised = []
    for name in locks:
        if front.order.index(name) > min(front.order.index(n) for n in eyes):
            continue
        lock = front.layers[name]
        overlap = (lock[..., 3] > 0.5) & (eye_a > 0.5)
        if overlap.sum() < MIN_MISSING_AREA:
            continue
        to_lock = picture_distance(lock[..., :3], picture)[overlap]
        to_eyes = picture_distance(eye_rgb, picture)[overlap]
        shown = float((to_lock + HAIR_OVER_EYES_MARGIN < to_eyes).mean())
        if shown >= HAIR_OVER_EYES:
            raised.append((name, shown, int(overlap.sum())))
    if raised:
        # Over the eyes, in their own order among themselves.
        names = [n for n, _, _ in raised]
        rest = [n for n in front.order if n not in names]
        top = max(rest.index(n) for n in eyes)
        front.order[:] = rest[:top + 1] + names + rest[top + 1:]
    if raised:
        log(f'front hair over the eyes: {[(n, round(s, 2), a) for n, s, a in raised]}')
    return raised


# The face's crown, painted whole, reaches up under the back hair over the
# skull. Front hair that does not reach the back of the head leaves it to come
# out as skin when the head turns (Myriad paints the face under hair as plain
# skin). Above the hairline the face is cut: the back hair is the scalp there.
# The hairline is the highest forehead that shows at rest (patches of skin of
# CROWN_MIN_SKIN px or more, up to CROWN_FOREHEAD eye spans above the eyes;
# 0.25-0.43 on every character so far), less CROWN_MARGIN eye spans for the
# forehead under the bangs. The forehead lies between the eyes' outer corners:
# above the eyes and outside them (CROWN_MARGIN eye spans out) are the
# temples, under the side hair, cut too, down to the eyes' middle CROWN_MARGIN
# eye spans out. The hairline rounds down to them as a quarter ellipse, flat
# over the forehead, reaching the eyes' top at their outer corners: cut
# square, the face kept a corner at each temple that a turn brought out past
# the side hair as a pointed ear (2026-10-13 kimono bust), and a rounded one
# still showed as a patch of skin. Where the back hair has a gap under
# them (the decomposition painted the scalp only behind the face's outline),
# hidden at rest, it is filled from the back hair around. A pixel is cut only
# where no pose would show a hole for it: at rest and at every key, it is
# still covered, or back hair lies where it goes. What shows at rest is never
# cut; the back hair is filled a little way under the face's new top edge
# as well, or the slit that opens there as face and hair turn by their own
# keys shows the backdrop between two locks as a dark fleck. A piece of what
# shows at rest left above the hairline, apart from the face (a line
# of the hair the decomposition gave the face, skin between two locks), goes
# to the lock over it: on the face it would stay put while the hair turns.
CROWN_FOREHEAD = 0.6
CROWN_MARGIN = 0.1
CROWN_MIN_SKIN = 300
CROWN_FILL_RADIUS = 8
# How far under the face's top edge the back hair is filled, in eye spans.
CROWN_UNDER = 0.1


def keyed_layer_alpha(front, name, keys, side, maps):
    """One layer's coverage drawn at its key for `side` (rest when None). maps: the lattices' maps by family, kept by the caller."""
    a = front.layers[name][..., 3]
    family = family_of(name)
    key = keys.get(family, {}).get(side) if side else None
    if key is not None:
        if family not in maps:
            maps[family] = lattice_maps(key, front.W, front.H)
        a = cv2.remap(a, *maps[family], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # The lattice clamps past its box; the layer itself is not there.
        x0, y0, x1, y1 = (int(round(v)) for v in key['box'])
        inside = np.zeros_like(a)
        inside[max(0, y0):max(0, y1 + 1), max(0, x0):max(0, x1 + 1)] = 1
        a = a * inside
    return a


def keyed_alpha(front, names, keys, side):
    """The coverage of the given layers drawn at their keys for `side` (rest when None)."""
    cover = np.zeros((front.H, front.W), np.float32)
    maps = {}
    for name in names:
        cover = np.maximum(cover, keyed_layer_alpha(front, name, keys, side, maps))
    return cover


def bare_above(front, keys, side, at):
    """
    For each layer index in `at`, where the layers above it, drawn at their
    keys for `side`, leave it bare (coverage under 0.5): keyed_alpha(front,
    front.order[i + 1:], keys, side) < 0.5, with each layer drawn once for all
    of them rather than once for each layer under it. The maximum is the same
    in any order.
    """
    cover = np.zeros((front.H, front.W), np.float32)
    maps = {}
    out = {}
    # A family's maps are kept until its last layer down (two ears, an eye's parts) and no longer.
    last = {family_of(name): i for i, name in reversed(list(enumerate(front.order)))}
    for i in range(len(front.order) - 1, -1, -1):
        if i in at:
            out[i] = cover < 0.5
        if i > min(at, default=len(front.order)):
            cover = np.maximum(cover, keyed_layer_alpha(front, front.order[i], keys, side, maps))
        if last.get(family_of(front.order[i])) == i:
            maps.pop(family_of(front.order[i]), None)
    return out


# A hat turns with the head, and so does the top of the fringe under it, but
# each is fitted on its own: on a turn the fringe slid out from under the brim
# and bared its hidden top, which no turned drawing has. Where a hat over it
# covers a lock, the lock goes as the hat does; below the brim it comes back
# to its own key over about GLUE_SOFT px. The lock's lattice is taken finer
# (GLUE_GRID) so the brim's line is followed. Only a hat (is_hat): a clip's
# key carries a rigid piece over a box mostly empty, and a lock glued to it
# shears against its own key and turns over.
GLUE_SOFT = 12
GLUE_GRID = 25


def glue_under_hat(front, keys, log):
    """Locks covered by a hat go as the hat does there, on every turn."""
    if 'headwear' not in keys:
        return
    hats = [i for i, n in enumerate(front.order) if is_hat(front, n)]
    report = {}
    for li, name in enumerate(front.order):
        family = lock_family(name) or (BAKED.get(name) if BAKED.get(name) == 'front-hair' else None)
        if not family or family not in keys:
            continue
        hat = np.zeros((front.H, front.W), np.float32)
        for i in hats:
            if i > li:
                hat = np.maximum(hat, front.layers[front.order[i]][..., 3])
        under = (hat > 0.9) & (front.layers[name][..., 3] > 0.25)
        if under.sum() < MIN_MISSING_AREA:
            continue
        outside = cv2.distanceTransform((hat <= 0.9).astype(np.uint8), cv2.DIST_L2, 5)
        weight = np.exp(-outside / GLUE_SOFT).astype(np.float32)
        for side, key in list(keys[family].items()):
            hat_key = keys['headwear'].get(side)
            if key is None or hat_key is None:
                continue
            fine = sub_lattice(key, key['box'], GLUE_GRID)
            g = GLUE_GRID
            x0, y0, x1, y1 = fine['box']
            gx, gy = np.meshgrid(np.linspace(x0, x1, g), np.linspace(y0, y1, g))
            gx, gy = gx.ravel(), gy.ravel()
            own = np.asarray(fine['back'], np.float32).reshape(-1, 2)
            hg = hat_key['grid']
            hx0, hy0, hx1, hy1 = hat_key['box']
            hb = np.asarray(hat_key['back'], np.float32).reshape(-1, 2)
            bx, by = sample(hb, np.linspace(hx0, hx1, hg), np.linspace(hy0, hy1, hg), gx, gy)
            # Where the point lands at rest, by the lock's own key.
            rx = np.clip(np.round(gx + own[:, 0]).astype(int), 0, front.W - 1)
            ry = np.clip(np.round(gy + own[:, 1]).astype(int), 0, front.H - 1)
            w = weight[ry, rx][:, None]
            back = own * (1 - w) + np.stack([bx, by], 1) * w
            keys[family][side] = dict(key, box=fine['box'], grid=g, back=[float(v) for v in back.ravel()])
            report[f'{family} {side}'] = int((w > 0.5).sum())
    if report:
        log(f'glued under the hat {report}')


# A twin tail hangs from a tie at the side of the head. Turned drawings keep
# it near where it was, swinging in towards the neck while the face goes the
# other way (as a head turning about its own axis would): the head seems to
# turn under a wig that stays. Where it is tied on both sides, the rear hair
# hanging beside the face, below TIED_ROOT_DROP of its height, from an ornament
# tied on it (a ribbon, a scrunchie), and that ornament, are carried along with the head by
# HANGING_CARRY of the face's move, whole from the tie down; the hair above it
# comes back to its fitted key over HANGING_SOFT px, the edge feathered by
# HANGING_FEATHER px.
TIED_ROOT_DROP = 0.3
HANGING_CARRY = 0.7
HANGING_SOFT = 40
HANGING_FEATHER = 6
HANGING_TIE_AREA = 0.01


def carry_hanging_hair(front, keys, log):
    """Twin tails and the ties on them go along with the head on a turn."""
    if 'face' not in keys or 'back-hair' not in keys:
        return
    face = front.layers['face'][..., 3] > 0.5 if 'face' in front.layers else None
    back = [n for n in front.order if family_of(n) == 'back-hair']
    if face is None or not face.any() or not back:
        return
    fy, fx = np.nonzero(face)
    fx0, fx1, fy0, fy1 = fx.min(), fx.max(), fy.min(), fy.max()
    hair = np.zeros((front.H, front.W), bool)
    for n in back:
        hair |= front.layers[n][..., 3] > 0.5
    ties = np.zeros((front.H, front.W), bool)
    for n in front.order:
        if family_of(n) == 'headwear' or n.split('-')[0] == 'headwear':
            ties |= front.layers[n][..., 3] > 0.5
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ties.astype(np.uint8))
    weight = np.zeros((front.H, front.W), np.float32)
    rows = np.arange(front.H, dtype=np.float32)[:, None]
    low = fy0 + TIED_ROOT_DROP * (fy1 - fy0)
    found = []
    for zone in (np.arange(front.W) < fx0, np.arange(front.W) > fx1):
        # The tie: an ornament beside the face, below its top, sitting on rear hair.
        tied = [k for k in range(1, count)
                if stats[k, cv2.CC_STAT_AREA] >= HANGING_TIE_AREA * face.sum()
                and zone[int(centers[k][0])] and centers[k][1] > low
                and (hair & (labels == k)).sum() > 0.2 * stats[k, cv2.CC_STAT_AREA]]
        if not tied:
            continue
        k = max(tied, key=lambda k: stats[k, cv2.CC_STAT_AREA])
        top = stats[k, cv2.CC_STAT_TOP]
        # Whole from the tie down, so the tie and the hair under it go as one.
        lobe = (hair & zone[None, :]).astype(np.float32) * np.clip((rows - top + HANGING_SOFT) / HANGING_SOFT, 0, 1)
        lobe[labels == k] = 1
        weight = np.maximum(weight, lobe)
        found.append((round(centers[k][0]), round(centers[k][1])))
    # Tied on both sides: a pair of tails (or of buns). One tied side alone (a
    # side braid, a bun over long hair) carried would take that side's long hair
    # with the head and leave the other side's behind.
    if len(found) < 2:
        return
    weight = cv2.GaussianBlur(weight, (0, 0), HANGING_FEATHER)
    sy, sx = fy[::7], fx[::7]
    report = {}
    for side in ('plus', 'minus'):
        face_key = keys['face'].get(side)
        if face_key is None:
            continue
        tx, ty = turned_position(face_key, sx.astype(np.float32), sy.astype(np.float32))
        carry = HANGING_CARRY * np.array([np.mean(tx - sx), np.mean(ty - sy)], np.float32)
        for family in ('back-hair', 'headwear'):
            key = keys.get(family, {}).get(side)
            if key is None:
                continue
            g = key['grid']
            x0, y0, x1, y1 = key['box']
            gx, gy = np.meshgrid(np.linspace(x0, x1, g), np.linspace(y0, y1, g))
            own = np.asarray(key['back'], np.float32).reshape(-1, 2)
            # A lattice point that lands on the tail at rest is carried: the tail is
            # found further along. Where it lands is where it lands once carried.
            w = np.zeros((g * g, 1), np.float32)
            for _ in range(4):
                rx = np.clip(np.round(gx.ravel() + own[:, 0] - w[:, 0] * carry[0]).astype(int), 0, front.W - 1)
                ry = np.clip(np.round(gy.ravel() + own[:, 1] - w[:, 0] * carry[1]).astype(int), 0, front.H - 1)
                w = weight[ry, rx][:, None]
            moved = own - w * carry
            keys[family][side] = dict(key, back=[float(v) for v in moved.ravel()])
        report[side] = [round(float(v)) for v in carry]
    log(f'carried the hanging hair at {found} along with the head {report}')


# A hat's lining is drawn only where it shows: under a lock hanging over it
# there is none, and the lock swinging on a tilt bares the hair behind the
# hat (and slivers of lining left between its strands). The lining runs on
# beneath the locks over it, and into the slits between their strands, by
# HAT_UNDER px from where its edge follows a lock's (it was cut there by the
# lock), not from where it crosses a lock (the brim's own edge), so it does
# not reach past the brim.
HAT_UNDER = 24
# Hat colours this near the hair's (RGB, 0-1) are strands drawn onto it.
HAT_NOT_HAIR = 0.15


def hat_under_locks(front, log):
    """Runs a hat's lining on beneath the locks hanging over it."""
    report = {}
    ring = np.ones((3, 3), np.uint8)
    for li, name in enumerate(front.order):
        # A clip's ribbon run on under the hair shows as a dark band when it turns.
        if not is_hat(front, name):
            continue
        locks = [n for n in front.order[li + 1:] if lock_family(n) or BAKED.get(n) == 'front-hair']
        if not locks:
            continue
        layer = front.layers[name]
        over = np.max([front.layers[n][..., 3] for n in locks], 0) > 0.5
        # The hat itself, not slivers of it between strands.
        hat = cv2.morphologyEx((layer[..., 3] > 0.5).astype(np.uint8), cv2.MORPH_OPEN, ring)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hat)
        if n < 2:
            continue
        hat = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        rim = hat.astype(bool) & ~(cv2.erode(hat, ring) > 0)
        lock_rim = over & ~(cv2.erode(over.astype(np.uint8), ring) > 0)
        cut = rim & (cv2.dilate(lock_rim.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        crossing = rim & ~cut & (cv2.dilate(over.astype(np.uint8), ring) > 0)
        from_cut = cv2.distanceTransform((~cut).astype(np.uint8), cv2.DIST_L2, 5)
        from_crossing = cv2.distanceTransform((~crossing).astype(np.uint8), cv2.DIST_L2, 5)
        # The slits between a lock's strands too: the picture has the lining there.
        slits = cv2.morphologyEx(over.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LOCK_CLOSE + 1, 2 * LOCK_CLOSE + 1))) > 0
        new = slits & ~hat.astype(bool) & (from_cut <= HAT_UNDER) & (from_cut < from_crossing) & (layer[..., 3] < 0.5)
        if new.sum() < MIN_MISSING_AREA:
            continue
        ys, xs = np.nonzero(new)
        pad = 2 * HAT_UNDER
        y0, y1 = max(0, ys.min() - pad), min(front.H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(front.W, xs.max() + pad + 1)
        rgb = (np.clip(layer[y0:y1, x0:x1, :3], 0, 1) * 255).astype(np.uint8)
        # Coloured from the hat, not the strands drawn onto its edge.
        hair = np.median(np.concatenate([front.layers[n][..., :3][front.layers[n][..., 3] > 0.5] for n in locks]), 0)
        known = (cv2.erode(hat, ring, iterations=2) > 0) & (np.linalg.norm(layer[..., :3] - hair, axis=2) > HAT_NOT_HAIR)
        drawn = cv2.inpaint(rgb, 1 - known[y0:y1, x0:x1].astype(np.uint8), UNDER_PIECE_RADIUS, cv2.INPAINT_TELEA)
        layer[ys, xs, :3] = drawn[ys - y0, xs - x0].astype(np.float32) / 255
        layer[ys, xs, 3] = 1.0
        report[name] = int(new.sum())
    if report:
        log(f'ran the hat on under the locks {report}')


def cut_crown(front, keys, log):
    """Cuts the face above its hairline and at the temples where no pose shows a hole for it."""
    if 'face' not in front.layers:
        return 0
    face = front.layers['face']
    shows = cv2.morphologyEx(((front.owner() == 'face') & (face[..., 3] > 0.5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    eyes = np.zeros((front.H, front.W), bool)
    for name in front.order:
        if name.split('-')[0] in ('eyewhite', 'irides', 'eyelash'):
            eyes |= front.layers[name][..., 3] > 0.5
    if not eyes.any():
        log('cut the crown: no eyes')
        return 0
    ey, ex = np.nonzero(eyes)
    span = float(ex.max() - ex.min())
    n, lab, stats, _ = cv2.connectedComponentsWithStats(shows)
    tops = [stats[k, 1] for k in range(1, n)
            if stats[k, 4] >= CROWN_MIN_SKIN and stats[k, 1] >= ey.min() - CROWN_FOREHEAD * span]
    if not tops:
        log('cut the crown: no forehead shows')
        return 0
    hairline = int(min(tops) - CROWN_MARGIN * span)
    margin = int(CROWN_MARGIN * span)
    out = np.abs(np.arange(front.W) - (ex.min() + ex.max()) / 2) - span / 2
    t = np.clip(1 + out / (span / 2), 0, 1)
    line = hairline + max(0, ey.min() - hairline) * (1 - np.sqrt(1 - t * t))
    # Past the eyes' outer corners the side hair covers the temple down to the eyes' middle.
    line += (ey.mean() - ey.min()) * np.clip(out / max(1, margin), 0, 1)
    zone = np.arange(front.H)[:, None] < line[None, :]
    cut = zone & (face[..., 3] > 0) & ~(cv2.dilate(shows, np.ones((5, 5), np.uint8)) > 0)
    li = front.order.index('face')
    above = front.order[li + 1:]
    back = [name for name in front.order[:li] if name in FAMILIES['back-hair']]
    if back:
        hair = front.layers[back[0]]
        covered = keyed_alpha(front, above, keys, None) > 0.9
        # Under the face's new top edge too: the face and the back hair turn
        # by their own keys, and a slit between them shows through the locks.
        reach = 2 * int(CROWN_UNDER * span) + 1
        under = (cv2.dilate(cut.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0) & (face[..., 3] > 0) & ~cut
        gap = ((cut & covered) | under) & (hair[..., 3] < 0.5)
        if gap.sum() >= 50:
            rgb = (np.clip(hair[..., :3], 0, 1) * 255).astype(np.uint8)
            unknown = (hair[..., 3] < 0.5).astype(np.uint8)
            filled = cv2.inpaint(rgb, unknown, CROWN_FILL_RADIUS, cv2.INPAINT_TELEA)
            hair[gap, :3] = filled[gap].astype(np.float32) / 255
            hair[gap, 3] = 1.0
            log(f'filled {int(gap.sum())} px of {back[0]} under the crown')
    face_keys = keys.get('face', {})
    poses = [None] + [s for s in SIDES if s in face_keys]
    if not cut.any():
        poses = []

    def kept_at(side):
        """Where the parts over the face, or the back hair under it, cover it at a pose's keys (they stay as they are below)."""
        return (keyed_alpha(front, above, keys, side) > 0.9) | (keyed_alpha(front, back, keys, side) > 0.9)

    for side, kept in zip(poses, per_side(kept_at, poses)):
        qy, qx = np.nonzero(cut)
        if not len(qy):
            break
        if side is None:
            tx, ty = qx, qy
        else:
            tx, ty = turned_position(face_keys[side], qx.astype(np.float32), qy.astype(np.float32))
        ix = np.clip(np.round(tx).astype(int), 0, front.W - 1); iy = np.clip(np.round(ty).astype(int), 0, front.H - 1)
        safe = kept[iy, ix]
        cut[qy[~safe], qx[~safe]] = False
    face[..., 3] *= 1 - cut
    log(f'cut the crown above y {hairline} and the temples: {int(cut.sum())} px')
    strays_to_locks(front, zone, log)
    return int(cut.sum())


def strays_to_locks(front, zone, log):
    """Pieces of the face above the hairline, apart from it, go to the front hair lock around them, drawn as they were."""
    face = front.layers['face']
    n, lab, stats, _ = cv2.connectedComponentsWithStats((face[..., 3] > 0).astype(np.uint8), connectivity=8)
    if n <= 2:
        return 0
    main = 1 + int(np.argmax(stats[1:, 4]))
    li = front.order.index('face')
    locks = [name for name in front.order[li + 1:] if family_of(name) and family_of(name).startswith('front-hair')]
    if not locks:
        return 0
    moved = []
    for k in range(1, n):
        piece = lab == k
        if k == main or not zone[piece].all():
            continue
        ring = cv2.dilate(piece.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        holds = [float(front.layers[name][..., 3][ring].sum()) for name in locks]
        if max(holds) <= 0:
            continue
        lock = front.layers[locks[int(np.argmax(holds))]]
        # The lock over the piece, as drawn at rest: lock over face.
        la = lock[piece, 3:4]
        fa = face[piece, 3:4]
        alpha = la + fa * (1 - la)
        rgb = (lock[piece, :3] * la + face[piece, :3] * fa * (1 - la)) / np.maximum(alpha, 1e-6)
        lock[piece, :3] = rgb
        lock[piece, 3:4] = alpha
        face[piece, 3] = 0
        moved.append((locks[int(np.argmax(holds))], int(piece.sum())))
    if moved:
        log(f'face pieces above the hairline to the locks: {moved}')
    return len(moved)


# A key is a lattice over the turned drawing, each point saying where it was at
# rest; the runtime finds each rest vertex's turned place by inverting it. Where
# the fit turns a cell over (two points' places at rest swapped, a jaw's corner
# squeezed past its neighbour), a rest point has two turned places, the
# inversion jumps between them, and the outline there folds into a spur as the
# head turns. Over the part's own pixels (UNFOLD_REACH px around), the points
# of cells landing turned over (their area at rest under UNFOLD_FLOOR of the
# cell's) are drawn toward their neighbours' offsets until none is; a cell
# only squeezed (the far eye at the full turn) is the turn as drawn. Cells
# landing off the part are left as fitted, and so are the accessories' keys,
# which carry rigid pieces over a box mostly empty.
UNFOLD_FLOOR = 0.02
UNFOLD_REACH = 2
UNFOLD_ROUNDS = 400


def lattice_cells_landed(key):
    """Per cell, its corners' places at rest (t + back(t)), and the least area ratio of its triangles there."""
    g = key['grid']
    x0, y0, x1, y1 = key['box']
    X, Y = np.meshgrid(np.linspace(x0, x1, g), np.linspace(y0, y1, g))
    at = np.stack([X, Y], -1)
    landed = at + np.asarray(key['back'], np.float64).reshape(g, g, 2)

    def area(points, a, b, c):
        A, B, C = (points[j:g - 1 + j, i:g - 1 + i] for j, i in (a, b, c))
        return (B[..., 0] - A[..., 0]) * (C[..., 1] - A[..., 1]) - (C[..., 0] - A[..., 0]) * (B[..., 1] - A[..., 1])
    corners = (((0, 0), (1, 0), (0, 1)), ((1, 1), (0, 1), (1, 0)), ((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1)))
    ratio = np.min([area(landed, *t) / area(at, *t) for t in corners], 0)
    return landed, ratio


def unfold_keys(front, keys, log):
    """Draws the points of turned-over or crushed cells over each part's pixels toward their neighbours."""
    reach = np.ones((2 * UNFOLD_REACH + 1, 2 * UNFOLD_REACH + 1), np.uint8)
    report = {}
    for family, sides in keys.items():
        names = [n for n in front.order if family_of(n) == family]
        if not names or family in ACCESSORIES:
            continue
        mask = cv2.dilate(np.any([front.layers[n][..., 3] > 0.05 for n in names], 0).astype(np.uint8), reach)
        inside = cv2.integral(mask)
        for side, key in sides.items():
            if 'back' not in key:
                continue
            landed, ratio = lattice_cells_landed(key)
            # Whether any of the part's pixels lies in each cell's landed bounds.
            g = key['grid']
            quads = np.stack([landed[:-1, :-1], landed[:-1, 1:], landed[1:, :-1], landed[1:, 1:]], 0)
            lo = np.clip(np.floor(quads.min(0)).astype(int), 0, [front.W, front.H])
            hi = np.clip(np.ceil(quads.max(0)).astype(int) + 1, 0, [front.W, front.H])
            count = (inside[hi[..., 1], hi[..., 0]] - inside[lo[..., 1], hi[..., 0]]
                     - inside[hi[..., 1], lo[..., 0]] + inside[lo[..., 1], lo[..., 0]])
            on = count > 0
            if not (on & (ratio < UNFOLD_FLOOR)).any():
                continue
            back = np.asarray(key['back'], np.float64).reshape(g, g, 2)
            fitted = back.copy()
            for _ in range(UNFOLD_ROUNDS):
                bad = on & (ratio < UNFOLD_FLOOR)
                if not bad.any():
                    break
                points = np.zeros((g, g), bool)
                for dj in (0, 1):
                    for di in (0, 1):
                        points[dj:g - 1 + dj, di:g - 1 + di] |= bad
                edge = np.pad(back, ((1, 1), (1, 1), (0, 0)), mode='edge')
                around = (edge[:-2, 1:-1] + edge[2:, 1:-1] + edge[1:-1, :-2] + edge[1:-1, 2:]) / 4
                back[points] = (back[points] + around[points]) / 2
                key['back'] = [float(v) for v in back.reshape(-1)]
                _, ratio = lattice_cells_landed(key)
            moved = np.linalg.norm(back - fitted, axis=-1)
            report[f'{family}/{side}'] = (int((moved > 0.5).sum()), round(float(moved.max()), 1))
    log(f'unfolded keys (points moved, most px) {report}')


# The light on a part changes as the head turns: a neck the raised chin no
# longer shades is lighter, one the lowered chin shades darker. Each key of
# such a part holds a multiply colour (as Cubism keys one): the mean colour of
# the part where the turned picture shows it, over the mean of the part drawn
# at that key there, relative to the same at rest.
MULTIPLY_FAMILIES = ('neck',)
MULTIPLY_MIN_PIXELS = 400
MULTIPLY_RANGE = (0.6, 1.4)


def key_multiply(front, turned, keys, front_picture, pictures, log):
    """Sets each MULTIPLY_FAMILIES key's 'multiply' colour from the pictures."""
    report = {}
    front_owner = front.owner()
    for family in MULTIPLY_FAMILIES:
        names = [n for n in FAMILIES[family] if n in front.layers]
        if not names or family not in keys:
            continue
        layer = front.family(names)
        shows = cv2.erode(np.isin(front_owner, names).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # Hidden at rest (a high collar to the chin), the part is as the decomposition drew it.
        at_rest = (front_picture[shows].mean(0) / np.maximum(layer[..., :3][shows].mean(0), 1e-3)
                   if shows.sum() >= MULTIPLY_MIN_PIXELS else np.ones(3))
        for side, t in turned.items():
            key = keys[family].get(side)
            if key is None or side not in pictures:
                continue
            drawn = remap(layer, *lattice_maps(key, front.W, front.H))
            seen = np.isin(t.owner(), names) & (drawn[..., 3] > 0.9)
            seen = cv2.erode(seen.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if seen.sum() < MULTIPLY_MIN_PIXELS:
                continue
            gain = pictures[side][seen].mean(0) / np.maximum(drawn[..., :3][seen].mean(0), 1e-3) / at_rest
            key['multiply'] = [round(float(v), 3) for v in np.clip(gain, *MULTIPLY_RANGE)]
            report[f'{family} {side}'] = key['multiply']
    log(f'multiply {report}')
    return report


# Combing hidden hair: each pixel is averaged over COMB_REACH px either side
# along the strand, whose direction is read from the hair that shows within
# about COMB_SIGMA px, or COMB_WIDE px where little shows near.
COMB_REACH = 10
COMB_SIGMA = 6
COMB_WIDE = 30
COMB_PASSES = 2


def strand_direction(rgb, known):
    """Per pixel, the unit vector along the strands of the hair `known` shows around it."""
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    w = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    tensors = []
    for s in (COMB_SIGMA, COMB_WIDE):
        n = np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-4)
        tensors.append([cv2.GaussianBlur(g * w, (0, 0), s) / n for g in (gx * gx, gy * gy, gx * gy)] + [n])
    (xx, yy, xy, near), (XX, YY, XY, _) = tensors
    t = np.clip(near / 0.3, 0, 1)
    xx, yy, xy = xx * t + XX * (1 - t), yy * t + YY * (1 - t), xy * t + XY * (1 - t)
    theta = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    return np.cos(theta), np.sin(theta)


def comb_strands(layer, region):
    """Averages `layer`'s colour along its strands inside `region`, blending in over 3 px from its edge."""
    drawn = layer[..., 3] > 0.5
    dx, dy = strand_direction(layer[..., :3], drawn & ~region)
    # Only region's pixels change (blend is 0 elsewhere): they alone are combed. Each is resampled
    # from wherever its strand runs, the whole layer, as before.
    rows, cols = np.flatnonzero(region.any(1)), np.flatnonzero(region.any(0))
    if not len(rows):
        return
    ya, yb, xa, xb = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    ys, xs = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    dx, dy = dx[ya:yb, xa:xb], dy[ya:yb, xa:xb]
    src = np.concatenate([layer[..., :3] * drawn[..., None], drawn[..., None].astype(np.float32)], 2)
    total = np.zeros((yb - ya, xb - xa, 4), src.dtype)
    for t in range(-COMB_REACH, COMB_REACH + 1):
        g = np.exp(-0.5 * (2 * t / COMB_REACH) ** 2)
        total += g * cv2.remap(src, xs + t * dx, ys + t * dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    combed = total[..., :3] / np.maximum(total[..., 3:], 1e-4)
    edge = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)[ya:yb, xa:xb]
    blend = (np.clip(edge / 3, 0, 1) * region[ya:yb, xa:xb] * (total[..., 3] > 1e-3))[..., None]
    part = layer[ya:yb, xa:xb, :3]
    layer[ya:yb, xa:xb, :3] = part * (1 - blend) + combed * blend


# The fringe's hidden top keeps the decomposition's strands, and right above
# a brim's edge they carry its shadow: when the brim and the hair part on a
# tilt, a dark band shows on the hair (the turned drawings have it there
# too). Over HAT_EDGE px above the edge the hair is the hair below it,
# mirrored across the edge, fading back to what it was over the band.
HAT_EDGE = 24


def mirror_under_brim(front, li, layer):
    """The hidden hair right above a hat's lower edge, mirrored from the hair below. Returns the px changed."""
    hat = np.zeros((front.H, front.W), np.float32)
    for above in front.order[li + 1:]:
        if is_hat(front, above):
            hat = np.maximum(hat, front.layers[above][..., 3])
    under = (hat > 0.5) & (layer[..., 3] > 0.25)
    if under.sum() < MIN_MISSING_AREA:
        return 0
    # Per pixel, how many rows down the brim ends (no further than HAT_EDGE).
    rows = np.full((front.H, front.W), HAT_EDGE + 1, np.int32)
    for y in range(front.H - 2, -1, -1):
        rows[y] = np.where(under[y], np.minimum(rows[y + 1] + 1, HAT_EDGE + 1), 0)
    band = under & (rows <= HAT_EDGE)
    ys, xs = np.nonzero(band)
    my = ys + 2 * rows[ys, xs] - 1
    ok = my < front.H
    ys, xs, my = ys[ok], xs[ok], my[ok]
    shown = (layer[my, xs, 3] > 0.5) & (hat[my, xs] < 0.5)
    ys, xs, my = ys[shown], xs[shown], my[shown]
    w = np.clip(2 - 2 * rows[ys, xs] / HAT_EDGE, 0, 1)[:, None]
    layer[ys, xs, :3] = layer[ys, xs, :3] * (1 - w) + layer[my, xs, :3] * w
    return len(ys)


def bake(front, turned, keys, log, pictures=None, comb=False):
    """
    Hidden pixels of the parts a turn uncovers, from the turned drawings where
    the same part is on top: their pictures' colours when given (side -> RGB)
    and the decomposition's part looks like them there, else the turned
    decompositions'.
    """
    owners = {side: t.owner() for side, t in turned.items()}
    report = {}
    sources = {}

    def source(side, t, names):
        """A turned decomposition's part, with the picture's colours where the two agree: the same for every layer that asks."""
        kept = (side, tuple(names))
        if kept not in sources:
            src = t.family(names)
            if pictures and side in pictures:
                # The picture where the decomposition's part is what it shows (not other art it took in).
                agrees = picture_distance(src[..., :3], pictures[side]) < BURIED_MATCH
                src = np.concatenate([np.where(agrees[..., None], pictures[side], src[..., :3]), src[..., 3:4]], 2)
            sources[kept] = src
        return sources[kept]
    if not hasattr(front, 'unbaked'):
        front.unbaked = {name: front.layers[name][..., :3].copy() for name in front.order
                         if BAKED.get(name) or lock_family(name)}
    unbaked = front.unbaked
    # Whether what lies over a layer, at its keys for a turn, leaves it bare: asked for the back hair,
    # and for every baked layer when combing. Coverage alone, which baking leaves as it is.
    asks = {li for li, name in enumerate(front.order)
            if (BAKED.get(name) or lock_family(name)) in keys
            and ((BAKED.get(name) or lock_family(name)) == 'back-hair' or comb)}
    # Every turn's at once (the layers' coverage is all they read).
    bares = dict(zip(turned, per_side(lambda side: bare_above(front, keys, side, asks), turned))) if asks else {}
    for li, name in enumerate(front.order):
        family = BAKED.get(name) or lock_family(name)
        if not family or family not in keys:
            continue
        layer = front.layers[name]
        # What only an earring covers is no turn's to bare: the earring swings
        # off it, and the turned drawings have the earring near there, its
        # outline in their hair. It keeps the decomposition's own.
        cover = np.zeros((front.H, front.W), np.float32)
        for above in front.order[li + 1:]:
            if above.split('-')[0] != 'earwear':
                cover = np.maximum(cover, front.layers[above][..., 3])
        hidden = (layer[..., 3] > 0.25) & (cover > 0.9)
        # In the last bake only (where it combs), as the keys are refined on the
        # first: the part starts again from the decomposition's colours, and
        # only what a turn bares is taken (below).
        if comb:
            layer[hidden, :3] = unbaked[name][hidden]
        qy, qx = np.nonzero(hidden)
        filled = np.zeros((front.H, front.W), bool)
        revealed = np.zeros(len(qx), bool)
        out = layer.copy()
        taken = {}
        for side, t in turned.items():
            key = keys[family].get(side)
            if key is None:
                continue
            tx, ty = turned_position(key, qx.astype(np.float32), qy.astype(np.float32))
            ix = np.clip(np.round(tx).astype(int), 0, front.W - 1); iy = np.clip(np.round(ty).astype(int), 0, front.H - 1)
            names = turned_names(family)
            mine = np.isin(owners[side][iy, ix], names)
            bare = None
            if family == 'back-hair' or comb:
                # Whether what lies over the part, at its keys for this turn, leaves it bare there.
                bare = bares[side][li][iy, ix]
            if family == 'back-hair':
                # Where nothing keyed covers it at this turn, the back hair is what shows of
                # the scalp there: whatever hair the turn has on top.
                names = names + ['front hair']
                exposed = bare
                revealed |= exposed
                mine |= exposed & np.isin(owners[side][iy, ix], names)
            if comb:
                # What stays covered on a turn (a fringe's top under a hat that
                # turns with it) is not in the turned drawing: it has other hair
                # there (the fringe's lower strands). Only what the parts over it,
                # at their keys, leave bare is taken; the rest keeps the
                # decomposition's own strands.
                mine &= bare
            mine &= ~filled[qy, qx]
            src = source(side, t, names)
            x0 = np.clip(np.floor(tx).astype(int), 0, front.W - 2); y0 = np.clip(np.floor(ty).astype(int), 0, front.H - 2)
            fx = np.clip(tx - x0, 0, 1)[:, None]; fy = np.clip(ty - y0, 0, 1)[:, None]
            vals = (src[y0, x0] * (1 - fx) * (1 - fy) + src[y0, x0 + 1] * fx * (1 - fy) +
                    src[y0 + 1, x0] * (1 - fx) * fy + src[y0 + 1, x0 + 1] * fx * fy)
            use = mine & (vals[:, 3] > 0.5)
            out[qy[use], qx[use], :3] = vals[use, :3]
            filled[qy[use], qx[use]] = True
            taken[side] = int(use.sum())
        weight = cv2.GaussianBlur(filled.astype(np.float32), (7, 7), 0) * filled
        layer[..., :3] = layer[..., :3] * (1 - weight[..., None]) + out[..., :3] * weight[..., None]
        if family == 'back-hair':
            # What a turn shows of the scalp that no turned drawing has as hair (a
            # clip or a lock on top there) keeps the decomposition's flat guess, a
            # patch duller than the hair: it is drawn from the hair around instead.
            guess = np.zeros((front.H, front.W), bool)
            guess[qy[revealed], qx[revealed]] = True
            guess &= ~filled
            if guess.sum() >= MIN_MISSING_AREA:
                rgb = (np.clip(layer[..., :3], 0, 1) * 255).astype(np.uint8)
                # Only hair that shows at rest or was taken from a turn is read.
                unknown = ((hidden & ~filled) | (layer[..., 3] < 0.25)).astype(np.uint8)
                drawn = cv2.inpaint(rgb, unknown, UNDER_PIECE_RADIUS, cv2.INPAINT_TELEA)
                layer[guess, :3] = drawn[guess].astype(np.float32) / 255
                taken['drawn'] = int(guess.sum())
        if comb and family.split(':')[0] in ('back-hair', 'front-hair') and filled.any():
            # Taken pixel by pixel from the turns and the guess between them, the
            # hidden hair is a patchwork of flat blocks with stepped edges: combed
            # along the strands it reads as hair when a turn uncovers it.
            # The decomposition's own strands, where nothing was taken, are left as drawn.
            region = filled.copy()
            if 'drawn' in taken:
                region[qy[revealed], qx[revealed]] |= True
            for _ in range(COMB_PASSES):
                comb_strands(layer, region & hidden)
        if comb and family.split(':')[0] == 'front-hair':
            taken['brim'] = mirror_under_brim(front, li, layer)
        report[name] = dict(hidden=int(hidden.sum()), **taken)
    log(f'baked {report}')
    return report


def save_psd(front, path, flattened=True):
    """flattened: with the picture of all its layers together, as a PSD handed out carries (no reader of ours wants it)."""
    from PIL import Image
    out = PSDImage.new(mode='RGBA', size=(front.W, front.H), depth=8)
    for name in front.order:
        f = front.layers[name]
        ys, xs = np.nonzero(f[..., 3] > 0)
        if len(ys) == 0:
            continue
        t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = (np.clip(f[t:b, l:r], 0, 1) * 255 + 0.5).astype(np.uint8)
        out.create_pixel_layer(Image.fromarray(crop, 'RGBA'), name=name, top=int(t), left=int(l), opacity=255)
    if not flattened:
        out._updated = False
    out.save(path)


# ---------------------------------------------------------------- entry

# A turn can hide an ear behind the hair: the turned decomposition then has one
# ear where the front has two, and fitting both onto the one pulls the hidden
# ear across the head (or off it). The hidden ear is put where the head carries
# it (ear_carrier), and fitted with the one that shows. An ear shows when this share
# of it, so carried, lies near the turned ears.
EAR_SHOWN_SHARE = 0.3
EAR_NEAR = 31
# Turned ears this far from the front's in area (the hidden one put in) are
# not ears (a decomposition that took half the head for them): they ride the
# face's key, or the back hair's (ear_carrier), instead.
EAR_AREA_RATIO = (0.4, 2.5)
# Ears fitted no better than this (IoU) are not the same ears: they ride the head.
EAR_FIT_IOU = 0.8


def ear_carrier(fits, box):
    """
    The key an ear rides when its own cannot be fitted: the face's when the
    ear lies wholly within the face's box, else the back hair's (cat ears on the
    scalp, past where the face's lattice reaches), else none.
    """
    face = fits.get('face')
    if face is not None:
        x0, y0, x1, y1 = face['box']
        if x0 <= box[0] and box[2] <= x1 and y0 <= box[1] and box[3] <= y1:
            return face, 'face'
    if fits.get('back-hair') is not None:
        return fits['back-hair'], 'back hair'
    return (face, 'face') if face is not None else (None, None)


def hidden_ears(front, turned, fits, log):
    """The front's ears the turned decomposition does not show, carried by the head's keys (RGBA), or None."""
    shown = np.zeros((turned.H, turned.W), np.uint8)
    for n in FAMILIES['ears']:
        if n in turned.layers:
            shown |= (turned.layers[n][..., 3] > 0.3).astype(np.uint8)
    near = cv2.dilate(shown, np.ones((EAR_NEAR, EAR_NEAR), np.uint8)) > 0
    ears = front.family(FAMILIES['ears'])
    n, lab = cv2.connectedComponents((ears[..., 3] > 0.3).astype(np.uint8))
    # Only when the turn shows fewer ears than the front.
    pieces = lambda labels, count: sum((labels == k).sum() >= 150 for k in range(1, count))
    shown_n, shown_lab = cv2.connectedComponents(shown)
    if pieces(shown_lab, shown_n) >= pieces(lab, n):
        return None
    out = None
    for k in range(1, n):
        if (lab == k).sum() < 150:
            continue
        ys, xs = np.nonzero(lab == k)
        key, by = ear_carrier(fits, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        if key is None:
            continue
        piece = ears.copy()
        piece[..., 3] *= (lab == k)
        carried = remap(piece, *lattice_maps(key, front.W, front.H))
        m = carried[..., 3] > 0.3
        if not m.any() or (m & near).sum() >= EAR_SHOWN_SHARE * m.sum():
            continue
        log(f'ears       one hidden by the turn ({m.sum()} px), carried by the {by}')
        if out is None:
            out = carried
        else:
            sa = carried[..., 3:4]
            out = np.concatenate([out[..., :3] * (1 - sa) + carried[..., :3] * sa, sa + out[..., 3:4] * (1 - sa)], 2)
    return out


# The KEYFORMS_SIDE_THREADS values already said to be ignored (said once each, not at every per_side).
_IGNORED_SIDE_THREADS = set()


def side_threads(sides, setting=None, log=lambda line: print(line, flush=True)):
    """
    How many turns per_side works on at once: all of them, or at most
    KEYFORMS_SIDE_THREADS (a whole number of at least 1) where a machine's
    memory is short (each turn at once holds its own pictures and covers).
    Anything else in it is not a number of threads, and is ignored, which is
    logged once.
    """
    setting = os.environ.get('KEYFORMS_SIDE_THREADS', '') if setting is None else setting
    try:
        cap = int(setting)
    except ValueError:
        cap = 0
    if setting.strip() and cap < 1 and setting not in _IGNORED_SIDE_THREADS:
        _IGNORED_SIDE_THREADS.add(setting)
        log(f'KEYFORMS_SIDE_THREADS={setting!r} is not a whole number of at least 1: ignored, all {sides} turns at once')
    return max(1, min(sides, cap) if cap >= 1 else sides)


def per_side(fn, sides):
    """
    fn(side) for each side, on threads of their own (side_threads at once),
    the answers in the sides' order. For work on one turn that reads what the
    others' does not change (most of it resampling and filtering, outside the
    interpreter's lock); whatever it would change in shared state, or log, the
    caller does with the answers, in order, as before. How many run at once
    changes nothing in the answers.
    """
    sides = list(sides)
    with ThreadPoolExecutor(max_workers=side_threads(len(sides))) as pool:
        return list(pool.map(fn, sides))


def cut_turned_by_pictures(turned, pictures, log):
    """
    Each turned decomposition cut by its own picture (side -> RGB), the turns
    beside one another (per_side): each changes only its own decomposition.
    What every turn said is logged in the turns' order, also when one fails,
    before the first failure is raised.
    """
    def cut(side):
        said = []
        try:
            cut_by_picture(turned[side], pictures[side], said.append)
        except Exception as error:
            return said, error
        return said, None

    failed = None
    for side, (said, error) in zip(pictures, per_side(cut, pictures)):
        for line in said:
            log(f'{side:5s} {line}')
        if error is not None:
            log(f'{side:5s} cut by the picture failed: {error!r}')
            failed = failed or error
    if failed is not None:
        raise failed


# How many parts of one direction are fitted at once. The four directions have a process each, and the
# Space's container sixteen CPUs: four threads a direction fill them. What a part's fit works with
# (resampling, sums over planes) runs outside the interpreter's lock.
FAMILY_THREADS = 4


def _fit_direction(front_path, turned_path):
    front = Decomposition(front_path)
    turned = Decomposition(turned_path)
    lines = []
    fits = {}

    def fitted(family):
        """One part's fit and what it said. The parts but the ears are fitted from the two decompositions
        alone, neither of which a fit changes: each on a thread of its own, taken up in their order."""
        names = FAMILIES[family]
        if not any(n in front.layers for n in names) or not any(n in turned.layers for n in names):
            return None, []
        said = []
        # The back hair turns with the whole of the hair: a turned decomposition
        # can give the crown to the front hair (h08: the back hair at 0.56-0.69
        # of its front area, the hair at 0.78-1.00), and fitted alone the back
        # hair's outline was pulled ~70 px in under it, its shine stretched across.
        fit_names = names + FAMILIES['front-hair'] if family == 'back-hair' else names
        return fit_family(front, turned, fit_names, family, said.append), said

    apart = [f for f in FAMILIES if f != 'ears']
    with ThreadPoolExecutor(max_workers=FAMILY_THREADS) as pool:
        for family, (fit, said) in zip(apart, pool.map(fitted, apart)):
            lines.extend(said)
            if fit:
                fits[family] = fit
    # The ears last: when they cannot be fitted they ride the face or the back hair.
    names = FAMILIES['ears']
    if any(n in front.layers for n in names) and any(n in turned.layers for n in names):
        hidden = hidden_ears(front, turned, fits, lines.append)
        if hidden is not None:
            turned.layers['ears-hidden'] = hidden
            turned.order.insert(0, 'ears-hidden')
            names = names + ['ears-hidden']
        front_ears = front.family(names)[..., 3] > 0.5
        ratio = (turned.family(names)[..., 3] > 0.5).sum() / max(1, front_ears.sum())
        if not EAR_AREA_RATIO[0] <= ratio <= EAR_AREA_RATIO[1]:
            ys, xs = np.nonzero(front_ears)
            key, by = ear_carrier(fits, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(xs) else (None, None)
            if key is not None:
                lines.append(f'ears        turned ears are {ratio:.1f}x the front ones: they ride the {by}')
                fits['ears'] = dict(key, fit=None)
        else:
            fit = fit_family(front, turned, names, 'ears', lines.append)
            if fit and fit['fit']['iou'] < EAR_FIT_IOU:
                # The turned ears are other parts (a human ear where a cat ear was dropped).
                ys, xs = np.nonzero(front.family(names)[..., 3] > 0.5)
                key, by = ear_carrier(fits, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
                if key is not None:
                    lines.append(f'ears        fitted at IoU {fit["fit"]["iou"]:.2f}: they ride the {by}')
                    fit = dict(key, fit=None)
            if fit:
                fits['ears'] = fit
    for side in ('L', 'R'):
        iris, eye = fits.get(f'iris:{side}'), fits.get(f'eye:{side}')
        if not eye:
            continue
        if iris and iris['fit']['iou'] >= IRIS_FIT_IOU and eye['fit']['iou'] >= EYE_SPLIT_IOU:
            continue
        if iris:
            lines.append(f'iris:{side}      IoU {iris["fit"]["iou"]:.2f}, eye {eye["fit"]["iou"]:.2f}: it rides the eye')
        fits[f'iris:{side}'] = dict(eye, rides='eye')
    front_area, turned_area = big_headwear(front), big_headwear(turned)
    if front_area and turned_area and BIG_HEADWEAR_RATIO[0] <= turned_area / front_area <= BIG_HEADWEAR_RATIO[1]:
        fit = fit_family(front, turned, ['headwear'], 'headwear', lines.append)
        if fit and fit['fit']['iou'] >= BIG_HEADWEAR_IOU:
            fits['headwear'] = fit
    return fits, lines


def front_hair_fit(front_path, turned_path):
    """
    How well the front hair is fitted onto one turned decomposition: what the
    whole fit reports as fit['front-hair'][side] (iou, outline, outline95),
    None when either decomposition has no front hair or it cannot be fitted.
    The front hair is fitted from the two decompositions alone, before
    anything else of the fit touches them, so this is that number without the
    rest of the fit: a caller can tell a turn whose fringe was redrawn (the
    outline far further off than its opposite's) while the whole fit runs.
    """
    front = Decomposition(front_path)
    turned = Decomposition(turned_path)
    names = FAMILIES['front-hair']
    if not any(n in front.layers for n in names) or not any(n in turned.layers for n in names):
        return None
    fit = fit_family(front, turned, names, 'front-hair', lambda line: None)
    return fit['fit'] if fit else None


def _refine_direction(front_path, keys, side, front_picture, picture_path, recovered, own=()):
    front = Decomposition(front_path)
    rgb, _ = placed_illustration(front_picture, front.W, front.H)
    extra = [('recovered', 'earwear', np.concatenate([rgb, m[..., None].astype(np.float32)], 2)) for m in recovered]
    picture, _ = placed_illustration(picture_path, front.W, front.H)
    keys = {family: dict(sides) for family, sides in keys.items()}
    lines = []
    change = refine_on_picture(front, keys, side, picture, extra, lines.append, own)
    return {family: sides[side] for family, sides in keys.items() if side in sides}, change, lines


# ---------------------------------------------------------------- checking a decomposition

# A decomposition can take the long hair at the sides of the face into the
# face layer (a pale character whose hair is near her skin): the face then
# runs as wide as the hair below the eyes. A face is about as wide as the eyes
# reach (0.9-1.25 on every character so far, turned or not; the hidden crown
# above the eyes is the face's too and may be wider).
FACE_SPREAD_LIMIT = 1.5
# Or the headwear takes in the outfit and the hair hanging over it: headwear
# below the chin, over the face's area (0.02 at most so far; 1.35 when it did).
HEADWEAR_BELOW_CHIN_LIMIT = 0.5
# Or the ears take in the head: the ears over the face's area (cat ears 0.18;
# 0.94 when they did).
EARS_LIMIT = 0.5
# Or an eye loses its white: its iris there and its white under this share of
# the iris's area. A turned drawing once lost both, and the fit bent those eyes
# out of shape. Each eye lost counts this far past the limit; closed eyes have
# no iris and are not counted.
EYE_WHITE_SHARE = 0.2
EYE_WHITE_LOST = 1.5


def face_spread(dec):
    """The face layer's widest row below the eyes over the eyes' span; None without a face or eyes."""
    face = dec.layers.get('face')
    eyes = np.zeros((dec.H, dec.W), bool)
    for name in dec.order:
        if name.split('-')[0] in ('eyewhite', 'irides', 'eyelash'):
            eyes |= dec.layers[name][..., 3] > 0.5
    if face is None or not eyes.any():
        return None
    face = face[..., 3] > 0.5
    ey, ex = np.nonzero(eyes)
    span = ex.max() - ex.min()
    widths = [np.ptp(xs) for xs in (np.nonzero(row)[0] for row in face[int(ey.mean()):]) if len(xs)]
    if not widths or span < 8:
        return None
    return float(max(widths) / span)


def part_shares(dec):
    """Headwear below the chin and the ears, each over the face's area; None without a face."""
    face = dec.layers.get('face')
    if face is None or not (face[..., 3] > 0.5).any():
        return None
    face = face[..., 3] > 0.5
    chin = np.nonzero(face)[0].max()
    shares = {'headwear': 0.0, 'ears': 0.0}
    for name in dec.order:
        a = dec.layers[name][..., 3] > 0.5
        if name.split('-')[0] == 'headwear':
            shares['headwear'] += a[chin:].sum() / face.sum()
        elif name in FAMILIES['ears']:
            shares['ears'] += a.sum() / face.sum()
    return shares


def eyes_without_white(dec):
    """How many eyes have their iris but next to no white."""
    lost = 0
    for side in ('l', 'r'):
        iris = dec.layers.get(f'irides-{side}')
        if iris is None:
            continue
        iris = (iris[..., 3] > 0.5).sum()
        white = dec.layers.get(f'eyewhite-{side}')
        white = 0 if white is None else (white[..., 3] > 0.5).sum()
        if iris > 0 and white < EYE_WHITE_SHARE * iris:
            lost += 1
    return lost


def check_decomposition(path):
    """
    Whether a decomposition can be keyed from: its faults, and how far past
    its limits it is at worst (badness, over 1 when faulty), for choosing the
    least faulty of several.
    """
    dec = Decomposition(path)
    spread = face_spread(dec)
    shares = part_shares(dec)
    if spread is None or shares is None:
        return dict(ok=False, faults=['no face or eyes'], badness=None, face_spread=None)
    measures = {
        'face takes in the hair': spread / FACE_SPREAD_LIMIT,
        'headwear takes in the outfit': shares['headwear'] / HEADWEAR_BELOW_CHIN_LIMIT,
        'ears take in the head': shares['ears'] / EARS_LIMIT,
        'eyes lose their whites': eyes_without_white(dec) * EYE_WHITE_LOST,
    }
    faults = [fault for fault, over in measures.items() if over > 1]
    return dict(ok=not faults, faults=faults, badness=round(float(max(measures.values())), 3),
                face_spread=round(spread, 3))


# ---------------------------------------------------------------- checking a turned picture

# A generated turn can redraw the character (the bangs restyled, a clip moved,
# the framing changed) where keys of the front drawing cannot follow. How far
# a smooth warp of the front picture explains it says so before anything is
# decomposed: the front picture warped onto it by optical flow smoothed over
# REFERENCE_SMOOTH px, outline distance over the head. A redraw left vs right
# or up vs down is the same work, so a picture REFERENCE_RATIO times as far as
# its opposite, by REFERENCE_MARGIN px at least, is a bad draw worth drawing
# again (measured: the bad one 4.30 vs 2.09; good pairs within 1.6x).
REFERENCE_SMOOTH = 24
REFERENCE_RATIO = 1.6
REFERENCE_MARGIN = 1.0
OPPOSITE = {'plus': 'minus', 'minus': 'plus', 'up': 'down', 'down': 'up'}


def reference_residual(front, front_picture, picture):
    """How far the front picture, smoothly warped, stays from a turned one over the head."""
    head = np.zeros((front.H, front.W), bool)
    for name in front.order:
        family = family_of(name)
        if family and family not in ('neck', 'neckwear', 'topwear'):
            head |= front.layers[name][..., 3] > 0.3
    ys, xs = np.nonzero(head)
    region = np.zeros_like(head)
    region[max(0, ys.min() - 60):ys.max() + 60, max(0, xs.min() - 60):xs.max() + 60] = True
    flow, _ = picture_flow(front_picture, picture)
    flow = cv2.GaussianBlur(flow, (0, 0), REFERENCE_SMOOTH)
    yy, xx = np.mgrid[0:front.H, 0:front.W].astype(np.float32)
    warped = cv2.remap(front_picture, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return edge_distance(warped, picture, region)


def check_turned_pictures(front_path, picture_paths):
    """
    picture_paths: 'front' and the sides -> the drawings. Each side's residual
    and the sides drawn badly enough to draw again: {residual: {side: px}, bad: [side]}.
    """
    front = Decomposition(front_path)
    front_picture = placed_illustration(picture_paths['front'], front.W, front.H)[0]
    residual = {side: round(reference_residual(front, front_picture, placed_illustration(path, front.W, front.H)[0]), 2)
                for side, path in picture_paths.items() if side != 'front'}
    bad = [side for side, r in residual.items() if OPPOSITE[side] in residual
           and r >= REFERENCE_RATIO * residual[OPPOSITE[side]] and r - residual[OPPOSITE[side]] >= REFERENCE_MARGIN]
    return dict(residual=residual, bad=bad)


def host_report():
    """What the machine offers the fit: the host's CPUs, this process's, the container's quota."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    try:
        quota = open('/sys/fs/cgroup/cpu.max').read().strip()
    except OSError:
        quota = None
    # How many threads the libraries under the fit start for themselves: past the quota they only wait on each other.
    try:
        from threadpoolctl import threadpool_info
        blas = [dict(api=pool.get('internal_api'), threads=pool.get('num_threads')) for pool in threadpool_info()]
    except Exception:
        blas = None
    return dict(cpu_count=os.cpu_count(), affinity=affinity, cpu_max=quota, cv_threads=cv2.getNumThreads(), blas=blas)


# ---------------------------------------------------------------- the body lined up

# A turned drawing moves the head on the body the front has. The image model
# can move the whole bust as well (upload-1130's raised head: the outfit and
# the collar ~29 px higher), and keys fitted to it carry that move: the neck
# came off the collar. A turned picture whose outfit, moved onto the front's by
# a scale and a shift, comes BODY_EXPLAINED of the way nearer, from BODY_OFF or
# further off, is put back by that move with its decomposition before
# anything is fitted. A body drawn anew (turned with the head) no move explains:
# it is fitted as drawn. Pictures that hold the body (0.03-0.05 off) are not touched.
BODY_GARMENTS = ('topwear', 'bottomwear', 'legwear', 'footwear')
BODY_OFF = 0.1
BODY_EXPLAINED = 0.5
BODY_SCALE = 0.25
BODY_BLURS = (8, 4, 2)
# The affine is taken over the shift only this near a scale of 1.
BODY_SCALE_REACH = 0.2


def body_region(front):
    """The outfit where nothing else of the front lies over it, short of its edge."""
    garment = np.zeros((front.H, front.W), bool)
    other = np.zeros((front.H, front.W), bool)
    for name in front.order:
        a = front.layers[name][..., 3]
        if name.split('-')[0] in BODY_GARMENTS:
            garment |= a > 0.5
        else:
            other |= a > 0.3
    return cv2.erode((garment & ~other).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def body_move(front_picture, picture, region, rect):
    """
    (s, tx, ty): where the turned picture has each front point of the outfit,
    s * p + t; None unmatched. rect: (x, y, w, h), where the turned picture lies
    on the canvas.
    """
    shrink = lambda img: cv2.resize(img, None, fx=BODY_SCALE, fy=BODY_SCALE, interpolation=cv2.INTER_AREA)
    gray = lambda rgb: shrink(cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)).astype(np.float32) / 255
    f, t = gray(front_picture), gray(picture)
    mask = cv2.resize(region.astype(np.uint8), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
    drawn = np.zeros(region.shape, np.uint8)
    x, y, w, h = rect
    drawn[y:y + h, x:x + w] = 1
    drawn = cv2.resize(drawn, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
    if mask.sum() < 100:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    # Compared where the front has the outfit and the turned picture is drawn.
    ecc = lambda sigma, M, motion: cv2.findTransformECCWithMask(cv2.GaussianBlur(f, (0, 0), sigma), cv2.GaussianBlur(t, (0, 0), sigma),
                                                                mask, drawn, M, motion, criteria, 1)
    # The shift, coarse to fine; then from it the affine, which alone can
    # wander off on flat paint: where it does, the shift is the move.
    M = np.eye(2, 3, dtype=np.float32)
    for sigma in BODY_BLURS:
        try:
            match, M = ecc(sigma, M, cv2.MOTION_TRANSLATION)
        except cv2.error:
            return None
    try:
        better, affine = ecc(BODY_BLURS[-1], M.copy(), cv2.MOTION_AFFINE)
        if better > match and np.abs(affine[:, :2] - np.eye(2)).max() < BODY_SCALE_REACH:
            M = affine
    except cv2.error:
        pass
    # The scale and shift nearest the affine over the outfit.
    ys, xs = np.nonzero(mask)
    M = M.astype(np.float64)
    p = np.stack([xs, ys], 1).astype(np.float64)
    q = np.stack([M[0, 0] * p[:, 0] + M[0, 1] * p[:, 1] + M[0, 2], M[1, 0] * p[:, 0] + M[1, 1] * p[:, 1] + M[1, 2]], 1)
    p, q = p / BODY_SCALE, q / BODY_SCALE
    pc, qc = p.mean(0), q.mean(0)
    scale = ((p - pc) * (q - qc)).sum() / ((p - pc) ** 2).sum()
    tx, ty = qc - scale * pc
    return float(scale), float(tx), float(ty)


def moved_back(img, move, rect):
    """
    An RGBA canvas (0..1) drawn where the front has it: each pixel p of rect,
    where the picture lies, taken from s * p + t, its edge carried on past it;
    none outside it, as the picture has none there.
    """
    s, tx, ty = move
    x, y, w, h = rect
    piece = cv2.warpAffine(premultiplied(img[y:y + h, x:x + w]), np.float32([[s, 0, s * x + tx - x], [0, s, s * y + ty - y]]), (w, h),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    out = np.zeros_like(img)
    out[y:y + h, x:x + w] = np.clip(unpremultiply(piece), 0, 1)
    return out


def lined_up(front_path, turned_paths, pictures, folder, log):
    """turned_paths and pictures, a turn whose whole bust moved put back on the front's body (in folder)."""
    front = Decomposition(front_path)
    region = body_region(front)
    front_picture = placed_illustration(pictures['front'], front.W, front.H)[0]
    turned_paths, pictures = dict(turned_paths), dict(pictures)
    for side in list(turned_paths):
        if side not in pictures:
            continue
        picture = placed_illustration(pictures[side], front.W, front.H)[0]
        sw, sh = Image.open(pictures[side]).size
        rect = placing(sw, sh, front.W, front.H)
        move = body_move(front_picture, picture, region, rect)
        if move is None:
            continue
        s, tx, ty = move
        off = np.abs(picture - front_picture).sum(-1)[region].mean()
        back = moved_back(np.concatenate([picture, np.ones_like(picture[..., :1])], 2), move, rect)
        back = back[..., :3] * back[..., 3:4] + (1 - back[..., 3:4])
        left = np.abs(back - front_picture).sum(-1)[region].mean()
        ys, xs = np.nonzero(region)
        cx, cy = xs.mean(), ys.min()
        note = f'scale {s:.3f}, ({s * cx + tx - cx:+.0f}, {s * cy + ty - cy:+.0f}) px at the collar, outfit {off:.3f} -> {left:.3f} off'
        if off < BODY_OFF or left > BODY_EXPLAINED * off:
            log(f'{side:5s} body as drawn: {note}')
            continue
        log(f'{side:5s} body put back: {note}')
        turned = Decomposition(turned_paths[side])
        for name in turned.order:
            turned.layers[name] = moved_back(turned.layers[name], move, rect)
        turned_paths[side] = os.path.join(folder, f'{side}.psd')
        save_psd(turned, turned_paths[side], flattened=False)
        # The picture in its own pixels, placed as before: the move between the placements.
        x, y, w, h = rect
        place = np.float64([[w / sw, 0, x], [0, h / sh, y], [0, 0, 1]])
        moved = np.linalg.inv(place) @ np.float64([[s, 0, tx], [0, s, ty], [0, 0, 1]]) @ place
        image = np.asarray(Image.open(pictures[side]).convert('RGBA')).astype(np.float32) / 255
        out = cv2.warpAffine(premultiplied(image), moved[:2].astype(np.float32), (sw, sh),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        out = np.clip(unpremultiply(out), 0, 1)
        pictures[side] = os.path.join(folder, f'{side}.png')
        Image.fromarray((out * 255 + 0.5).astype(np.uint8), 'RGBA').save(pictures[side])
    return turned_paths, pictures


def turn_keyforms(front_path, turned_paths, log=print, pictures=None):
    """
    Keys and baked front decomposition. turned_paths: {'plus','minus','up','down'}
    -> PSD; pictures, optional: the same with 'front', the illustrations decomposed.
    """
    with tempfile.TemporaryDirectory() as folder:
        if pictures:
            turned_paths, pictures = lined_up(front_path, turned_paths, pictures, folder, log)
        return _turn_keyforms(front_path, turned_paths, log, pictures)


def _turn_keyforms(front_path, turned_paths, log, pictures):
    front = Decomposition(front_path)
    turned = {side: Decomposition(p) for side, p in turned_paths.items()}
    for side, t in turned.items():
        if (t.W, t.H) != (front.W, front.H):
            raise ValueError(f'{side}: canvas {t.W}x{t.H} is not the front canvas {front.W}x{front.H}')
    started = time.time()
    seconds = {}
    spreads = {side: face_spread(d) for side, d in [('front', front), *turned.items()]}
    log(f'face spread {({side: None if v is None else round(v, 2) for side, v in spreads.items()})}')
    keys = {}
    # The four directions fit apart, one process each where the machine has them.
    workers = max(1, min(len(turned_paths), (os.cpu_count() or 1)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {side: pool.submit(_fit_direction, front_path, path) for side, path in turned_paths.items()}
        for side, job in jobs.items():
            fits, lines = job.result()
            for line in lines:
                log(f'{side:5s} {line}')
            for family, fit in fits.items():
                keys.setdefault(family, {})[side] = fit
    seconds['directions'] = round(time.time() - started)
    drawn = {side: placed_illustration(path, front.W, front.H) for side, path in pictures.items()} if pictures else {}
    for side, t in turned.items():
        hold_face_to_features(front, t, keys, side, log, (drawn['front'][0], drawn[side][0]) if side in drawn else None)
    # Big headwear is a part of its own: where its decomposition failed it, it starts from the head's move.
    if big_headwear(front) and 'face' in keys:
        ys, xs = np.nonzero(front.layers['headwear'][..., 3] > 0.3)
        box = (max(0, xs.min() - HEAD_KEY_PAD), max(0, ys.min() - HEAD_KEY_PAD),
               min(front.W - 1, xs.max() + HEAD_KEY_PAD), min(front.H - 1, ys.max() + HEAD_KEY_PAD))
        layer = front.layers['headwear']
        whole = layer[..., 3] > 0.5
        for side in turned_paths:
            if side in keys.get('headwear', {}) or side not in keys['face']:
                continue
            key = head_key(keys['face'][side], box, front.layers['face'][..., 3])
            chosen, note = key, 'rides the head'
            if pictures and side in pictures:
                # The picture says where it went: the head's move as it is, shifted to the
                # best match near it, or the whole moved rigidly; the nearest drawn wins.
                picture = placed_illustration(pictures[side], front.W, front.H)[0]
                candidates = [(key, 'rides the head')]
                moved = remap(layer, *lattice_maps(key, front.W, front.H))
                mask = moved[..., 3] > 0.5
                if mask.sum() >= MIN_MISSING_AREA:
                    rgb = moved[..., :3] * moved[..., 3:4] + (1 - moved[..., 3:4])
                    ys, xs = np.nonzero(mask)
                    center = ((xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2)
                    found = match_piece(mask, rgb, picture, side, False, center)
                    if found['matched']:
                        dx, dy = found['target'][0] - found['source'][0], found['target'][1] - found['source'][1]
                        back = np.asarray(key['back'], np.float32).reshape(-1, 2) - [dx, dy]
                        x0, y0, x1, y1 = key['box']
                        candidates.append((dict(key, box=[x0 + dx, y0 + dy, x1 + dx, y1 + dy],
                                                back=[float(v) for v in back.reshape(-1)]),
                                           f'rides the head, shifted ({dx:.0f}, {dy:.0f})'))
                rigid = match_piece(whole, placed_illustration(pictures['front'], front.W, front.H)[0], picture, side, False)
                candidates.append((accessory_lattice([rigid]), 'moves whole'))
                errors = [headwear_error(front, keys, side, k, picture, box) for k, _ in candidates]
                best = int(np.argmin(errors))
                chosen = candidates[best][0]
                note = f'{candidates[best][1]} ({" / ".join(f"{e:.2f}" for e in errors)})'
            keys.setdefault('headwear', {})[side] = chosen
            log(f'{side:5s} headwear    {note}: its decomposition does not hold it')
    own = tuple(f for f in ACCESSORIES if len(keys.get(f, {})) == len(turned_paths))
    if own:
        log(f'fitted as parts of their own: {own}')
    # Accessories ride rigidly: every piece of every hair clip and earring,
    # matched on the illustrations when given (they hold what the
    # decompositions re-render or drop).
    recovered = []
    if pictures:
        raise_buried_accessories(front, drawn['front'][0], log)
        restore_ornaments(front, drawn['front'][0], log)
    pieces = [(mask, name.startswith('earwear')) for mask, name in accessory_pieces(front) if name.split('-')[0] not in own]
    clips = []
    if pictures:
        recovered = missing_pieces(front, *drawn['front'])
        for mask in recovered:
            # Whether it is an earring the ear says: it hangs from one or not (accessory_host).
            pieces.append((mask, None))
            ys, xs = np.nonzero(mask)
            log(f'recovered piece at ({xs.mean():.0f}, {ys.mean():.0f}), {mask.sum()} px')
    front_rgb = drawn['front'][0] if drawn else front.composite()
    if pieces:
        pieces, hosts = group_pieces(front, pieces)
        log(f'accessory hosts {hosts}')
        # A clip on the hair (not an earring hanging in front of the back hair: an
        # openwork one shows what is behind it, which a fill would change) has the
        # hair under it filled, once the front hair is cut into locks.
        clips = [(mask, host) for (mask, earring), host in zip(pieces, hosts)
                 if host == 'front-hair' or (host == 'back-hair' and earring is False)]
    if pieces:
        def matched(side):
            """Where each piece went on one turn. Reads only that turn's keys of the pieces' hosts."""
            t = turned[side]
            turned_rgb = drawn[side][0] if side in drawn else t.composite()
            found = []
            for (mask, earring), host in zip(pieces, hosts):
                ys, xs = np.nonzero(mask)
                cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
                if host is None:
                    # Part of the outfit: it does not turn with the head, and holds the lattice still around it.
                    found.append(dict(source=(cx, cy), target=(cx, cy), scale=1.0, squeeze=1.0,
                                      box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), matched=False))
                    continue
                key = keys.get(host, {}).get(side)
                if key is not None:
                    tx, ty = turned_position(key, np.array([cx], np.float32), np.array([cy], np.float32))
                    center = (float(tx[0]), float(ty[0]))
                else:
                    center = (cx, cy)
                found.append(match_piece(mask, front_rgb, turned_rgb, side, host == 'ears', center))
            return found

        for side, found in zip(turned, per_side(matched, turned)):
            lattice = accessory_lattice(found)
            for family in ACCESSORIES:
                if family not in own:
                    keys.setdefault(family, {})[side] = lattice
            log(f'{side:5s} accessories {[(round(f["target"][0]), round(f["target"][1]), round(f["squeeze"], 2), "m" if f["matched"] else "h") for f in found]}')
    place_mouth(front, turned, keys, log)
    seconds['pieces'] = round(time.time() - started, 1)
    # A family is keyed only with both turn keys; nod keys only as a pair.
    complete = {}
    for family, sides in keys.items():
        if 'plus' not in sides or 'minus' not in sides:
            continue
        entry = {s: {k: v for k, v in sides[s].items() if k != 'fit'} for s in ('plus', 'minus')}
        if 'up' in sides and 'down' in sides:
            entry['up'] = {k: v for k, v in sides['up'].items() if k != 'fit'}
            entry['down'] = {k: v for k, v in sides['down'].items() if k != 'fit'}
        complete[family] = entry
    report = {f: {s: v.get('fit') for s, v in sides.items() if 'fit' in v} for f, sides in keys.items()}
    locks = split_front_hair(front, complete, log)
    if locks >= 2:
        with tempfile.TemporaryDirectory() as tmp:
            split_path = os.path.join(tmp, 'split.psd')
            save_psd(front, split_path, flattened=False)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = {side: pool.submit(_fit_locks_direction, split_path, complete, side, path,
                                          pictures.get(side) if pictures else None)
                        for side, path in turned_paths.items()}
                for side, job in jobs.items():
                    moved, lines = job.result()
                    for line in lines:
                        log(line)
                    for family, key in moved.items():
                        complete[family][side] = key
    seconds['locks'] = round(time.time() - started)
    for mask, host in clips:
        fill_under_piece(front, mask, host, log)
    cut_garment_under_face(front, log)
    if drawn:
        uncut = {n: front.layers[n][..., 3].copy() for n in front.order if n.split('-')[0] in HAIR_GARMENTS}
        cut_by_picture(front, drawn['front'][0], log, lift=True)
        hair_through_garment(front, drawn['front'][0], uncut, log)
        raise_hair_over_eyes(front, drawn['front'][0], log)
        # Not the pieces the import recovers on their own.
        keep = np.zeros((front.H, front.W), np.uint8)
        for mask in recovered:
            keep |= mask.astype(np.uint8)
        paint_from_picture(front, drawn['front'][0], log, cv2.dilate(keep, np.ones((9, 9), np.uint8)) > 0)
    turned_pictures = {side: drawn[side][0] for side in turned if side in drawn} if drawn else None
    if turned_pictures:
        # The turned decompositions paint over alike; their pictures say what is on top there.
        cut_turned_by_pictures(turned, turned_pictures, log)
    cut_crown(front, complete, log)
    seconds['cuts'] = round(time.time() - started, 1)
    if not drawn:
        unfold_keys(front, complete, log)
        glue_under_hat(front, complete, log)
        carry_hanging_hair(front, complete, log)
        hat_under_locks(front, log)
        finish_edges(front, log)
    baked = bake(front, turned, complete, log, turned_pictures, comb=not drawn)
    seconds['baked'] = round(time.time() - started)
    # How the time went, to size the work to the machine it runs on.
    result = dict(canvas=[front.W, front.H], keyforms=complete, fit=report, baked=baked, locks=locks,
                  host=dict(host_report(), seconds=seconds))
    if drawn:
        # Drawn together with what they uncover, as the runtime draws them, the
        # keys move to where the pictures have the parts; then what they
        # uncover is taken again for the moved keys.
        with tempfile.TemporaryDirectory() as tmp:
            baked_path = os.path.join(tmp, 'baked.psd')
            save_psd(front, baked_path, flattened=False)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = {side: pool.submit(_refine_direction, baked_path, complete, side, pictures['front'], pictures[side], recovered, own)
                        for side in turned if side in pictures}
                result['picture'] = {}
                for side, job in jobs.items():
                    moved, change, lines = job.result()
                    for line in lines:
                        log(line)
                    for family, key in moved.items():
                        complete[family][side] = key
                    result['picture'][side] = change
        seconds['refined'] = round(time.time() - started, 1)
        unfold_keys(front, complete, log)
        glue_under_hat(front, complete, log)
        carry_hanging_hair(front, complete, log)
        hat_under_locks(front, log)
        finish_edges(front, log)
        result['baked'] = bake(front, turned, complete, log, turned_pictures, comb=True)
        key_multiply(front, turned, complete, drawn['front'][0], turned_pictures, log)
    # An iris riding its eye carries the eye's key as its own.
    for sides in complete.values():
        for lattice in sides.values():
            lattice.pop('rides', None)
    seconds['total'] = round(time.time() - started)
    return front, result


if __name__ == '__main__':
    front_path, right, left, up, down, out_json, out_psd = sys.argv[1:8]
    pictures = dict(zip(('front', 'plus', 'minus', 'up', 'down'), sys.argv[8:13])) if len(sys.argv) >= 13 else None
    front, result = turn_keyforms(front_path, dict(plus=right, minus=left, up=up, down=down), pictures=pictures)
    save_psd(front, out_psd)
    json.dump(result, open(out_json, 'w'))
