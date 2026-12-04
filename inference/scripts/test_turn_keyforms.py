'''
turn_keyforms.restore_ornaments on made-up decompositions: python test_turn_keyforms.py
'''
import os
import os.path as osp
import sys
import tempfile

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import numpy as np
from PIL import Image

import turn_keyforms

W, H = 120, 100
LAVENDER = (0.7, 0.65, 0.8)
PINK = (0.9, 0.4, 0.6)
SKIN = (1.0, 0.85, 0.75)
EYE = (0.5, 0.2, 0.6)
SHIRT = (0.2, 0.3, 0.6)
GOLD = (0.9, 0.7, 0.2)
HAIR = (0.85, 0.8, 0.9)


class Made:
    def __init__(self, layers):
        self.W, self.H = W, H
        self.order = [name for name, _ in layers]
        self.layers = dict(layers)


def layer(boxes):
    out = np.zeros((H, W, 4), np.float32)
    for (x0, y0, x1, y1), rgb in boxes:
        out[y0:y1, x0:x1] = rgb + (1.0,)
    return out


def paint(picture, box, rgb):
    x0, y0, x1, y1 = box
    picture[y0:y1, x0:x1] = rgb


def quiet(_):
    pass


def hat_over_face():
    """
    A hat's brim (pink, x 10..110, y 10..70) with its opening drawn whole and
    flat behind the face (lavender, x 30..90, y 20..70); the decomposition drew
    the face without its eye, which the picture has at x 50..60, y 40..48.
    """
    hat = layer([((10, 10, 110, 70), PINK), ((30, 20, 90, 70), LAVENDER)])
    face = layer([((30, 20, 90, 70), SKIN)])
    picture = np.ones((H, W, 3), np.float32)
    paint(picture, (10, 10, 110, 70), PINK)
    paint(picture, (30, 20, 90, 70), SKIN)
    paint(picture, (50, 40, 60, 48), EYE)
    return Made([('headwear', hat), ('face', face)]), picture


def test_an_eye_the_face_was_drawn_without_is_not_taken_into_the_hat():
    front, picture = hat_over_face()
    turn_keyforms.restore_ornaments(front, picture, quiet)
    hat = front.layers['headwear']
    assert hat[44, 55, 3] == 0, 'the eye is not the hat\'s'
    assert hat[30, 40, 3] == 0, 'the opening hidden under the face goes'
    assert hat[15, 20, 3] == 1 and np.allclose(hat[15, 20, :3], PINK), 'the brim stays'


def test_the_brim_between_the_locks_is_the_hats():
    front, picture = hat_over_face()
    # Locks over the brim's edge with a gap between them that the picture fills with brim.
    hair = layer([((20, 30, 25, 70), HAIR), ((29, 30, 35, 70), HAIR)])
    front.layers['front hair'] = hair
    front.order.append('front hair')
    paint(picture, (20, 30, 25, 70), HAIR)
    paint(picture, (29, 30, 35, 70), HAIR)
    turn_keyforms.restore_ornaments(front, picture, quiet)
    hat = front.layers['headwear']
    assert hat[50, 27, 3] == 1 and np.allclose(hat[50, 27, :3], PINK), 'the brim seen between the locks'
    assert hat[44, 55, 3] == 0


def test_a_necklace_put_under_the_shirt_is_still_as_the_picture_has_it():
    # The decomposition put the necklace under the shirt; the picture has it on top.
    necklace = layer([((40, 50, 80, 56), GOLD)])
    shirt = layer([((20, 40, 100, 100), SHIRT)])
    picture = np.ones((H, W, 3), np.float32)
    paint(picture, (20, 40, 100, 100), SHIRT)
    paint(picture, (40, 50, 80, 56), GOLD)
    front = Made([('neckwear', necklace), ('topwear', shirt)])
    turn_keyforms.restore_ornaments(front, picture, quiet)
    neckwear = front.layers['neckwear']
    assert neckwear[53, 60, 3] == 1 and np.allclose(neckwear[53, 60, :3], GOLD)


# A face (x 60..240, y 40..260) on a larger canvas, its features where they are at rest.
FW, FH = 300, 300
FEATURES = {
    'eyewhite-r': (100, 120, 130, 130),
    'eyewhite-l': (170, 120, 200, 130),
    'nose': (145, 160, 155, 170),
    'mouth': (135, 200, 165, 206),
}


def face_with_features(dx=0, dy=0):
    out = Made([])
    out.W, out.H = FW, FH

    def put(name, box, rgb):
        x0, y0, x1, y1 = box
        canvas = np.zeros((FH, FW, 4), np.float32)
        canvas[y0:y1, x0:x1] = rgb + (1.0,)
        out.order.append(name)
        out.layers[name] = canvas

    put('face', (60, 40, 240, 260), SKIN)
    for name, (x0, y0, x1, y1) in FEATURES.items():
        put(name, (x0 + dx, y0 + dy, x1 + dx, y1 + dy), EYE)
    return out


def shifted(dx, dy, box=(40, 20, 260, 280), grid=13):
    """A lattice moving all it covers by (dx, dy)."""
    return dict(box=[float(v) for v in box], grid=grid, back=[float(v) for _ in range(grid * grid) for v in (-dx, -dy)])


def face_keys(side, dx, dy):
    # The eyes keyed where the turned drawing has them; the face, fitted on its outline alone, not moved.
    return {'face': {side: shifted(0, 0)}, 'eye:L': {side: shifted(dx, dy)}, 'eye:R': {side: shifted(dx, dy)}}


def face_picture(chin):
    """Skin over white with the jaw's line at row `chin`."""
    picture = np.ones((FH, FW, 3), np.float32)
    paint(picture, (60, 40, 240, chin), SKIN)
    paint(picture, (60, chin, 240, chin + 3), EYE)
    return picture


def test_a_raised_face_carries_its_features_and_chin_up():
    front, turned = face_with_features(), face_with_features(dy=-30)
    keys = face_keys('up', 0, -30)
    turn_keyforms.hold_face_to_features(front, turned, keys, 'up', quiet, (face_picture(260), face_picture(230)))
    key = keys['face']['up']
    mx, my = turn_keyforms.turned_position(key, np.float32([150]), np.float32([203]))
    assert abs(mx[0] - 150) < 3 and abs(my[0] - 173) < 6, (mx, my)
    drawn = turn_keyforms.remap(front.layers['face'], *turn_keyforms.lattice_maps(key, FW, FH))[..., 3]
    bottom = np.nonzero(drawn[:, 150] > 0.5)[0].max()
    assert bottom < 245, f'the chin goes up with the mouth: {bottom}'
    top = np.nonzero(drawn[:, 150] > 0.5)[0].min()
    assert abs(top - 40) <= 2, f'the crown holds: {top}'


def test_a_raised_face_whose_chin_stays_keeps_its_jaw():
    # The picture has the jaw where it was: rising with the mouth, it would bare what is behind it.
    front, turned = face_with_features(), face_with_features(dy=-30)
    keys = face_keys('up', 0, -30)
    turn_keyforms.hold_face_to_features(front, turned, keys, 'up', quiet, (face_picture(260), face_picture(260)))
    key = keys['face']['up']
    _, my = turn_keyforms.turned_position(key, np.float32([150]), np.float32([203]))
    assert my[0] < 190, my
    drawn = turn_keyforms.remap(front.layers['face'], *turn_keyforms.lattice_maps(key, FW, FH))[..., 3]
    assert np.nonzero(drawn[:, 150] > 0.5)[0].max() >= 257


def pointed(face, picture, chin, side):
    """The face (and the picture's jaw line) cut to a chin at row `chin`, rising by `side` toward x 60 and 240."""
    for x in range(60, 240):
        y = int(round(chin - side * abs(x - 150) / 90))
        if face is not None:
            face[y:, x] = 0
        picture[y:, x] = 1.0
        picture[y:y + 3, x] = EYE


def test_a_raised_face_takes_the_jaws_line_from_the_picture():
    # A pointed chin seen from below: the jaw's line flattens, the sides rising less than the chin.
    front, turned = face_with_features(), face_with_features(dy=-30)
    seen, there = face_picture(260), face_picture(260)
    pointed(front.layers['face'], seen, 260, 30)
    pointed(None, there, 230, 0)
    keys = face_keys('up', 0, -30)
    turn_keyforms.hold_face_to_features(front, turned, keys, 'up', quiet, (seen, there))
    drawn = turn_keyforms.remap(front.layers['face'], *turn_keyforms.lattice_maps(keys['face']['up'], FW, FH))[..., 3] > 0.5
    for x in (115, 150, 185):
        bottom = np.nonzero(drawn[:, x])[0].max()
        assert abs(bottom - 230) <= 6, f'the jaw at x {x} is where the picture has it: {bottom}'


def test_a_raised_face_takes_the_jaws_line_where_its_chin_shows_none():
    # The turned picture's line is lit away under the mouth: no chin there, the rest of the line still says where the jaw is.
    front, turned = face_with_features(), face_with_features(dy=-30)
    seen, there = face_picture(260), face_picture(260)
    pointed(front.layers['face'], seen, 260, 30)
    pointed(None, there, 230, 0)
    there[230:233, 138:163] = 1.0
    keys = face_keys('up', 0, -30)
    turn_keyforms.hold_face_to_features(front, turned, keys, 'up', quiet, (seen, there))
    drawn = turn_keyforms.remap(front.layers['face'], *turn_keyforms.lattice_maps(keys['face']['up'], FW, FH))[..., 3] > 0.5
    for x in (100, 115, 185, 200):
        bottom = np.nonzero(drawn[:, x])[0].max()
        assert abs(bottom - 230) <= 6, f'the jaw at x {x} is where the picture has it: {bottom}'


def test_a_turned_face_is_left_as_fitted():
    # A turn's silhouette is the decomposition's; the face key stays as fitted.
    front, turned = face_with_features(), face_with_features(dx=20)
    keys = face_keys('plus', 20, 0)
    fitted = list(keys['face']['plus']['back'])
    assert turn_keyforms.hold_face_to_features(front, turned, keys, 'plus', quiet) is None
    assert keys['face']['plus']['back'] == fitted


def test_a_clip_lifted_over_the_hairs_edge_is_not_filled_black_under():
    # A clip hanging past the lock's edge (gold, x 50..75) the decomposition put under
    # the lock (lavender, x 20..60): lifted over it, the lock is filled from itself, not
    # from the transparent black past its edge.
    clip = layer([((50, 40, 75, 60), GOLD)])
    hair = layer([((20, 10, 60, 90), HAIR)])
    front = Made([('headwear', clip), ('front hair-1', hair)])
    cut = np.zeros((H, W), bool)
    cut[40:60, 50:60] = True
    _, below, _ = turn_keyforms.composite_of(front, ['headwear'])
    turn_keyforms.lift_ornaments(front, 'front hair-1', cut, below, quiet)
    assert front.order == ['front hair-1', 'headwear'], front.order
    lock = front.layers['front hair-1']
    drawn = lock[..., 3] > 0.5
    darkest = lock[..., :3][drawn].sum(-1).min()
    assert darkest > 0.9 * sum(HAIR), f'the lock under the clip is darkened: {darkest:.2f}'


def flat_key(dx, dy, g=17):
    return {'box': [0, 0, W - 1, H - 1], 'grid': g, 'back': [float(v) for _ in range(g * g) for v in (-dx, -dy)]}


def tails_beside_face(ties=2):
    """
    A face (x 40..80, y 10..60) with rear hair over the crown and its sides, and a tail hanging
    beside it each side (x 10..35 and 85..110, y 30..95), a ribbon (y 30..40) tied at each top.
    """
    face = layer([((40, 10, 80, 60), SKIN)])
    hair = layer([((10, 5, 110, 40), HAIR), ((10, 30, 35, 95), HAIR), ((85, 30, 110, 95), HAIR)])
    made = [('back hair', hair), ('face', face)]
    ribbons = [((12, 30, 33, 40), GOLD), ((87, 30, 108, 40), GOLD)][:ties]
    if ribbons:
        made.append(('headwear', layer(ribbons)))
    front = Made(made)
    keys = {'face': {s: flat_key(20 if s == 'plus' else -20, 0) for s in ('plus', 'minus')},
            'back-hair': {s: flat_key(0, 0) for s in ('plus', 'minus')},
            'headwear': {s: flat_key(0, 0) for s in ('plus', 'minus')}}
    return front, keys


def test_a_twin_tail_tied_beside_the_face_goes_along_with_the_head():
    front, keys = tails_beside_face()
    turn_keyforms.carry_hanging_hair(front, keys, quiet)
    for side, way in (('plus', 1), ('minus', -1)):
        key = keys['back-hair'][side]
        tx, _ = turn_keyforms.turned_position(key, np.array([22.0, 60.0]), np.array([80.0, 8.0]))
        assert abs(tx[0] - 22 - way * 20 * turn_keyforms.HANGING_CARRY) < 2, f'the tail goes with the head: {tx[0] - 22:.1f}'
        assert abs(tx[1] - 60) < 1, f'the crown stays as fitted: {tx[1] - 60:.1f}'
        rx, _ = turn_keyforms.turned_position(keys['headwear'][side], np.array([22.0]), np.array([34.0]))
        assert abs(rx[0] - 22 - way * 20 * turn_keyforms.HANGING_CARRY) < 3, f'the ribbon goes with its tail: {rx[0] - 22:.1f}'


def test_hair_tied_on_one_side_or_none_stays_as_fitted():
    # One tie alone (a side braid, a bun over long hair) would take that side's hair along and not the other's.
    for ties in (0, 1):
        front, keys = tails_beside_face(ties)
        before = [list(keys['back-hair'][s]['back']) for s in ('plus', 'minus')]
        turn_keyforms.carry_hanging_hair(front, keys, quiet)
        assert [keys['back-hair'][s]['back'] for s in ('plus', 'minus')] == before, ties


BUST = 400
# The outfit runs on past the picture, as a bust's does.
OUTFIT = [((60, 260, 340, 440), (0.85, 0.85, 0.9)), ((150, 260, 250, 330), (0.15, 0.12, 0.12)),
          ((90, 300, 120, 440), (0.6, 0.3, 0.3)), ((280, 300, 310, 440), (0.6, 0.3, 0.3)),
          ((150, 345, 250, 352), (0.9, 0.5, 0.2)), ((60, 370, 340, 376), (0.5, 0.5, 0.55))]
FACE = (140, 100, 260, 230)


def bust(folder, name, moved=(0, 0), raised=0, height=BUST, outfit=OUTFIT):
    """
    A made-up bust (outfit from y 260, face above it) drawn moved by `moved`
    with the face raised `raised` px more on it, on a picture `height` px high
    (centred on the BUST canvas, as See-through places it): its decomposition
    and picture, saved.
    """
    dx, dy = moved
    top = (BUST - height) // 2
    picture = np.ones((height, BUST, 3), np.float32)
    layers = {'topwear': np.zeros((BUST, BUST, 4), np.float32), 'face': np.zeros((BUST, BUST, 4), np.float32)}

    def draw(name, box, rgb):
        x0, y0, x1, y1 = box
        x0, x1 = max(0, x0 + dx), min(BUST, x1 + dx)
        y0, y1 = max(top, y0 + dy), min(top + height, y1 + dy)
        layers[name][y0:y1, x0:x1] = rgb + (1.0,)
        picture[y0 - top:y1 - top, x0:x1] = rgb
    for box, rgb in outfit:
        draw('topwear', box, rgb)
    x0, y0, x1, y1 = FACE
    draw('face', (x0, y0 - raised, x1, y1 - raised), SKIN)
    made = Made(list(layers.items()))
    made.W = made.H = BUST
    psd, png = osp.join(folder, f'{name}.psd'), osp.join(folder, f'{name}.png')
    turn_keyforms.save_psd(made, psd, flattened=False)
    Image.fromarray((picture * 255 + 0.5).astype(np.uint8)).save(png)
    return psd, png


def line_up(folder, front, up):
    """turn_keyforms.lined_up on the front and one raised turn, into a folder of its own."""
    lined = osp.join(folder, 'lined')
    os.mkdir(lined)
    return turn_keyforms.lined_up(front[0], {'up': up[0]}, {'front': front[1], 'up': up[1]}, lined, quiet)


def test_a_turn_that_moved_the_whole_bust_is_put_back_on_the_body():
    with tempfile.TemporaryDirectory() as folder:
        up = bust(folder, 'up', moved=(4, -20), raised=15)
        paths, pictures = line_up(folder, bust(folder, 'front'), up)
        assert (paths['up'], pictures['up']) != up
        turned = turn_keyforms.Decomposition(paths['up'])
        ys, xs = np.nonzero(turned.layers['face'][..., 3] > 0.5)
        # The face keeps its own move on the body; the body's is taken off.
        assert abs(ys.min() - (FACE[1] - 15)) <= 2 and abs(xs.min() - FACE[0]) <= 2, (xs.min(), ys.min())
        ys, _ = np.nonzero(turned.layers['topwear'][..., 3] > 0.5)
        assert abs(ys.min() - 260) <= 2, ys.min()
        picture = turn_keyforms.placed_illustration(pictures['up'], BUST, BUST)[0]
        assert np.abs(picture[245:257, 200] - 1).max() < 0.1 and picture[264:270, 200].max() < 0.3


def test_a_picture_narrower_than_the_canvas_is_put_back_where_it_lies():
    # A picture placed with margins over and under it: the turn and its
    # picture are put back alike, and neither runs on into the margin.
    with tempfile.TemporaryDirectory() as folder:
        up = bust(folder, 'up', moved=(4, -20), raised=15, height=300)
        paths, pictures = line_up(folder, bust(folder, 'front', height=300), up)
        turned = turn_keyforms.Decomposition(paths['up'])
        ys, _ = np.nonzero(turned.layers['topwear'][..., 3] > 0.5)
        assert abs(ys.min() - 260) <= 2 and ys.max() == 349, (ys.min(), ys.max())
        picture, art = turn_keyforms.placed_illustration(pictures['up'], BUST, BUST)
        assert not art[350:].any() and picture[300, 200].max() < 0.95
        drawn = turned.composite()
        assert np.abs(drawn[60:340] - picture[60:340]).sum(-1).mean() < 0.05


def test_a_turn_that_kept_the_body_is_fitted_as_drawn():
    with tempfile.TemporaryDirectory() as folder:
        up = bust(folder, 'up', raised=15)
        assert line_up(folder, bust(folder, 'front'), up) == ({'up': up[0]}, {'front': osp.join(folder, 'front.png'), 'up': up[1]})


def test_a_body_drawn_anew_is_fitted_as_drawn():
    # Recut (a wider neckline, the straps and stripes elsewhere), the outfit is
    # far off and no move brings it near: it is not taken for a moved one.
    anew = [OUTFIT[0], ((115, 255, 285, 350), OUTFIT[1][1]), ((60, 300, 85, 440), OUTFIT[2][1]),
            ((315, 300, 340, 440), OUTFIT[3][1]), ((110, 385, 290, 392), OUTFIT[4][1]), ((60, 320, 340, 326), OUTFIT[5][1])]
    said = []
    with tempfile.TemporaryDirectory() as folder:
        up = bust(folder, 'up', moved=(4, -20), outfit=anew)
        lined = osp.join(folder, 'lined')
        os.mkdir(lined)
        front = bust(folder, 'front')
        paths, pictures = turn_keyforms.lined_up(front[0], {'up': up[0]}, {'front': front[1], 'up': up[1]}, lined, said.append)
        assert (paths['up'], pictures['up']) == up
        assert said and said[0].startswith('up    body as drawn'), said

def turned_hat(x, y):
    """How a hat's turn moved it: 6 px right and 3 up, sheared a little."""
    return np.stack([-6.0 + 0.05 * y, 3.0 - 0.03 * x], -1).astype(np.float32)


def brim_measured_at_one_edge(whole, width=20, shear=False, noise=0.0):
    # A hat's lattice measured only along its left edge (where its brim
    # shows past the hair).
    key = dict(box=[0.0, 0.0, 100.0, 100.0], grid=9, back=[0.0] * (9 * 9 * 2))
    py, px = np.mgrid[0:100:2, 0:width:2].astype(np.float32)
    px, py = px.ravel(), py.ravel()
    target = turned_hat(px, py) if shear else np.tile(np.float32([[-6.0, 3.0]]), (len(px), 1))
    target = target + np.random.default_rng(1).uniform(-noise, noise, target.shape).astype(np.float32)
    fitted = turn_keyforms.refit_lattice(key, px, py, target, whole=whole)
    return np.asarray(fitted['back'], np.float32).reshape(9, 9, 2)


def test_a_hat_measured_at_one_edge_moves_whole():
    back = brim_measured_at_one_edge(whole=True)
    assert np.abs(back[..., 0] + 6).max() < 0.05 and np.abs(back[..., 1] - 3).max() < 0.05


def test_a_hat_measured_over_a_side_turns_whole():
    gy, gx = np.mgrid[0:9, 0:9] * 12.5
    back = brim_measured_at_one_edge(whole=True, width=60, shear=True)
    assert np.abs(back - turned_hat(gx, gy)).max() < 0.05


def test_a_hat_measured_along_a_strip_only_moves():
    # Two columns of points say nothing of how the hat turns across them:
    # with a pixel of noise an affine through them flings its far side away.
    back = brim_measured_at_one_edge(whole=True, width=4, shear=True, noise=1.0)
    assert np.abs(back[..., 0] + 6 - 2.5).max() < 3.5 and np.abs(back[..., 1] - 3).max() < 3.5


def test_a_hat_measured_over_flow_that_wanders_stays_one_piece():
    # Flow over a plain white hat wanders by pixels from point to point; the
    # hat takes the one affine change it makes, not a crumpled lattice.
    back = brim_measured_at_one_edge(whole=True, width=100, shear=True, noise=3.0)
    gy, gx = np.mgrid[0:9, 0:9] * 12.5
    assert np.abs(np.diff(back, 2, axis=0)).max() < 1e-3 and np.abs(np.diff(back, 2, axis=1)).max() < 1e-3
    assert np.abs(back - turned_hat(gx, gy)).max() < 0.5


def test_a_part_measured_at_one_edge_stays_behind_where_it_was_not():
    back = brim_measured_at_one_edge(whole=False)
    assert np.abs(back[:, 0, 0] + 6).max() < 0.1
    assert np.abs(back[:, -1, 0] + 6).min() > 1

def test_side_threads_all_turns_unless_capped():
    assert turn_keyforms.side_threads(4, '') == 4
    assert turn_keyforms.side_threads(4, '2') == 2
    assert turn_keyforms.side_threads(4, '9') == 4
    for nonsense in ('0', '-1', 'two', '1.5'):
        assert turn_keyforms.side_threads(4, nonsense) == 4
    assert turn_keyforms.side_threads(0, '') == 1


def test_an_ignored_side_threads_setting_is_said_once():
    said = []
    turn_keyforms._IGNORED_SIDE_THREADS.discard('two')
    assert turn_keyforms.side_threads(4, 'two', said.append) == 4
    assert turn_keyforms.side_threads(4, 'two', said.append) == 4
    assert len(said) == 1 and "KEYFORMS_SIDE_THREADS='two'" in said[0], said
    for fine in ('', '2', '9'):
        turn_keyforms.side_threads(4, fine, said.append)
    assert len(said) == 1, said


def test_per_side_answers_in_order_however_many_at_once():
    import threading
    import time
    sides = ['plus', 'minus', 'up', 'down']
    for cap in ('', '1', '2'):
        os.environ['KEYFORMS_SIDE_THREADS'] = cap
        running, most = [0], [0]
        lock = threading.Lock()

        def work(side):
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            return side.upper()

        try:
            assert turn_keyforms.per_side(work, sides) == [s.upper() for s in sides]
        finally:
            del os.environ['KEYFORMS_SIDE_THREADS']
        assert most[0] <= (int(cap) if cap else 4)


def test_a_failing_turn_keeps_every_turns_log():
    pictures = {'plus': 1, 'minus': 2, 'up': 3, 'down': 4}
    real = turn_keyforms.cut_by_picture

    def cut(dec, picture, log):
        log(f'start {picture}')
        if picture == 2:
            raise RuntimeError('minus broke')
        log(f'done {picture}')

    turn_keyforms.cut_by_picture = cut
    lines = []
    try:
        turn_keyforms.cut_turned_by_pictures(dict.fromkeys(pictures), pictures, lines.append)
        raise AssertionError('the failure was swallowed')
    except RuntimeError as error:
        assert str(error) == 'minus broke'
    finally:
        turn_keyforms.cut_by_picture = real
    assert lines == ['plus  start 1', 'plus  done 1', 'minus start 2',
                     "minus cut by the picture failed: RuntimeError('minus broke')",
                     'up    start 3', 'up    done 3', 'down  start 4', 'down  done 4'], lines


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'ok {name}')
