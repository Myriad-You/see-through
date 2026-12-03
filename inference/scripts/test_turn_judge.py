'''
turn_judge's eyes on made-up decompositions: python test_turn_judge.py
'''
import os.path as osp
import sys
import tempfile

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import numpy as np

import turn_judge
import turn_keyforms

W = H = 200
SKIN = (1.0, 0.85, 0.75)
WHITE = (1.0, 1.0, 1.0)
IRIS = (0.5, 0.2, 0.6)
LASH = (0.1, 0.1, 0.1)
HAIR = (0.85, 0.8, 0.9)
# A 100x100 face (10000 px) with two eyes 20 px wide.
FACE = (50, 50, 150, 150)
EYES = ((65, 85), (115, 135))


class Made:
    def __init__(self, layers):
        self.W, self.H = W, H
        self.order = [name for name, _ in layers]
        self.layers = dict(layers)


def box(x0, y0, x1, y1, rgb):
    out = np.zeros((H, W, 4), np.float32)
    out[y0:y1, x0:x1] = rgb + (1.0,)
    return out


def head(folder, name, white=12, iris=8, lashes=True):
    """
    A decomposition of a head whose eyes show `white` px of eye white over
    `iris` px of iris in height (0: none); its Layers, after a round trip
    through a PSD as See-through writes them.
    """
    layers = [('front hair', box(50, 40, 150, 60, HAIR)), ('face', box(*FACE, SKIN))]
    for side, (x0, x1) in zip('lr', EYES):
        if lashes:
            layers.append((f'eyelash-{side}', box(x0, 88, x1, 90, LASH)))
        if white:
            layers.append((f'eyewhite-{side}', box(x0, 90, x1, 90 + white, WHITE)))
        if iris:
            layers.append((f'irides-{side}', box(x0 + 5, 90, x1 - 5, 90 + iris, IRIS)))
    path = osp.join(folder, f'{name}.psd')
    turn_keyforms.save_psd(Made(layers), path, flattened=False)
    return turn_judge.Layers(path)


def judged(front, turned):
    with tempfile.TemporaryDirectory() as folder:
        return turn_judge.judge_side('plus', head(folder, 'front', **front), head(folder, 'turned', **turned))


def test_eyes_as_open_as_the_fronts_pass():
    out = judged({}, dict(white=9, iris=6))
    assert abs(out['eyes'] - 0.75) < 1e-6
    assert out['faults'] == [] and out['badness'] == 0


def test_eyes_closed_on_a_turn_are_a_fault():
    out = judged({}, dict(white=0, iris=0))
    assert out['eyes'] == 0 and out['faults'] == ['eyes']
    assert out['badness'] == 1.0


def test_eyes_narrowed_well_past_a_turns_are_a_fault_by_how_far():
    out = judged({}, dict(white=3, iris=2))
    assert out['faults'] == ['eyes']
    assert abs(out['badness'] - round((turn_judge.EYES_MIN - out['eyes']) / turn_judge.EYES_MIN, 4)) < 1e-4


def test_an_eye_white_the_decomposition_dropped_is_not_a_closed_eye():
    # Open eyes whose whites went missing still show their irises.
    out = judged({}, dict(white=0, iris=8))
    assert out['eyes'] == 1.0 and out['faults'] == []


def test_eyes_drawn_closed_on_the_front_stay_closed():
    out = judged(dict(white=0, iris=0), dict(white=0, iris=0))
    assert out['eyes'] is None and out['faults'] == []
    out = judged(dict(white=0, iris=0), {})
    assert out['eyes'] > 1 and out['faults'] == ['eyes'] and out['badness'] == 1.0


def test_no_face_no_eyes_measure():
    with tempfile.TemporaryDirectory() as folder:
        front = head(folder, 'front')
        turned = head(folder, 'turned', white=0, iris=0)
        turned.masks.pop('face')
        out = turn_judge.judge_side('plus', front, turned)
    assert out['eyes'] is None and out['faults'] == []


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'ok {name}')
