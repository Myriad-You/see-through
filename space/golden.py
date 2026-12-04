"""
Golden runs of the Space's CPU endpoints: a refactor that should not change
what they answer is checked byte for byte against the commit before it.

  golden.py layout <checkout> <dest>          the Space's layout of a checkout (by its sync.sh)
  golden.py run <layout> <data dir> <out dir> [case or endpoint ...]
  golden.py compare <out dir> <out dir>       SAME / DIFF per case

The endpoints are called as the Space calls them: app.py imported from the
layout with the GPU side stubbed out (no torch, no weights), each case in a
process of its own. <data dir> holds what a character's fit was given:
decomposition-0..4.psd (front, then turned toward image right, left, raised,
lowered), master.png and turned-0..3.png (the same order), and for a figure
figure.psd, figure.png, keyforms.json, baked.psd; for a body turn
decomposition-0.psd and body-v2-{right,left}.{psd,png} (weight-v1-* too).
The cases are those its files allow. Such data is a user's: keep it and the
outputs out of the repository.

Each case writes its outputs under <out dir>/<case>/ and one line to
<out dir>/manifest.jsonl: sha256 of every output, wall seconds, peak RSS of
the whole process tree (the fits fork process pools). keyforms.json's
"host" (the machine's CPUs and the fit's seconds) is kept apart in
host.json and left out of the comparison. Needs psutil besides the Space's
requirements.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import types
from unittest import mock

SIDES = ('plus', 'minus', 'up', 'down')


def load_app(repo):
    # repo: the Space's layout of a checkout (mklayout.sh), as the Space and the rig service's worker run it.
    sys.path[:0] = [repo, os.path.join(repo, 'common')]
    spaces = types.ModuleType('spaces')

    def GPU(fn=None, **_):
        return fn if callable(fn) else (lambda f: f)

    spaces.GPU = GPU
    sys.modules['spaces'] = spaces
    for name in ('torch', 'modules', 'modules.layerdiffuse', 'modules.layerdiffuse.diffusers_kdiffusion_sdxl',
                 'modules.layerdiffuse.layerdiff3d', 'modules.layerdiffuse.vae', 'modules.marigold',
                 'utils.inference_utils', 'utils.torch_utils'):
        sys.modules.setdefault(name, mock.MagicMock(name=name))
    sys.modules.setdefault('transformers', mock.MagicMock(name='transformers'))
    for name in ('torch', 'transformers'):
        sys.modules[name].__version__ = 'stub'
    sys.modules['torch'].cuda.is_available.return_value = False
    import app
    return app


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def keep(value, folder, name):
    """An endpoint's output kept under folder: files copied, the rest as JSON."""
    if isinstance(value, str) and os.path.isfile(value):
        dst = os.path.join(folder, name + os.path.splitext(value)[1])
        shutil.copyfile(value, dst)
        if dst.endswith('.json'):
            # The host's report (CPU counts, seconds) is the machine's, not the fit's.
            with open(dst) as f:
                data = json.load(f)
            if isinstance(data, dict) and 'host' in data:
                with open(os.path.join(folder, 'host.json'), 'w') as f:
                    json.dump(data['host'], f)
                data['host'] = 'stripped'
                with open(dst, 'w') as f:
                    json.dump(data, f, sort_keys=True)
        return dst
    dst = os.path.join(folder, name + '.json')
    with open(dst, 'w') as f:
        json.dump(value, f, sort_keys=True)
    return dst


def cases(data):
    d = lambda n: os.path.join(data, n)
    out = {}
    if os.path.exists(d('decomposition-0.psd')):
        for i in range(5):
            if os.path.exists(d(f'decomposition-{i}.psd')):
                out[f'check-{i}'] = ('check', [d(f'decomposition-{i}.psd')])
    turned = all(os.path.exists(d(f'decomposition-{i}.psd')) for i in range(5))
    pictures = os.path.exists(d('master.png')) and all(os.path.exists(d(f'turned-{i}.png')) for i in range(4))
    if turned and pictures:
        out['check_turns'] = ('check_turns', [d('decomposition-0.psd'), d('master.png')] + [d(f'turned-{i}.png') for i in range(4)])
        for i, side in enumerate(SIDES):
            out[f'judge-{side}'] = ('judge_turn', [d('decomposition-0.psd'), d(f'decomposition-{i + 1}.psd'), d('master.png'), d(f'turned-{i}.png'), side])
    if turned:
        for i, side in enumerate(SIDES):
            out[f'hair_fit-{side}'] = ('hair_fit', [d('decomposition-0.psd'), d(f'decomposition-{i + 1}.psd')])
        psds = [d(f'decomposition-{i}.psd') for i in range(5)]
        out['keyforms-nopic'] = ('keyforms', psds)
        if pictures:
            out['keyforms'] = ('keyforms', psds + [d('master.png')] + [d(f'turned-{i}.png') for i in range(4)])
    if os.path.exists(d('figure.psd')) and os.path.exists(d('figure.png')):
        out['figure_head'] = ('figure_head', [d('figure.psd'), d('figure.png')])
        out['figure_plan'] = ('figure_plan', [d('figure.psd'), d('figure.png')])
        if os.path.exists(d('keyforms.json')):
            out['figure_keys'] = ('figure_keys', None)
            out['figure_hair'] = ('figure_hair', None)
    body = [d(f'body-v2-{s}.{e}') for s in ('right', 'left') for e in ('psd', 'png')]
    if os.path.exists(d('decomposition-0.psd')) and all(os.path.exists(p) for p in body):
        out['body_keys'] = ('body_keys', None)
        if all(os.path.exists(d(f'weight-v1-{s}.{e}')) for s in ('right', 'left') for e in ('psd', 'png')):
            out['body_keys-weight'] = ('body_keys', 'weight')
    return out


def run_case(repo, data, out, case):
    """In this process: one case, its outputs kept and listed."""
    app = load_app(repo)
    table = cases(data)
    endpoint, args = table[case]
    folder = os.path.join(out, case)
    os.makedirs(folder, exist_ok=True)
    d = lambda n: os.path.join(data, n)
    if endpoint == 'figure_keys' or endpoint == 'figure_hair':
        head = json.load(open(os.path.join(out, 'figure_head', 'out0.json')))
        box = ','.join(str(int(v)) for v in head['box'])
        keys = os.path.join(out, 'figure_keys', 'out0.json')
        args = ([d('figure.png'), d('figure.psd'), d('keyforms.json'), box] if endpoint == 'figure_keys'
                else [d('figure.psd'), d('baked.psd'), keys])
    if endpoint == 'body_keys':
        from PIL import Image
        from psd_tools import PSDImage
        width, height = PSDImage.open(d('decomposition-0.psd')).size
        blank = os.path.join(folder, 'image-size.png')
        Image.new('RGB', (width, height), 'white').save(blank)
        v = 'v2' if args is None else 'v1'
        kind = 'body' if args is None else 'weight'
        args = [d('decomposition-0.psd'), d(f'{kind}-{v}-right.psd'), d(f'{kind}-{v}-left.psd'),
                d(f'{kind}-{v}-right.png'), d(f'{kind}-{v}-left.png'), blank, 'turn' if kind == 'body' else 'weight']
    value = getattr(app, endpoint)(*args)
    values = value if isinstance(value, tuple) else (value,)
    return {f'out{i}': sha(keep(v, folder, f'out{i}')) if v is not None else None for i, v in enumerate(values)}


def tree_rss(proc):
    import psutil
    total = 0
    try:
        for p in [proc] + proc.children(recursive=True):
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


def layout(checkout, dest):
    """The Space's layout of a checkout, as space/sync.sh (and the rig service's worker build) lays it out."""
    checkout = os.path.abspath(checkout)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    subprocess.run(['git', 'init', '-q', dest], check=True)
    subprocess.run([os.path.join(checkout, 'space', 'sync.sh'), dest], check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(os.path.join(dest, '.git'))


def compare(a, b):
    """Every case both runs have, SAME or DIFF; True when all are the same."""
    def load(folder):
        out = {}
        with open(os.path.join(folder, 'manifest.jsonl')) as f:
            for line in f:
                d = json.loads(line)
                out[d['case']] = d
        return out
    ra, rb = load(a), load(b)
    same = True
    for case in [c for c in ra if c in rb]:
        x, y = ra[case], rb[case]
        ok = x['rc'] == y['rc'] == 0 and x['hashes'] == y['hashes']
        same &= ok
        print(f'{"SAME" if ok else "DIFF"} {case}  {x["seconds"]}s {x["peak_mb"]}MB -> {y["seconds"]}s {y["peak_mb"]}MB')
    return same


def main():
    if sys.argv[1] == 'layout':
        layout(*sys.argv[2:4])
        return
    if sys.argv[1] == 'compare':
        sys.exit(0 if compare(*sys.argv[2:4]) else 1)
    if sys.argv[1] == '--case':
        repo, data, out, case = sys.argv[2:6]
        result = run_case(repo, data, out, case)
        with open(os.path.join(out, case, 'hashes.json'), 'w') as f:
            json.dump(result, f, sort_keys=True)
        return
    import psutil
    assert sys.argv[1] == 'run', __doc__
    repo, data, out = sys.argv[2:5]
    os.makedirs(out, exist_ok=True)
    wanted = sys.argv[5:]
    table = cases(data)
    order = [c for c in table if not wanted or c in wanted or table[c][0] in wanted]
    for case in order:
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, __file__, '--case', repo, data, out, case],
                                stdout=open(os.path.join(out, f'{case}.log'), 'w'), stderr=subprocess.STDOUT)
        ps = psutil.Process(proc.pid)
        peak = 0
        while proc.poll() is None:
            peak = max(peak, tree_rss(ps))
            time.sleep(0.2)
        seconds = round(time.time() - t0, 1)
        hashes = None
        if proc.returncode == 0:
            hashes = json.load(open(os.path.join(out, case, 'hashes.json')))
        line = dict(case=case, rc=proc.returncode, seconds=seconds, peak_mb=round(peak / 2 ** 20), hashes=hashes)
        print(json.dumps(line), flush=True)
        with open(os.path.join(out, 'manifest.jsonl'), 'a') as f:
            f.write(json.dumps(line) + '\n')


if __name__ == '__main__':
    main()
