'''
The Space's API, as callers see it: every named endpoint's parameters and
outputs, by name, component, type and default, against api_contract.json.
Myriad's rig service calls these by name and reads the answers by position,
so a change here is a change for it.

  python space/test_contract.py           check (gradio 6.33.0; no torch, no weights)
  python space/test_contract.py --write   write api_contract.json anew, for a change meant to be made

app.py is imported with the GPU side stubbed out: nothing is loaded or run.
'''
import contextlib
import io
import json
import os.path as osp
import sys
import types
from unittest import mock

HERE = osp.dirname(osp.abspath(__file__))
REPO = osp.dirname(HERE)
CONTRACT = osp.join(HERE, 'api_contract.json')


def load_app():
    '''space/app.py with the models stubbed: the Space's layout puts the scripts beside it (sync.sh).'''
    sys.path[:0] = [HERE, osp.join(REPO, 'inference', 'scripts'), osp.join(REPO, 'common')]
    spaces = types.ModuleType('spaces')
    spaces.GPU = lambda fn=None, **_: fn if callable(fn) else (lambda f: f)
    sys.modules['spaces'] = spaces
    for name in ('torch', 'transformers', 'modules', 'modules.layerdiffuse', 'modules.layerdiffuse.diffusers_kdiffusion_sdxl',
                 'modules.layerdiffuse.layerdiff3d', 'modules.layerdiffuse.vae', 'modules.marigold',
                 'utils.inference_utils', 'utils.torch_utils'):
        sys.modules.setdefault(name, mock.MagicMock(name=name))
    for name in ('torch', 'transformers'):
        sys.modules[name].__version__ = 'stub'
    sys.modules['torch'].cuda.is_available.return_value = False
    with contextlib.redirect_stdout(io.StringIO()):
        import app
    return app


def contract(app):
    '''What a caller relies on: per named endpoint, its parameters and its outputs, in order.'''
    info = app.demo.get_api_info()
    out = {}
    for name, endpoint in sorted(info['named_endpoints'].items()):
        out[name] = {
            'parameters': [dict(name=p['parameter_name'], component=p['component'], type=p['python_type']['type'],
                                has_default=p['parameter_has_default'], default=p['parameter_default'])
                           for p in endpoint['parameters']],
            'returns': [dict(component=r['component'], type=r['python_type']['type']) for r in endpoint['returns']],
        }
    return out


def test_contract():
    with open(CONTRACT) as f:
        kept = json.load(f)
    now = contract(load_app())
    if now != kept:
        lines = []
        for name in sorted(set(kept) | set(now)):
            if kept.get(name) != now.get(name):
                lines.append(f'{name}:\n  kept {json.dumps(kept.get(name))}\n  now  {json.dumps(now.get(name))}')
        raise AssertionError('the API changed:\n' + '\n'.join(lines))


if __name__ == '__main__':
    if sys.argv[1:] == ['--write']:
        with open(CONTRACT, 'w') as f:
            json.dump(contract(load_app()), f, indent=1, sort_keys=True)
            f.write('\n')
        print('wrote', CONTRACT)
    else:
        test_contract()
        print('ok test_contract')
