'''
tag_embeds.py: python space/test_tag_embeds.py (torch, transformers; CPU only,
a stand-in pipeline whose "encoding" makes bf16 tensors of the real shapes).
'''
import os
import sys
import tempfile
import threading
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import tag_embeds

GPU = ('Test GPU', 108)
CHECKPOINTS = ['repo', 'te1', 'te2']


def pipe():
    return types.SimpleNamespace(_cached_prompt_embeds={})


def encoder(p, calls, seed=0):
    '''What cache_tag_embeds leaves: each tag's [prompt, pooled], bf16.'''
    def encode():
        calls.append(1)
        g = torch.Generator().manual_seed(seed)
        p._cached_prompt_embeds = {tag: [torch.randn(tag_embeds.SHAPES[0], generator=g).to(torch.bfloat16),
                                         torch.randn(tag_embeds.SHAPES[1], generator=g).to(torch.bfloat16)]
                                   for tag in tag_embeds.TAGS}
    return encode


def same(a, b):
    return set(a) == set(b) and all(torch.equal(x, y) for t in a for x, y in zip(a[t], b[t]))


def run(p, calls, folder, gpu=GPU, lines=None, seed=0):
    return tag_embeds.ready(p, CHECKPOINTS, encoder(p, calls, seed), (lines if lines is not None else []).append,
                            gpu=gpu, folder=folder)


def test_encoded_once_then_read_bit_for_bit():
    with tempfile.TemporaryDirectory() as folder:
        first, calls, lines = pipe(), [], []
        assert run(first, calls, folder, lines=lines) == 'encoded' and calls == [1]
        assert any('kept in' in line and '(on Test GPU, 108 SMs)' in line for line in lines)
        assert run(first, calls, folder) == 'kept' and calls == [1]
        later, lines = pipe(), []
        assert run(later, calls, folder, lines=lines, seed=1) == 'read' and calls == [1]
        assert same(first._cached_prompt_embeds, later._cached_prompt_embeds)
        assert any('read from' in line and '(on Test GPU, 108 SMs)' in line for line in lines)
        assert [n for n in os.listdir(folder) if n.endswith('.partial')] == []


def test_another_gpu_encodes_again():
    with tempfile.TemporaryDirectory() as folder:
        calls = []
        run(pipe(), calls, folder)
        assert run(pipe(), calls, folder, gpu=('Other GPU', 132)) == 'encoded' and calls == [1, 1]
        assert len(os.listdir(folder)) == 2


def test_a_torn_file_is_removed_and_encoded_again():
    with tempfile.TemporaryDirectory() as folder:
        calls = []
        run(pipe(), calls, folder)
        path = tag_embeds.cache_path(CHECKPOINTS, GPU, folder)
        with open(path, 'r+b') as f:
            f.truncate(100)
        lines = []
        p = pipe()
        assert run(p, calls, folder, lines=lines) == 'encoded' and calls == [1, 1]
        assert any('unusable' in line for line in lines)
        assert tag_embeds.valid(torch.load(path)) and same(torch.load(path), p._cached_prompt_embeds)


def test_a_file_of_other_embeddings_is_not_used():
    with tempfile.TemporaryDirectory() as folder:
        path = tag_embeds.cache_path(CHECKPOINTS, GPU, folder)
        calls = []
        source = pipe()
        encoder(source, [])()
        bad = dict(source._cached_prompt_embeds)
        for wrong in ({k: v for k, v in bad.items() if k != 'mouth'},
                      dict(bad, face=[t.float() for t in bad['face']]),
                      dict(bad, face=[bad['face'][0][:, :10], bad['face'][1]])):
            torch.save(wrong, path)
            assert run(pipe(), calls, folder) == 'encoded'
        assert len(calls) == 3


def test_readers_only_ever_see_a_whole_file():
    '''Eight writers, each with embeddings of its own, while readers keep reading: every read is one writer's whole.'''
    with tempfile.TemporaryDirectory() as folder:
        path = tag_embeds.cache_path(CHECKPOINTS, GPU, folder)
        written = []
        for seed in range(8):
            source = pipe()
            encoder(source, [], seed)()
            written.append(source._cached_prompt_embeds)
        stop = threading.Event()
        seen, torn = [], []

        def read():
            while not stop.is_set():
                if not os.path.exists(path):
                    continue
                try:
                    got = torch.load(path)
                except Exception as error:  # a file read while it was being written
                    torn.append(repr(error))
                    continue
                seen.append(next((i for i, w in enumerate(written) if same(got, w)), None))

        readers = [threading.Thread(target=read) for _ in range(3)]
        [t.start() for t in readers]
        writers = [threading.Thread(target=tag_embeds.save, args=(path, w)) for w in written * 4]
        [t.start() for t in writers]
        [t.join() for t in writers]
        stop.set()
        [t.join() for t in readers]
        assert torn == [], torn[:3]
        assert seen and None not in seen
        assert any(same(torch.load(path), w) for w in written)
        assert os.listdir(folder) == [os.path.basename(path)]


def test_a_torn_file_goes_even_when_the_new_one_cannot_be_written():
    with tempfile.TemporaryDirectory() as folder:
        calls = []
        run(pipe(), calls, folder)
        path = tag_embeds.cache_path(CHECKPOINTS, GPU, folder)
        with open(path, 'r+b') as f:
            f.truncate(100)
        real = tag_embeds.save

        def fail(*_):
            raise OSError('disk full')

        tag_embeds.save = fail
        lines = []
        try:
            assert run(pipe(), calls, folder, lines=lines) == 'encoded' and calls == [1, 1]
        finally:
            tag_embeds.save = real
        assert not os.path.exists(path)
        assert any('unusable' in line for line in lines) and any('not kept' in line for line in lines)


def test_partials_a_killed_writer_left_are_cleared():
    with tempfile.TemporaryDirectory() as folder:
        old = os.path.join(folder, tag_embeds.PREFIX + 'x.pt.abc.partial')
        fresh = os.path.join(folder, tag_embeds.PREFIX + 'x.pt.def.partial')
        other = os.path.join(folder, 'someone_else.partial')
        for name in (old, fresh, other):
            open(name, 'w').close()
        then = os.path.getmtime(old) - tag_embeds.STALE_SECONDS - 1
        os.utime(old, (then, then))
        os.utime(other, (then, then))
        run(pipe(), [], folder)
        names = sorted(os.listdir(folder))
        assert os.path.basename(old) not in names
        assert os.path.basename(fresh) in names and os.path.basename(other) in names


def test_without_a_gpu_to_key_on_it_encodes_as_before():
    with tempfile.TemporaryDirectory() as folder:
        calls, lines = [], []
        p = pipe()
        # gpu=None asks torch.cuda, which has no GPU here.
        assert tag_embeds.ready(p, CHECKPOINTS, encoder(p, calls), lines.append, folder=folder) == 'encoded'
        assert calls == [1] and os.listdir(folder) == [] and any('no file' in line for line in lines)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for test in tests:
        test()
        print('ok', test.__name__)
