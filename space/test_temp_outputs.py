'''
temp_outputs.py and its wiring in app.py: python space/test_temp_outputs.py
(gradio 6.33.0; no torch, no weights).
'''
import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import temp_outputs

HOUR = 3600


def made(folder, name, inside=None):
    '''folder/name: a folder (name ends in /, with a file inside if given) or a file, made now.'''
    path = os.path.join(folder, name.rstrip('/'))
    if name.endswith('/'):
        os.makedirs(path)
        if inside is not None:
            with open(os.path.join(path, inside), 'w') as f:
                f.write('x')
    else:
        with open(path, 'w') as f:
            f.write('x')
    return path


# Everything is made now (ctime cannot be set back): sweep() is asked how things look from later on.


def test_old_output_folders_go_and_the_rest_stay():
    with tempfile.TemporaryDirectory() as folder:
        made(folder, 'seethrough_out_old/', 'seethrough_output.psd')
        made(folder, 'seethrough_keyforms_old/', 'keyforms.json')
        made(folder, 'seethrough_scratch_old/')
        made(folder, 'seethrough_tag_embeds_0123456789abcdef.pt')
        made(folder, 'seethrough_tag_embeds_0123456789abcdef.pt.x1y2.partial')
        made(folder, 'seethrough_loose_file.png')
        made(folder, 'gradio/', 'kept_by_gradio.png')
        made(folder, 'other_app_dir/', 'theirs.txt')
        later = time.time() + 2 * HOUR
        assert temp_outputs.sweep(folder, keep=HOUR, now=later) == [
            'seethrough_keyforms_old', 'seethrough_out_old', 'seethrough_scratch_old']
        assert sorted(os.listdir(folder)) == [
            'gradio', 'other_app_dir', 'seethrough_loose_file.png', 'seethrough_tag_embeds_0123456789abcdef.pt',
            'seethrough_tag_embeds_0123456789abcdef.pt.x1y2.partial']


def test_a_folder_goes_only_once_older_than_keep():
    with tempfile.TemporaryDirectory() as folder:
        made(folder, 'seethrough_out_new/', 'refine.zip')
        now = time.time()
        assert temp_outputs.sweep(folder, keep=HOUR, now=now + HOUR - 60) == []
        assert temp_outputs.sweep(folder, keep=HOUR, now=now + HOUR + 60) == ['seethrough_out_new']


def test_a_missing_folder_is_nothing_to_sweep():
    assert temp_outputs.sweep('/nonexistent/seethrough-test', keep=HOUR) == []


def test_the_thread_sweeps_on_its_schedule():
    with tempfile.TemporaryDirectory() as folder:
        made(folder, 'seethrough_out_a/', 'a.psd')
        lines = []
        thread = temp_outputs.every(lines.append, interval=0.2, keep=0, folder=folder)
        assert thread.daemon
        deadline = time.time() + 5
        while os.path.exists(os.path.join(folder, 'seethrough_out_a')) and time.time() < deadline:
            time.sleep(0.05)
        assert not os.path.exists(os.path.join(folder, 'seethrough_out_a'))
        made(folder, 'seethrough_out_b/', 'b.psd')
        deadline = time.time() + 5
        while os.path.exists(os.path.join(folder, 'seethrough_out_b')) and time.time() < deadline:
            time.sleep(0.05)
        assert not os.path.exists(os.path.join(folder, 'seethrough_out_b'))
        assert any('removed 1 older than 0s' in line for line in lines)


def test_a_failed_sweep_is_said_and_the_next_one_runs():
    lines, calls = [], []

    def failing(folder, keep):
        calls.append(1)
        raise PermissionError('denied')

    real = temp_outputs.sweep
    temp_outputs.sweep = failing
    try:
        temp_outputs.every(lines.append, interval=0.1, keep=0, folder='/unused')
        deadline = time.time() + 5
        while len(calls) < 2 and time.time() < deadline:
            time.sleep(0.05)
    finally:
        temp_outputs.sweep = real
    assert len(calls) >= 2 and any('sweep failed' in line for line in lines)


def test_files_outlast_every_job_that_can_still_use_them():
    assert temp_outputs.KEEP_SECONDS >= 2 * temp_outputs.RIG_JOB_SECONDS == 6 * HOUR
    assert temp_outputs.EVERY_SECONDS <= HOUR


def test_the_app_hands_gradio_the_schedule_and_starts_the_sweep():
    import test_contract

    sweeps = lambda: sum(t.name == 'temp-outputs' for t in threading.enumerate())
    before = sweeps()
    app = test_contract.load_app()
    assert app.demo.delete_cache == (temp_outputs.EVERY_SECONDS, temp_outputs.KEEP_SECONDS)
    assert sweeps() == before + 1


def test_gradio_removes_its_copies_of_answers_after_keep_seconds():
    '''What delete_cache=(.., KEEP_SECONDS) does with a returned file: kept while young, gone once old.'''
    import gradio as gr
    from gradio import route_utils
    from gradio.route_utils import delete_files_created_by_app

    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as cache, \
            mock.patch.dict(os.environ, {'GRADIO_TEMP_DIR': cache}):
        source = os.path.join(folder, 'seethrough_output.psd')
        with open(source, 'wb') as f:
            f.write(b'psd')
        with gr.Blocks(delete_cache=(temp_outputs.EVERY_SECONDS, temp_outputs.KEEP_SECONDS)) as demo:
            out = gr.File()
        copy = out.move_resource_to_block_cache(source)
        assert copy.startswith(cache) and os.path.exists(copy)
        delete_files_created_by_app(demo, temp_outputs.KEEP_SECONDS)
        assert os.path.exists(copy)
        # Age is the later of ctime and mtime, and ctime cannot be set back: look from later on instead.
        later = time.time() + temp_outputs.KEEP_SECONDS + 60

        class Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromtimestamp(later)

        with mock.patch.object(route_utils, 'datetime', Later):
            delete_files_created_by_app(demo, temp_outputs.KEEP_SECONDS)
        assert not os.path.exists(copy)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
