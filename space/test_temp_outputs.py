'''
temp_outputs.py and its wiring in app.py: python space/test_temp_outputs.py
(gradio 6.33.0; no torch, no weights).
'''
import os
import subprocess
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


def gone(path, within=5):
    deadline = time.time() + within
    while os.path.exists(path) and time.time() < deadline:
        time.sleep(0.05)
    return not os.path.exists(path)


def test_the_thread_sweeps_on_its_schedule_until_stopped():
    with tempfile.TemporaryDirectory() as folder:
        lines = []
        first = made(folder, 'seethrough_out_a/', 'a.psd')
        thread = temp_outputs.every(lines.append, interval=0.2, keep=0, folder=folder)
        try:
            assert thread.daemon
            assert lines[0] == (f'Temp files: folders {os.path.join(folder, "seethrough_")}* swept every 0.2s,'
                                ' removed once older than 0s')
            assert gone(first)
            assert gone(made(folder, 'seethrough_out_b/', 'b.psd'))
            assert any('removed 1 older than 0s' in line for line in lines)
        finally:
            thread.stop.set()
            thread.join(5)
        assert not thread.is_alive()


def test_a_failed_sweep_is_said_and_the_same_thread_goes_on():
    lines, calls = [], []

    def failing(folder, keep):
        calls.append(threading.current_thread().ident)
        raise PermissionError('denied')

    with mock.patch.object(temp_outputs, 'sweep', failing):
        thread = temp_outputs.every(lines.append, interval=0.1, keep=0, folder='/unused')
        try:
            deadline = time.time() + 5
            while len(calls) < 2 and time.time() < deadline:
                time.sleep(0.05)
        finally:
            thread.stop.set()
            thread.join(5)
    assert len(calls) >= 2 and set(calls) == {thread.ident}
    assert any('sweep failed' in line for line in lines)


def test_a_folder_changed_lately_stays_whatever_its_mtime():
    '''Age is the later of mtime and ctime: a folder whose mtime was set back but that changed now stays.'''
    with tempfile.TemporaryDirectory() as folder:
        path = made(folder, 'seethrough_out_moved/', 'seethrough_output.psd')
        old = time.time() - 2 * HOUR
        os.utime(path, (old, old))
        assert temp_outputs.sweep(folder, keep=HOUR) == []
        assert os.path.exists(path)


def test_a_folder_that_cannot_be_removed_is_not_said_removed():
    with tempfile.TemporaryDirectory() as folder:
        made(folder, 'seethrough_out_stuck/', 'x.psd')
        with mock.patch.object(temp_outputs.shutil, 'rmtree', lambda path, ignore_errors=False: None):
            assert temp_outputs.sweep(folder, keep=HOUR, now=time.time() + 2 * HOUR) == []


def test_files_outlast_every_job_that_can_still_use_them():
    # RIG_JOB_SECONDS is the rig service's job deadline, copied by hand; this keeps KEEP_SECONDS tied to it.
    assert temp_outputs.KEEP_SECONDS >= 2 * temp_outputs.RIG_JOB_SECONDS == 6 * HOUR
    assert 60 <= temp_outputs.EVERY_SECONDS <= HOUR
    # The endpoints' own folders go sooner, yet long after the longest call (300 s on the GPU).
    assert 10 * 300 <= temp_outputs.OWN_SECONDS < temp_outputs.KEEP_SECONDS


def gradio_part(cache, frequency, age):
    return (f"; Gradio, once serving, removes the copies it made in {cache} (answers, uploads)"
            f" every {frequency}s once older than {age}s (delete_cache)")


def test_the_line_says_both_schedules():
    line = temp_outputs.schedule('/tmp', 3600, 3600, gradio=('/tmp/gradio', (3600, 21600)))
    assert line == ("Temp files: folders /tmp/seethrough_* swept every 3600s, removed once older than 3600s"
                    + gradio_part('/tmp/gradio', 3600, 21600))


def test_a_delete_cache_gradio_would_not_run_is_said_so():
    # Gradio sweeps only when both its frequency and age are set (route_utils.create_lifespan_handler).
    for setting in (None, (3600, 0), (0, 21600)):
        assert temp_outputs.schedule('/tmp', gradio=('/tmp/gradio', setting)).endswith(
            f"; Gradio's copies in /tmp/gradio are never removed (delete_cache={setting!r})")


def app_log(env):
    '''The Temp files: lines app.py logs when imported (stubbed, as test_contract does) with env.'''
    script = (
        'import contextlib, sys; sys.path.insert(0, sys.argv[1]); import test_contract; '
        'test_contract.contextlib.redirect_stdout = lambda f: contextlib.nullcontext(); '
        'test_contract.load_app()')
    run = subprocess.run([sys.executable, '-c', script, HERE], env=env, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    return [line for line in run.stdout.splitlines() if 'Temp files:' in line]


def test_the_app_says_in_its_log_what_it_clears():
    '''The Space's log at startup: one line with the sweep's schedule and Gradio's delete_cache, as set.'''
    every, keep, own = temp_outputs.EVERY_SECONDS, temp_outputs.KEEP_SECONDS, temp_outputs.OWN_SECONDS
    with tempfile.TemporaryDirectory() as temp:
        env = {k: v for k, v in os.environ.items() if k != 'GRADIO_TEMP_DIR'}
        env['TMPDIR'] = temp
        # Gradio's own default, as on the Space: <temp>/gradio, resolved.
        cache = os.path.realpath(os.path.join(temp, 'gradio'))
        said = app_log(env)
        assert said == [said[0]] and said[0].endswith(
            f"Temp files: folders {os.path.join(temp, 'seethrough_')}* swept every {every}s,"
            f" removed once older than {own}s" + gradio_part(cache, every, keep)), said
        # A cache moved elsewhere is named as Gradio uses it.
        env['GRADIO_TEMP_DIR'] = os.path.join(temp, 'elsewhere')
        said = app_log(env)
        assert len(said) == 1 and said[0].endswith(gradio_part(os.path.join(temp, 'elsewhere'), every, keep)), said


def test_the_app_hands_gradio_the_schedule_and_starts_the_sweep():
    import test_contract

    app = test_contract.load_app()
    assert app.demo.delete_cache == (temp_outputs.EVERY_SECONDS, temp_outputs.KEEP_SECONDS)
    assert app._temp_sweep.name == 'temp-outputs' and app._temp_sweep.is_alive()


def test_gradio_removes_its_copies_of_answers_after_keep_seconds():
    '''
    What delete_cache=(.., KEEP_SECONDS) does with a returned file: kept while young, gone once old.
    Gradio's own ageing, called directly; that the served app schedules it is Gradio's (routes.py lifespan).
    '''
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
