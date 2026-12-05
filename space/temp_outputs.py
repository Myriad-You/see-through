"""
How long an answer's files stay on the Space's disk, and the sweep that
clears this app's own temp folders.

Gradio keeps a copy of every file an endpoint returns, and every upload, in
its cache (/tmp/gradio); app.py hands it KEEP_SECONDS and EVERY_SECONDS as
gr.Blocks(delete_cache=...), so those copies go KEEP_SECONDS after they were
made (or last handed out again). Gradio knows nothing of the folders the
endpoints write their results in before it copies them (tempfile.mkdtemp,
prefix seethrough_), nor of a call's scratch folder left behind when its
process is killed: sweep() clears those on the same schedule.

Callers fetch an answer's files by the URLs in it, after the call is over,
and Myriad's rig service names them again later: it remembers each file it
sent or fetched (by its bytes) for the rest of the job, checks the file is
still there, and passes its path back as a later call's input instead of
uploading it again (a figure's decompositions go back into the turn checks
and the keyforms fit, after drawings that can take hours). All of that
happens before the job's deadline, three hours after it was first picked up
(rig-server, routes/jobs.rs); a file gone by then is uploaded again, but one
that goes between that check and the Space reading it fails the call.
KEEP_SECONDS is twice that deadline, so no file a job can still use is
removed; a sweep every hour puts the most a file stays at seven hours.
"""
import os
import shutil
import tempfile
import threading
import time

# The rig service's job deadline (see above), and how long an answer's files stay.
RIG_JOB_SECONDS = 3 * 60 * 60
KEEP_SECONDS = 2 * RIG_JOB_SECONDS
# How often both sweeps run.
EVERY_SECONDS = 60 * 60
# Every temp folder this app's endpoints make starts with this.
PREFIX = "seethrough_"
# Under the same prefix but not an output: the tag embeddings' cache
# (tag_embeds.py), a file meant to last as long as the worker, and its own partials.
KEPT = ("seethrough_tag_embeds_",)


def sweep(folder=None, keep=None, now=None):
    """
    Removes this app's temp folders in folder (the temp folder) made or last
    changed more than keep seconds ago (the later of mtime and ctime, as
    Gradio ages its cache); returns their names. Files, and folders of other
    prefixes, stay. A call writes its folder within minutes; keep is hours.
    """
    folder = folder or tempfile.gettempdir()
    keep = KEEP_SECONDS if keep is None else keep
    now = time.time() if now is None else now
    removed = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return removed
    for entry in entries:
        if not entry.name.startswith(PREFIX) or entry.name.startswith(KEPT):
            continue
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            st = entry.stat(follow_symlinks=False)
            if now - max(st.st_mtime, st.st_ctime) <= keep:
                continue
        except OSError:  # removed meanwhile
            continue
        shutil.rmtree(entry.path, ignore_errors=True)
        removed.append(entry.name)
    return sorted(removed)


def every(log, interval=None, keep=None, folder=None):
    """A daemon thread that sweeps every interval seconds (the first after one interval)."""
    interval = EVERY_SECONDS if interval is None else interval

    def loop():
        while True:
            time.sleep(interval)
            try:
                removed = sweep(folder, keep)
            except Exception as error:  # the next round tries again
                log(f"Temp folders: sweep failed ({error!r})")
                continue
            if removed:
                log(f"Temp folders: removed {len(removed)} older than {KEEP_SECONDS if keep is None else keep}s")

    thread = threading.Thread(target=loop, name="temp-outputs", daemon=True)
    thread.start()
    return thread
