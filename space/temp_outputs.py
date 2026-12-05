"""
How long an answer's files stay on the Space's disk, and the sweep that
clears this app's own temp folders.

Callers fetch an answer's files by the URLs in it, which point at Gradio's
copies in its cache (/tmp/gradio), as do uploads. Myriad's rig service also
names them again later: it remembers each file it sent or fetched (by its
bytes) for the rest of the job, checks the file is still there, and passes
its path back as a later call's input instead of uploading it again (a
figure's decompositions go back into the turn checks and the keyforms fit,
after drawings that can take hours). All of that happens before the job's
deadline, three hours after it was first picked up (RIG_JOB_SECONDS, copied
from rig-server's routes/jobs.rs: raise it with that); a file gone by then is
uploaded again, but one that goes between that check and the Space reading
it fails the call.

So app.py hands Gradio delete_cache=(EVERY_SECONDS, KEEP_SECONDS): each hour
its copies older than KEEP_SECONDS, twice that deadline, go. Gradio ages a
file by the later of its ctime and mtime, and (6.33.0) touches a cached copy
when it hands it out again, so a file a job can still use is at most three
hours old. On a clean shutdown Gradio also removes every copy it made, of
any age: a restarted Space or worker starts with none, and the rig service
uploads again.

The endpoints first write their results in folders of their own
(tempfile.mkdtemp, prefix seethrough_), which Gradio copies from and knows
nothing of; a killed call leaves its scratch folder there too. No caller sees
those paths, so sweep() clears them, on the same schedule, once OWN_SECONDS
old: far longer than any call takes (ZeroGPU stops one at 120-300 s; the rig
service's own GPU worker sets no limit, so a call running past an hour there
would lose its scratch folder).
"""
import os
import shutil
import tempfile
import threading
import time

# The rig service's job deadline (see above), and how long an answer's files stay.
RIG_JOB_SECONDS = 3 * 60 * 60
KEEP_SECONDS = 2 * RIG_JOB_SECONDS
# How long the endpoints' own folders stay (the longest call is a few minutes).
OWN_SECONDS = 60 * 60
# How often both sweeps run.
EVERY_SECONDS = 60 * 60
# Every temp folder this app's endpoints make starts with this.
PREFIX = "seethrough_"
# Under the same prefix but not an output: the tag embeddings' cache
# (tag_embeds.py), meant to last as long as the worker. They are files, which
# sweep() leaves anyway; named here so that stays so.
KEPT = ("seethrough_tag_embeds_",)


def sweep(folder=None, keep=None, now=None):
    """
    Removes this app's temp folders in folder (the temp folder) made or last
    changed more than keep seconds ago (the later of mtime and ctime, as
    Gradio ages its cache); returns the names of those removed. Files, and
    folders of other prefixes, stay.
    """
    folder = folder or tempfile.gettempdir()
    keep = OWN_SECONDS if keep is None else keep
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
        if not os.path.lexists(entry.path):
            removed.append(entry.name)
    return sorted(removed)


def schedule(folder=None, interval=None, keep=None, gradio=None):
    """
    The line that says what is cleared: this app's folders (as every() sweeps
    them) and, given gradio=(its cache folder, delete_cache), Gradio's cache.
    """
    folder = folder or tempfile.gettempdir()
    interval = EVERY_SECONDS if interval is None else interval
    keep = OWN_SECONDS if keep is None else keep
    line = (f"Temp files: folders {os.path.join(folder, PREFIX)}* swept every {interval}s,"
            f" removed once older than {keep}s")
    if gradio is not None:
        cache, delete_cache = gradio
        frequency, age = delete_cache or (None, None)
        if frequency and age:  # as Gradio decides whether to sweep at all
            line += (f"; Gradio, once serving, removes the copies it made in {cache} (answers, uploads)"
                     f" every {frequency}s once older than {age}s (delete_cache)")
        else:
            line += f"; Gradio's copies in {cache} are never removed (delete_cache={delete_cache!r})"
    return line


def every(log, interval=None, keep=None, folder=None, stop=None, gradio=None):
    """
    A daemon thread that sweeps every interval seconds (the first after one
    interval), until stop (a threading.Event, also thread.stop) is set. Logs
    schedule() (with gradio, see there) as it starts it.
    """
    interval = EVERY_SECONDS if interval is None else interval
    stop = stop or threading.Event()

    def loop():
        while not stop.wait(interval):
            try:
                removed = sweep(folder, keep)
            except Exception as error:  # the next round tries again
                log(f"Temp folders: sweep failed ({error!r})")
                continue
            if removed:
                log(f"Temp folders: removed {len(removed)} older than {OWN_SECONDS if keep is None else keep}s")

    thread = threading.Thread(target=loop, name="temp-outputs", daemon=True)
    thread.stop = stop
    log(schedule(folder, interval, keep, gradio))  # before the thread can say anything
    thread.start()
    return thread
