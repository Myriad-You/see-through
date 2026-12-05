"""
LayerDiff 3D's text encoders only ever encode the 24 tags of its two passes
(KDiffusionStableDiffusionXLPipeline.cache_tag_embeds), after which the
pipeline drops them. On ZeroGPU what a worker caches lasts only as long as
that worker (spaces reuses an idle one, and starts new ones), so every new
worker put both encoders (~0.8 B parameters) on the GPU to encode the same
24 tags again.

The first call that needs them encodes them as before (encoders on the GPU in
bf16, the same two batches) and leaves those very tensors in a file; later
calls, in later processes, read them back. The file is keyed by the encoders'
checkpoints, the torch and transformers versions and the GPU the call holds
(its name and number of SMs: ZeroGPU lends more than one kind), worked out
inside that call. A file that cannot be read, or does not hold the 24 tags'
embeddings as encoding gives them, is removed and the tags encoded again.

Nothing here is imported or computed before a GPU call: the app imports this
module, which imports only the standard library at its top.
"""
import glob
import hashlib
import json
import os
import tempfile
import time

# The tags cache_tag_embeds encodes for a v3 model, in its two batches.
BODY_TAGS = ['front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear',
             'footwear', 'tail', 'wings', 'objects']
HEAD_TAGS = ['headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose',
             'mouth']
TAGS = BODY_TAGS + HEAD_TAGS
# Each tag's [prompt_embeds, pooled_prompt_embeds] as SDXL's two encoders give them: 77 tokens of
# CLIP-L's 768 and OpenCLIP bigG's 1280 features side by side, and bigG's pooled 1280.
SHAPES = ((1, 77, 2048), (1, 1280))
PREFIX = 'seethrough_tag_embeds_'
# A partial file this old was left by a writer that was killed (a write takes a second or so).
STALE_SECONDS = 600


def gpu_identity():
    """The GPU this call holds: its name and number of SMs. Only inside a GPU call."""
    import torch

    device = torch.cuda.current_device()
    return torch.cuda.get_device_name(device), torch.cuda.get_device_properties(device).multi_processor_count


def cache_path(checkpoints, gpu, folder=None):
    """The file for these encoders (their checkpoints) encoded on this GPU (gpu_identity)."""
    import torch
    import transformers

    key = json.dumps([list(checkpoints), str(torch.__version__), str(transformers.__version__), list(gpu)])
    return os.path.join(folder or tempfile.gettempdir(),
                        f"{PREFIX}{hashlib.sha1(key.encode()).hexdigest()[:16]}.pt")


def valid(embeds):
    """Whether embeds holds the 24 tags' embeddings as encoding gives them: bf16, of SHAPES."""
    import torch

    if not isinstance(embeds, dict) or set(embeds) != set(TAGS):
        return False
    for pair in embeds.values():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        for tensor, shape in zip(pair, SHAPES):
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
                return False
    return True


def load(path, log):
    """The embeddings kept at path, or None: a file that cannot be read or is not valid is removed."""
    import torch

    try:
        embeds = torch.load(path)
        if valid(embeds):
            return embeds
        reason = "not the 24 tags' bf16 embeddings"
    except Exception as error:  # a torn or foreign file: encode again
        reason = repr(error)
    log(f"Tag embeddings in {path} unusable ({reason}): removed, encoding again")
    try:
        os.remove(path)
    except OSError:
        pass
    return None


def clear_stale(folder, now=None):
    """Removes the partial files writers killed mid-write left in folder (older than STALE_SECONDS); returns how many."""
    now = time.time() if now is None else now
    removed = 0
    for partial in glob.glob(os.path.join(folder, PREFIX + '*.partial')):
        try:
            if now - os.path.getmtime(partial) > STALE_SECONDS:
                os.remove(partial)
                removed += 1
        except OSError:  # another process removed or renamed it
            pass
    return removed


def save(path, embeds):
    """embeds written to path whole or not at all, whoever else writes it at the same time."""
    import torch

    clear_stale(os.path.dirname(path))
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".",
                                     suffix=".partial", delete=False) as f:
        partial = f.name
    try:
        torch.save(embeds, partial)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def ready(pipe, checkpoints, encode, log, gpu=None, folder=None):
    """
    pipe's tag embeddings in place (pipe._cached_prompt_embeds): kept in
    memory already, read from the file, or encoded by encode() and written.
    Inside a GPU call. Returns how: 'kept', 'read' or 'encoded'. When the
    file's key cannot be worked out, encodes as before and keeps no file.
    """
    if pipe._cached_prompt_embeds:
        return "kept"
    try:
        gpu = gpu if gpu is not None else gpu_identity()
        path = cache_path(checkpoints, gpu, folder)
        on = f" (on {gpu[0]}, {gpu[1]} SMs)"
    except Exception as error:
        log(f"Tag embeddings: no file to keep them in ({error!r}); encoding as before")
        path, on = None, ""
    if path is not None and os.path.exists(path):
        embeds = load(path, log)
        if embeds is not None:
            pipe._cached_prompt_embeds = embeds
            log(f"Tag embeddings read from {path}{on}")
            return "read"
    encode()
    if path is not None:
        try:
            save(path, pipe._cached_prompt_embeds)
            log(f"Tag embeddings encoded and kept in {path}{on}")
        except Exception as error:  # the next call encodes them again, as before
            log(f"Tag embeddings encoded, not kept ({error!r})")
    return "encoded"
