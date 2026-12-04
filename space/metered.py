"""
Every named endpoint's answer ends with a receipt, {"gpu_ms": n}: the
milliseconds the call held a GPU. It is one more output after the endpoint's
own, so a client that reads the answer by position finds everything where it
was. The demo's legacy `inference` endpoint answers without one; a client
finding none times the call by the wall clock.

A GPU endpoint is timed beneath its allocation (`held_gpu` under
`spaces.GPU`), so the wait for a GPU and the hand-over to the GPU process are
not counted. An endpoint that runs on the CPU only answers 0.
"""
import functools
import time


class Held:
    """An answer and how long its call held the GPU. Picklable: on ZeroGPU it
    comes back from the process the GPU was lent to."""

    __slots__ = ("answer", "gpu_ms")

    def __init__(self, answer, gpu_ms):
        self.answer = answer
        self.gpu_ms = gpu_ms

    def __reduce__(self):
        return Held, (self.answer, self.gpu_ms)


def held_gpu(fn):
    """fn's answer with the milliseconds it ran. Goes beneath `spaces.GPU`."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        start = time.perf_counter()
        answer = fn(*args, **kwargs)
        return Held(answer, round((time.perf_counter() - start) * 1000))

    return run


def answer(fn, outputs):
    """fn answering its `outputs` values and then the receipt."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        value = fn(*args, **kwargs)
        gpu_ms = 0
        if isinstance(value, Held):
            value, gpu_ms = value.answer, value.gpu_ms
        values = (value,) if outputs == 1 else tuple(value)
        if len(values) != outputs:
            raise ValueError(f"{fn.__name__} answered {len(values)} values for {outputs} outputs")
        return (*values, {"gpu_ms": gpu_ms})

    return run


def click(button, fn, inputs, outputs, receipt, **kwargs):
    """button.click with the receipt component after the endpoint's outputs."""
    return button.click(fn=answer(fn, len(outputs)), inputs=inputs, outputs=[*outputs, receipt], **kwargs)
