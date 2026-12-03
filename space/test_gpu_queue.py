'''
GPU_QUEUE: python test_gpu_queue.py (needs gradio)
app.py is served with its models stubbed and the GPU endpoints' bodies swapped
for a one-second sleep; three GPU calls are sent at once. Unset, as on the
Space, they run side by side; with GPU_QUEUE=1 they wait in one line.
'''
import json
import os
import socket
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SERVE = r'''
import json, sys, threading, time, types, urllib.request
from unittest import mock
for name in ["torch", "modules", "modules.layerdiffuse", "modules.layerdiffuse.diffusers_kdiffusion_sdxl",
             "modules.layerdiffuse.layerdiff3d", "modules.layerdiffuse.vae", "modules.marigold",
             "utils", "utils.inference_utils", "utils.torch_utils"]:
    sys.modules[name] = mock.MagicMock()
spaces = types.ModuleType("spaces")
spaces.GPU = lambda *a, **k: (lambda f: f)
sys.modules["spaces"] = spaces
sys.path.insert(0, sys.argv[1])
import app
port = int(sys.argv[2])
gpu = {"decompose", "decompose_lean", "decompose_hair", "refine", "inference"}
queues = {f.api_name: f.concurrency_id for f in app.demo.fns.values() if f.api_name in gpu}
for f in app.demo.fns.values():
    if f.api_name in ("decompose", "refine"):
        f.fn = (lambda n: lambda *a: (time.sleep(1), (None,) * (n - 1) + ({"gpu_ms": 0},))[1])(len(f.outputs))
app.demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
base = f"http://127.0.0.1:{port}"
info = json.load(urllib.request.urlopen(base + "/gradio_api/info"))["named_endpoints"]
def call(endpoint):
    data = [None if p["component"] in ("File", "Image") else
            p["parameter_default"] if p.get("parameter_has_default") else p.get("example_input")
            for p in info["/" + endpoint]["parameters"]]
    request = urllib.request.Request(f"{base}/gradio_api/call/{endpoint}", json.dumps({"data": data}).encode(),
                                     {"Content-Type": "application/json"})
    event_id = json.load(urllib.request.urlopen(request))["event_id"]
    assert "event: complete" in urllib.request.urlopen(f"{base}/gradio_api/call/{endpoint}/{event_id}").read().decode()
start = time.time()
threads = [threading.Thread(target=call, args=(e,)) for e in ("decompose", "refine", "decompose")]
[t.start() for t in threads]
[t.join() for t in threads]
print(json.dumps({"queues": queues, "seconds": time.time() - start}))
app.demo.close()
'''


def served(env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    environ = {k: v for k, v in os.environ.items() if k not in ("GPU_QUEUE", "GPU_AT_ONCE")}
    done = subprocess.run([sys.executable, "-c", SERVE, HERE, str(port)], env={**environ, **env},
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return next(json.loads(line) for line in done.stdout.splitlines() if line.startswith("{"))


def test_space_keeps_a_line_per_endpoint():
    run = served({})
    assert "gpu" not in run["queues"].values()
    assert len(set(run["queues"].values())) == len(run["queues"]), run
    assert run["seconds"] < 2, run


def test_one_line_for_every_gpu_endpoint():
    run = served({"GPU_QUEUE": "1", "GPU_AT_ONCE": "1"})
    assert set(run["queues"].values()) == {"gpu"} and len(run["queues"]) == 5, run
    assert run["seconds"] >= 3, run


if __name__ == "__main__":
    try:
        import gradio  # noqa: F401
    except ImportError:
        sys.exit("gradio is needed")
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
