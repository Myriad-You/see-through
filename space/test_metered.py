'''
The receipt every endpoint answers last: python test_metered.py
With gradio installed it also serves two endpoints and reads their answers over HTTP.
'''
import json
import os.path as osp
import pickle
import socket
import sys
import time
import urllib.request

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import metered


def slept(ms):
    time.sleep(ms / 1000)
    return 'psd', 'gallery', None


def test_held_gpu_times_the_call():
    held = metered.held_gpu(slept)(50)
    assert held.answer == ('psd', 'gallery', None)
    assert 50 <= held.gpu_ms < 1000, held.gpu_ms


def test_held_answer_survives_pickling():
    held = pickle.loads(pickle.dumps(metered.Held({'ok': True}, 7)))
    assert (held.answer, held.gpu_ms) == ({'ok': True}, 7)


def test_receipt_follows_every_output():
    gpu = metered.answer(metered.held_gpu(slept), 3)(20)
    assert gpu[:3] == ('psd', 'gallery', None)
    assert set(gpu[3]) == {'gpu_ms'} and gpu[3]['gpu_ms'] >= 20


def test_cpu_endpoint_holds_no_gpu():
    one = metered.answer(lambda: {'ok': True, 'faults': []}, 1)()
    assert one == ({'ok': True, 'faults': []}, {'gpu_ms': 0})
    # A single output that is itself a pair stays one value.
    pair = metered.answer(lambda: ('a', 'b'), 1)()
    assert pair == (('a', 'b'), {'gpu_ms': 0})


def test_wrong_number_of_values_is_refused():
    try:
        metered.answer(lambda: ('a', 'b'), 3)()
    except ValueError as error:
        assert '2 values for 3 outputs' in str(error)
    else:
        raise AssertionError('a short answer passed')


def test_wrapped_endpoint_keeps_its_signature():
    import inspect

    def decompose(image, canvas: str = '1088x1664', seed: int = 42):
        return 'psd'

    wrapped = metered.answer(metered.held_gpu(decompose), 1)
    assert wrapped.__name__ == 'decompose'
    assert list(inspect.signature(wrapped).parameters) == ['image', 'canvas', 'seed']


def answer_over_http(base, endpoint, data):
    request = urllib.request.Request(
        f'{base}/gradio_api/call/{endpoint}', json.dumps({'data': data}).encode(),
        {'Content-Type': 'application/json'})
    event_id = json.load(urllib.request.urlopen(request))['event_id']
    stream = urllib.request.urlopen(f'{base}/gradio_api/call/{endpoint}/{event_id}').read().decode()
    event = None
    for line in stream.splitlines():
        if line.startswith('event:'):
            event = line[6:].strip()
        elif line.startswith('data:') and event == 'complete':
            return json.loads(line[5:])
    raise AssertionError(stream)


def test_served_answers_end_with_the_receipt():
    try:
        import gradio as gr
    except ImportError:
        print('gradio not installed: served answers not checked')
        return

    def judge(side):
        return {'fringe': 1.0, 'side': side}

    with gr.Blocks() as demo:
        receipt = gr.JSON(visible=False)
        side, judged, psd, gallery, depth = gr.Textbox(), gr.JSON(), gr.Textbox(), gr.Textbox(), gr.Textbox()
        button = gr.Button()
        metered.click(button, fn=judge, inputs=[side], outputs=[judged], receipt=receipt, api_name='judge_turn')
        metered.click(button, fn=metered.held_gpu(lambda ms: slept(int(ms))), inputs=[side],
                      outputs=[psd, gallery, depth], receipt=receipt, api_name='decompose')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    demo.launch(server_name='127.0.0.1', server_port=port, prevent_thread_lock=True, quiet=True)
    try:
        base = f'http://127.0.0.1:{port}'
        info = json.load(urllib.request.urlopen(f'{base}/gradio_api/info'))
        assert {'/judge_turn', '/decompose'} <= set(info['named_endpoints'])
        assert len(info['named_endpoints']['/decompose']['returns']) == 4
        judged = answer_over_http(base, 'judge_turn', ['plus'])
        assert judged == [{'fringe': 1.0, 'side': 'plus'}, {'gpu_ms': 0}], judged
        decomposed = answer_over_http(base, 'decompose', ['30'])
        assert decomposed[:2] == ['psd', 'gallery'] and decomposed[3]['gpu_ms'] >= 30, decomposed
    finally:
        demo.close()


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
