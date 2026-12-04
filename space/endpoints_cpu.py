"""
The Space's endpoints that run on the CPU alone: the fits (keyforms,
body_keys), the checks and judgements of decompositions and turned
pictures, and a standing figure's head, tiles, hair and enlarging. Each
takes the files Gradio hands it and returns what app.py's components show;
the work itself is in the scripts beside this file (the Space's layout,
space/sync.sh). Nothing here imports torch or touches the GPU pipelines.
"""
import json
import os
import sys
import tempfile
import time

import gradio as gr

_root = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def path(f):
    """A file Gradio handed over, as a path: a filepath already, or an old-style tempfile; None stays None."""
    return f if f is None or isinstance(f, str) else f.name


def check(psd):
    """
    Whether a decomposition can be keyed from (turn_keyforms.check_decomposition):
    {ok, faults, badness, face_spread}. A caller redoes a faulty one with another seed. CPU only.
    """
    import turn_keyforms

    if psd is None:
        raise gr.Error("A decomposition PSD is needed.")
    return turn_keyforms.check_decomposition(path(psd))


def check_turns(front_psd, front_png, right_png, left_png, up_png, down_png):
    """
    Whether the turned drawings can be keyed from the front one
    (turn_keyforms.check_turned_pictures): {residual: {side: px}, bad: [side]}.
    A caller draws a bad one again before decomposing it. CPU only.
    """
    import turn_keyforms

    files = [front_psd, front_png, right_png, left_png, up_png, down_png]
    if any(f is None for f in files):
        raise gr.Error("The front PSD and all five pictures are needed.")
    return turn_keyforms.check_turned_pictures(path(front_psd), dict(
        front=path(front_png), plus=path(right_png), minus=path(left_png), up=path(up_png), down=path(down_png)))


def judge_turn(front_psd, turned_psd, front_png, turned_png, side):
    """
    Whether one turned drawing keeps what a turn keeps (turn_judge.py): its
    fringe, its head's size, the body and how open the eyes are as the front
    drawing has them, measured on the decompositions and pictures. {fringe,
    head, body, eyes, faults, badness}; a caller draws a faulty one again
    before fitting. CPU only.
    """
    import turn_judge

    if any(f is None for f in (front_psd, turned_psd)) or side not in turn_judge.SIDES:
        raise gr.Error("The front and turned decompositions and the side are needed.")
    return turn_judge.judge(path(front_psd), {side: path(turned_psd)}, path(front_png),
                            {side: path(turned_png)})[side]


def keyforms(front_psd, right_psd, left_psd, up_psd, down_psd,
             front_png=None, right_png=None, left_png=None, up_png=None, down_png=None):
    """
    Keyed head turns (turn_keyforms.py): each part of the front decomposition
    fitted onto the same part of four decompositions of the head turned toward
    image right and left, raised and lowered (same canvas, body lined up).
    With the five pictures that were decomposed, accessories are matched on
    them and every key is refined until the drawn turn matches its picture.
    Returns the keys as JSON (canvas coordinates) and the front decomposition
    with what the turns uncover baked in from the turned drawings. CPU only.
    """
    import turn_keyforms

    paths = [front_psd, right_psd, left_psd, up_psd, down_psd]
    if any(p is None for p in paths):
        raise gr.Error("The front and all four turned decompositions are needed.")
    pictures = [front_png, right_png, left_png, up_png, down_png]
    if any(p is not None for p in pictures) and any(p is None for p in pictures):
        raise gr.Error("Give all five pictures, or none.")
    pictures = dict(zip(("front", "plus", "minus", "up", "down"), map(path, pictures))) if pictures[0] is not None else None
    t0 = time.time()
    try:
        front, result = turn_keyforms.turn_keyforms(
            path(front_psd),
            dict(plus=path(right_psd), minus=path(left_psd), up=path(up_psd), down=path(down_psd)),
            log=_log,
            pictures=pictures,
        )
    except ValueError as error:
        raise gr.Error(str(error))
    out_dir = tempfile.mkdtemp(prefix="seethrough_keyforms_")
    psd_path = os.path.join(out_dir, "baked.psd")
    turn_keyforms.save_psd(front, psd_path)
    json_path = os.path.join(out_dir, "keyforms.json")
    with open(json_path, "w") as f:
        json.dump(result, f)
    log(f"Keyforms done ({time.time() - t0:.1f}s)")
    return json_path, psd_path


def hair_fit(front_psd, turned_psd):
    """
    The front hair's fit onto one turned decomposition, as keyforms reports it
    under fit['front-hair'][side] (turn_keyforms.front_hair_fit): {fit: {iou,
    outline, outline95}} or {fit: null}. A turn whose fringe the image model
    redrew shows in it (its outline far further off than the opposite turn's)
    without waiting for the whole fit. CPU only, about twenty seconds.
    """
    import turn_keyforms

    if front_psd is None or turned_psd is None:
        raise gr.Error("The front and one turned decomposition are needed.")
    t0 = time.time()
    try:
        fit = turn_keyforms.front_hair_fit(path(front_psd), path(turned_psd))
    except ValueError as error:
        raise gr.Error(str(error))
    log(f"Front hair fit {fit} ({time.time() - t0:.1f}s)")
    return {"fit": fit}


def figure_head(full_psd, image):
    """
    Where a standing figure's head is, framed as a bust (figure_head.head_crop):
    {box: [x0, y0, x1, y1] in image pixels, or null when the head is big
    enough already}, and that box of the image at a bust's size, white past its
    edges, to draw turns of and decompose as a bust. CPU only.
    """
    import figure_head
    import turn_keyforms
    from PIL import Image as PILImage

    if full_psd is None or image is None:
        raise gr.Error("The figure's decomposition and its picture are needed.")
    picture = PILImage.open(path(image)).convert("RGB")
    box = figure_head.head_crop(turn_keyforms.Decomposition(path(full_psd)), (picture.height, picture.width))
    if box is None:
        return {"box": None}, None
    out = os.path.join(tempfile.mkdtemp(prefix="seethrough_figure_"), "head.png")
    figure_head.crop_image(picture, box).save(out)
    return {"box": box}, out


def figure_keys(image, figure_psd, head_keyforms, box):
    """
    A standing figure's turn keys: the keys fitted on its head framed as a bust
    (figure_head's crop, decomposed and keyed as a bust), placed on the
    figure's canvas to move the figure's own head parts (figure_head.figure_keys).
    box: "x0,y0,x1,y1" as figure_head gave it. CPU only.
    """
    import figure_head
    from PIL import Image as PILImage
    from psd_tools import PSDImage

    if any(f is None for f in (image, figure_psd, head_keyforms)) or not box:
        raise gr.Error("The picture, the figure's decomposition, the head's keys and the box are needed.")
    try:
        crop = [int(v) for v in str(box).split(",")]
    except ValueError:
        raise gr.Error("The box must look like x0,y0,x1,y1.")
    if len(crop) != 4 or crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise gr.Error("The box must look like x0,y0,x1,y1.")
    picture = PILImage.open(path(image))
    width, height = PSDImage.open(path(figure_psd)).size
    with open(path(head_keyforms)) as f:
        keys = figure_head.figure_keys(json.load(f), (height, width), crop, (picture.height, picture.width))
    json_path = os.path.join(tempfile.mkdtemp(prefix="seethrough_figure_"), "keyforms.json")
    with open(json_path, "w") as f:
        json.dump(keys, f)
    return json_path


def figure_hair(figure_psd, head_psd, keyforms):
    """
    A standing figure's decomposition with its hair taken from its head's
    (figure_head.take_hair): the head's front hair locks and back hair, baked,
    placed on the figure's canvas where the figure's own front and back hair
    were. The keys placed by figure_keys (their "figure" factor and offset)
    were fitted on the head's hair, split as the head's decomposition split
    it. Returns the figure's PSD; unchanged when the head has no locks. CPU only.
    """
    import figure_head
    from turn_keyforms import Decomposition, save_psd

    if any(f is None for f in (figure_psd, head_psd, keyforms)):
        raise gr.Error("The figure's decomposition, the head's and the placed keys are needed.")
    with open(path(keyforms)) as f:
        placed = json.load(f).get("figure")
    if not placed:
        raise gr.Error("The keys were not placed on a figure (figure_keys).")
    figure = Decomposition(path(figure_psd))
    head = Decomposition(path(head_psd))
    taken = figure_head.take_hair(figure, head, placed["factor"], placed["offset"])
    log(f"Figure hair: {taken or 'kept its own'}")
    out = os.path.join(tempfile.mkdtemp(prefix="seethrough_figure_"), "figure.psd")
    save_psd(figure, out)
    return out


def upscale(image):
    """
    A standing figure's picture enlarged to 4096 px tall by anime
    super-resolution (upscale.py), or as it is when it is near that already.
    Run in a process of its own: the network's threads are never started in
    this one, which forks for the GPU. CPU only.
    """
    import subprocess

    if image is None:
        raise gr.Error("A picture is needed.")
    out = os.path.join(tempfile.mkdtemp(prefix="seethrough_upscale_"), "upscaled.png")
    script = os.path.join(_root, "upscale.py")
    env = dict(os.environ)
    t0 = time.time()
    done = subprocess.run([sys.executable, script, path(image), out], env=env, capture_output=True, text=True, timeout=1800)
    if done.returncode != 0:
        log(done.stderr[-2000:])
        raise gr.Error("Super-resolution failed.")
    log(f"Upscale: {done.stdout.strip()} ({time.time() - t0:.1f}s)")
    return out


def body_keys(figure_psd, right_psd, left_psd, right_png, left_png, image, mode="turn"):
    """
    A standing figure's body turn keys (body_turn.py): each body part of the
    figure's decomposition fitted onto decompositions of the figure drawn
    turned toward image right and left (same canvas, feet lined up), refined
    on those two pictures, keeping only what moves opposite ways in the two,
    and placed on `image`, the picture the figure's decomposition was made of.
    Returns the keys as JSON ({canvas, keyforms, drift, knees}). mode 'weight':
    the two drawings are the figure's weight on the leg on the right of the
    picture and on the left (each leg keeps its own fit). Run in a process of
    its own (it sets the part tables turn_keyforms reads). CPU only.
    """
    import subprocess
    from PIL import Image as PILImage

    files = [figure_psd, right_psd, left_psd, right_png, left_png, image]
    if any(f is None for f in files):
        raise gr.Error("The figure's decomposition, both turned decompositions, both turned pictures and the figure's picture are needed.")
    width, height = PILImage.open(path(image)).size
    out = os.path.join(tempfile.mkdtemp(prefix="seethrough_body_"), "body_keys.json")
    script = os.path.join(_root, "body_turn.py")
    t0 = time.time()
    done = subprocess.run([sys.executable, script, path(figure_psd), path(right_psd), path(left_psd),
                           path(right_png), path(left_png), str(height), str(width), out,
                           "weight" if mode == "weight" else "turn"],
                          capture_output=True, text=True, timeout=1800)
    if done.returncode != 0:
        log(done.stderr[-2000:])
        raise gr.Error("The body turn could not be keyed.")
    log(f"Body keys: {done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ''} ({time.time() - t0:.1f}s)")
    return out


def figure_plan(whole_psd, image):
    """
    A standing figure's tiles (figure_tiles.plan): {tiles: {upper, middle,
    lower: [x0, y0, x1, y1]}} in the picture's pixels, or {tiles: null} when
    its head is big enough already; and each tile's picture to decompose (the
    upper one a bust's, also the head to key). CPU only.
    """
    import figure_tiles
    import turn_keyforms
    from PIL import Image as PILImage

    if whole_psd is None or image is None:
        raise gr.Error("The figure's decomposition and its picture are needed.")
    picture = PILImage.open(path(image)).convert("RGB")
    tiles = figure_tiles.plan(turn_keyforms.Decomposition(path(whole_psd)), (picture.height, picture.width))
    if tiles is None:
        return {"tiles": None}, None, None, None
    out_dir = tempfile.mkdtemp(prefix="seethrough_tiles_")
    files = []
    for name, crop in figure_tiles.crops(picture, tiles).items():
        crop_path = os.path.join(out_dir, f"{name}.png")
        crop.save(crop_path)
        files.append(crop_path)
    return {"tiles": tiles}, *files


def figure_stitch(image, whole_psd, upper_psd, middle_psd, lower_psd, tiles):
    """
    The figure's PSD at the picture's size, stitched from its tiles'
    decompositions on its whole one (figure_tiles.stitch). tiles: the JSON
    figure_plan gave. CPU only.
    """
    import figure_tiles
    from PIL import Image as PILImage

    files = (image, whole_psd, upper_psd, middle_psd, lower_psd)
    if any(f is None for f in files) or not tiles:
        raise gr.Error("The picture, the whole decomposition, the three tiles' and the plan are needed.")
    try:
        plan = json.loads(tiles) if isinstance(tiles, str) else tiles
        plan = plan.get("tiles", plan)
        assert all(len(plan[name]) == 4 for name in ("upper", "middle", "lower"))
    except Exception:
        raise gr.Error("The plan must be figure_plan's JSON.")
    picture = PILImage.open(path(image))
    out = os.path.join(tempfile.mkdtemp(prefix="seethrough_stitch_"), "figure.psd")
    t0 = time.time()
    figure_tiles.stitch_files(
        (picture.height, picture.width), path(whole_psd),
        dict(upper=path(upper_psd), middle=path(middle_psd), lower=path(lower_psd)), plan, out, log=_log,
        picture=__import__("numpy").asarray(picture.convert("RGB")))
    log(f"Stitch done ({time.time() - t0:.1f}s)")
    return out
