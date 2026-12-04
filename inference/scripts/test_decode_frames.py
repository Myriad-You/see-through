'''
The pipeline's decoding of some frames only gives those frames exactly as
decoding them all does: python test_decode_frames.py (torch, diffusers; on
the CPU, randomly initialised models, no weights).
'''
import os.path as osp
import sys
import types

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), 'common'))

import numpy as np
import torch
from diffusers import AutoencoderKL

from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline
from modules.layerdiffuse.vae import TransparentVAE


def pipeline():
    '''Just what decode_latents uses: a small SD VAE (8x down, as SDXL's) and the transparent decoder.'''
    torch.manual_seed(0)
    vae = AutoencoderKL(
        down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
        block_out_channels=(8, 8, 8, 8), norm_num_groups=8, latent_channels=4).eval()
    trans_vae = TransparentVAE().eval()
    return types.SimpleNamespace(vae=vae, trans_vae=trans_vae)


def test_some_frames_as_all():
    pipe = pipeline()
    torch.manual_seed(1)
    latents = torch.randn(5, 4, 16, 16)
    alpha = torch.rand(128, 128, 1)
    decode = KDiffusionStableDiffusionXLPipeline.decode_latents
    every = decode(pipe, latents, alpha).images
    some = decode(pipe, latents, alpha, [1, 3]).images
    assert [s is None for s in some] == [True, False, True, False, True]
    for i in (1, 3):
        assert some[i].dtype == np.uint8 and some[i].shape == (128, 128, 4)
        assert np.array_equal(some[i], every[i]), i
    # Not a decoder that ignores its input.
    assert not np.array_equal(every[1], every[3])


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for test in tests:
        test()
        print('ok', test.__name__)
