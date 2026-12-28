"""Writes golden.safetensors, the reference values for kokoro_test.go.

usage: generate.py MODEL_DIR

It needs PyTorch, transformers, safetensors, loguru, and the kokoro package
(https://github.com/hexgrad/kokoro) on the Python path.  MODEL_DIR is a
download of hexgrad/Kokoro-82M.

It changes the reference implementation in two ways, to make it comparable:

  - The noise is noise() below, rather than random.
  - The phases of the source's sines are computed in float64.  They grow with
    the length of the audio, so in float32 they lose precision.
"""

import os
import sys

import numpy as np
import torch
from safetensors.numpy import save_file

from kokoro import istftnet
from kokoro.model import KModel

PHONEMES = "hˈaʊ ɑɹ jˈu tədˈA?"
SAMPLE = 2000  # values of each large tensor


def noise(x):
    i = torch.arange(x.numel(), dtype=torch.int64)
    return ((i * 7919 % 2003).double() / 1001.5 - 1).float().reshape(x.shape)


torch.randn_like = noise
f02sine = istftnet.SineGen._f02sine
istftnet.SineGen._f02sine = lambda self, f0: f02sine(self, f0.double()).float()

model_dir = sys.argv[1]
model = KModel(
    repo_id="hexgrad/Kokoro-82M",
    config=os.path.join(model_dir, "config.json"),
    model=os.path.join(model_dir, "kokoro-v1_0.pth"),
).eval()
voice = torch.load(os.path.join(model_dir, "voices/af_heart.pt"), weights_only=True)
style = voice[len(PHONEMES) - 1]

out = {}


def keep(name, transpose=False, before=False):
    def hook(module, args, output):
        x = args[0] if before else output
        if isinstance(x, tuple):
            x = x[0]
        x = x[0]  # the batch
        out[name] = (x.T if transpose else x).contiguous().numpy()

    return hook


predictor, decoder = model.predictor, model.decoder
predictor.text_encoder.register_forward_hook(keep("d"))
predictor.duration_proj.register_forward_hook(keep("durations"))
model.text_encoder.register_forward_hook(keep("text", True))
predictor.F0_proj.register_forward_hook(keep("f0", True))
predictor.N_proj.register_forward_hook(keep("energy", True))
decoder.decode[3].register_forward_hook(keep("x", True))
decoder.generator.m_source.register_forward_hook(keep("source"))
decoder.generator.noise_convs[0].register_forward_hook(keep("har", True, True))
decoder.generator.conv_post.register_forward_hook(keep("spec", True))

result = model(PHONEMES, style, return_output=True)
out["audio"] = result.audio.numpy()
# As complex numbers, since the phase of a tiny one can be anything.
mag, phase = np.split(out["har"].astype(np.float64), 2, axis=1)
out["har"] = np.concatenate([mag * np.cos(phase), mag * np.sin(phase)], axis=1).astype(np.float32)
print("frames", result.pred_dur.sum().item(), "samples", result.audio.numel())

# The format of github.com/ahmedtd/ml/toolbox/golden.
rng = np.random.default_rng(0)
tensors = {"style": style.numpy()}
for name, x in out.items():
    print(name, x.shape, np.abs(x).max())
    if x.size <= SAMPLE:
        tensors[name] = np.ascontiguousarray(x)
        continue
    flat = x.reshape(-1)
    largest = np.argsort(-np.abs(flat))[: SAMPLE // 4]
    index = np.union1d(largest, rng.choice(x.size, SAMPLE - len(largest), replace=False))
    tensors[name + ".sample"] = flat[index]
    tensors[name + ".index"] = index.astype(np.int32)
    tensors[name + ".shape"] = np.array(x.shape, dtype=np.int32)
save_file(tensors, os.path.join(os.path.dirname(__file__), "golden.safetensors"), {"phonemes": PHONEMES})
