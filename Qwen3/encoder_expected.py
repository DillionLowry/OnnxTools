"""Save reference codes from the unmodified PyTorch encoder for real audio at boundary lengths."""
import sys

import numpy as np
import soundfile as sf
import torch
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

SR = 24000
model = Qwen3TTSTokenizerV2Model.from_pretrained(sys.argv[1], dtype=torch.float32, attn_implementation="eager").eval()
wav, sr = sf.read(sys.argv[2], dtype="float32", always_2d=True)
wav = wav.mean(axis=1)
if sr != SR:
    n = int(round(len(wav) * SR / sr))
    wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)

saved = {"wav": wav}
lengths = [1, 1000, 1919, 1920, 1921, 3840, 24000, 24001, 48000, 100000, 240000, min(len(wav), 440000)]
with torch.no_grad():
    for length in lengths:
        audio = torch.from_numpy(wav[:length])[None]
        output = model.encode(audio, padding_mask=torch.ones_like(audio, dtype=torch.long), return_dict=True)
        saved[f"codes_{length}"] = output.audio_codes[0].numpy()
np.savez(sys.argv[3], **saved)
print("saved", [(k, saved[k].shape) for k in saved if k != "wav"])
