"""Save PyTorch decoder outputs for lengths around each decoder boundary."""
import sys

import numpy as np
import torch
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

model = Qwen3TTSTokenizerV2Model.from_pretrained(sys.argv[1], dtype=torch.float32, attn_implementation="eager").eval()
generator = torch.Generator().manual_seed(7)
saved = {}
cases = [(1, f) for f in (1, 2, 7, 24, 25, 26, 71, 72, 73, 100, 299, 300, 301, 600)] + [(3, 40)]
with torch.no_grad():
    for batch, frames in cases:
        codes = torch.randint(0, 2048, (batch, frames, 16), generator=generator, dtype=torch.long)
        saved[f"codes_{batch}_{frames}"] = codes.numpy()
        saved[f"wav_{batch}_{frames}"] = model.decoder(codes.transpose(1, 2)).numpy()
np.savez(sys.argv[2], **saved)
print(f"saved {len(cases)} cases")
