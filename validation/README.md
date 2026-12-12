# Validation

Tools that check GenAI decoder exports against their PyTorch checkpoints. This environment also runs the Maya1 and NeuTTS export scripts, `../OmniVoice/export_omnivoice_core.py` and `../NeuCodec/export_encoder_onnx.py`.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

`requirements.txt` pins onnxruntime-genai-cuda 0.20.0. The model builder in older versions computes llama3 RoPE scaling wrongly for configs that keep `original_max_position_embeddings` inside `rope_scaling`.

## Tools

| Script | Purpose |
|---|---|
| `validate_genai_llm.py` | Teacher-forced logit comparison of a GenAI export against the Hugging Face checkpoint. It covers the prefill and every single-token decode step. `--baseline-dtype fp16` or `bf16` also scores PyTorch in that dtype, so reduced-precision exports are judged against the drift that precision causes on its own. |
| `make_prompts.py` | Writes the Maya1, Orpheus and NeuTTS prompts used by the validator to `prompts/`. |
| `asr_check.py` | Whisper transcription and word error rate for WAV files, for comparing exports by intelligibility. |
| `unfuse_gate_up.py` | Splits the builder's fused MLP gate_up MatMul back into two MatMuls. Numerics are unchanged, and the split layout decodes faster on CUDA with GenAI 0.20. The Maya1 and NeuTTS export scripts call it. |

## Example

```bash
.venv/Scripts/python make_prompts.py
.venv/Scripts/python validate_genai_llm.py --hf-model maya-research/maya1 \
    --onnx-dir path/to/maya1-cuda-fp16-genai \
    --prompt-ids prompts/maya1.json --steps 256 --baseline-dtype fp16
```

A correct fp32 export matches fp32 PyTorch to a mean KL around 1e-6 and 100% top-1 agreement. A correct fp16 export stays within about 2x of the PyTorch fp16 baseline.
