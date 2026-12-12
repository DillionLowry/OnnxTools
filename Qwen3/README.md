# Qwen3-TTS

Scripts that export Qwen3-TTS (12.5 Hz tokenizer) to the ONNX graphs that `Qwen3Tts` in [NeuralCodecs](https://github.com/DillionLowry/NeuralCodecs) runs, and verify them against the `qwen_tts` PyTorch model.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps qwen-tts==0.1.1
```

`qwen-tts` 0.1.1 needs transformers 4.57.3. It is installed without its dependencies because they include the CPU `onnxruntime`, which conflicts with `onnxruntime-gpu`. Set `PYTHONIOENCODING=utf-8` on Windows, or the PyTorch ONNX exporter can fail while printing its report. `export_all.sh` sets it and uses the `.venv` next to it unless `PYTHON` is set.

## Variants

`export_qwen3.py` writes a complete export of one model from the PyTorch checkpoint. Each model has three variants:

| Variant | Weights | Runs on |
|---|---|---|
| `cuda_fp16` | fp16 products with fp32 residual streams. Layers whose calibrated activations come within 16 times of the fp16 maximum stay fp32 | CUDA, with CUDA graphs |
| `cpu_fp32` | fp32 | CPU |
| `cpu_int8` | 8-bit `MatMulNBits` weights in the talker. The code predictor stays fp32 | CPU |

```text
Qwen3-TTS-12Hz-{0.6B|1.7B}-{Base|CustomVoice|VoiceDesign}-ONNX/{variant}/
  config.json           model settings (token ids, languages, speakers, layer sizes) and export settings
                        (max_batch, source checkpoint, device, precision)
  vocab.json, merges.txt, tokenizer_config.json   copied from the checkpoint
  talker.onnx           prefill and decode in one graph
  code_predictor.onnx   the 15 residual codes of a frame, sampled in the graph, and the next talker input
  text_embed.onnx, codec_embed.onnx, residual_embed.onnx
  speaker_encoder.onnx  Base models only. Takes a mel spectrogram
codec/vocoder.onnx, codec/codec_encoder.onnx   shared codec
```

## Export and verify

`peaks.json` comes from `talker_peaks.py` and `expected.npz` from `talker_expected.py`. Both need a reference recording and transcript for Base models.

```bash
# Export, verify and check batching for every model and variant. See the script for its environment variables.
bash export_all.sh path/to/checkpoints path/to/exports path/to/calibration
python verify_table.py path/to/exports/logs

# Or one variant at a time
python export_qwen3.py --model path/to/Qwen3-TTS-0.6B-Base --variant cuda_fp16 --peaks peaks.json \
    --output path/to/Qwen3-TTS-12Hz-0.6B-Base-ONNX/cuda_fp16
# Teacher-forced check against greedy PyTorch trajectories from talker_expected.py. Add --cpu for the CPU variants.
python native_verify.py --model path/to/Qwen3-TTS-0.6B-Base --variant path/to/Qwen3-TTS-12Hz-0.6B-Base-ONNX/cuda_fp16 --expected expected.npz
# Batched rows against single rows. For cuda_fp16, compare with the cpu_fp32 folder of the same model.
python batch_verify.py --variant path/to/Qwen3-TTS-12Hz-0.6B-Base-ONNX/cuda_fp16 --expected expected.npz \
    --reference path/to/Qwen3-TTS-12Hz-0.6B-Base-ONNX/cpu_fp32
```

`native_verify.py` checks the talker as NeuralCodecs runs it (shared KV buffers, CUDA graphs on CUDA), the in-graph sampler against a port of the C# sampler, the code predictor against fp32 PyTorch greedy decoding and sampling, and the embedding and speaker graphs. It runs with ONNX Runtime's default GEMM settings. `batch_verify.py` runs rows of different lengths and sampling settings in one batch and compares them with the same rows run alone. Without `--reference` the code predictor codes must be equal. With it, batched rows must agree with the reference export as often as single rows do, within 3 standard errors of the paired difference. It sets `ORT_CUDA_GEMM_OPTIONS=2` unless that is set already.

## Codec

The codec files are shared by all models. Create them from the PyTorch 12.5 Hz tokenizer:

```bash
mkdir codec
# Decoder: export, save PyTorch reference output, then verify
python export_decoder.py --tokenizer path/to/tokenizer --output decoder_candidate.onnx
python decoder_expected.py path/to/tokenizer decoder_expected.npz
python decoder_verify.py decoder_candidate.onnx decoder_expected.npz codec/vocoder.onnx

# Encoder: the reference step also needs a speech recording
python export_encoder.py --tokenizer path/to/tokenizer --output encoder_candidate.onnx
python encoder_expected.py path/to/tokenizer speech.wav encoder_expected.npz
python encoder_verify.py encoder_candidate.onnx encoder_expected.npz codec/codec_encoder.onnx
```

The verify scripts run on CPU and move the candidate to the final path only if every case passes. Decoder samples must be within 0.001 of PyTorch, and encoder codes must match exactly.

## Other scripts

| Script | Purpose |
|---|---|
| `qwen3_config.py` | Graph file names, KV input and output names, and the `config.json` layout shared by the other scripts |
| `migrate_config.py` | Rewrites older exports (`qwen3_tts_config.json` or `qwen3_tts_onnx.json`) to the single `config.json`. `--checkpoints` supplies model settings and tokenizer files for folders without them |
| `speed_compare.py` | `pytorch` times the `qwen_tts` model per model, device and dtype. `report` prints those timings next to the ones `Qwen3SpeedComparisonTests` in NeuralCodecs writes. Both use `%TEMP%/qwen3_speed`, or `NEURALCODECS_QWEN3_SPEED_DIR` when set |
| `batch_speed.py` | Times the talker and code predictor graphs per batch size |
| `speed_v1_v2.py` | Per-frame timing of two export variants, alternating runs |
| `genai_probe.py` | Makes a `genai_config.json` for the talker with the GenAI Model Builder and checks whether onnxruntime-genai can run it. GenAI 0.20 loads `talker.onnx` but cannot create a generator, because the talker takes embeddings and GenAI feeds token ids |
| `export_talker_fp16.py`, `export_talker_static.py`, `export_frame_fp16.py`, `decoder_layer.py` | Graph builders that `export_qwen3.py` imports. Run on their own they build graphs for onnx-community export folders, which `Qwen3Tts` no longer loads |
| `talker_verify.py`, `frame_verify.py` | Checks for those onnx-community style graphs |
