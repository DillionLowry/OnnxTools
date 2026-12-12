# NeuTTS Air

`export_neutts_to_genai.py` exports [neuphonic/neutts-air](https://huggingface.co/neuphonic/neutts-air) (Qwen2 backbone) to an ONNX Runtime GenAI model folder. The checkpoint is gated, so accept its terms and log in, or pass a local download with `--model-path`.

Set up the environment in [../validation](../validation), then build the released variants:

```bash
python export_neutts_to_genai.py --output-dir neutts-onnx-fp32-genai
python export_neutts_to_genai.py --output-dir neutts-onnx-bf16-genai --precision bf16
```

The script works around two GenAI 0.20 builder bugs (a crash on `"rope_scaling": null` and the packed Attention path for fp32 CUDA), splits the fused MLP gate_up MatMul, adds `<|SPEECH_GENERATION_END|>` to `eos_token_id` and sets the reference sampling defaults. fp16 is not supported because PyTorch itself overflows to NaN in fp16. bf16 needs CUDA.


| File | Purpose |
|---|---|
| `encode_reference.py` | Encodes a reference clip into NeuCodec codes with the PyTorch `neucodec` package |
| `samples/` | `dave` and `jo` references from [neuphonic/neutts-air](https://github.com/neuphonic/neutts-air) (Apache 2.0), converted from its `.pt` files, with transcripts |

Check the export against PyTorch with `../validation/validate_genai_llm.py` and the prompt from `../validation/make_prompts.py`.
