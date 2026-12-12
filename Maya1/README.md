# Maya1

`export_maya1_to_genai.py` exports [maya-research/maya1](https://huggingface.co/maya-research/maya1) to an ONNX Runtime GenAI model folder. It runs the GenAI 0.20 model builder, splits the fused MLP gate_up MatMul (about 7% faster decode on CUDA), sets search defaults and strict SkipLayerNorm in `genai_config.json`, and generates one sentence as a smoke test.

Set up the environment in [../validation](../validation), then build the released fp16 CUDA variant:

```bash
python export_maya1_to_genai.py --model-path maya-research/maya1 --output-dir maya1-cuda-fp16-genai \
    --precision fp16 --execution-provider cuda
```

Check the export against PyTorch with `../validation/validate_genai_llm.py --baseline-dtype fp16` and the prompt from `../validation/make_prompts.py`. Exports from GenAI builders older than 0.20 have wrong llama3 RoPE scaling and fail that check.

Maya1 decodes audio with the SNAC 24 kHz decoder from [onnx-community/snac_24khz-ONNX](https://huggingface.co/onnx-community/snac_24khz-ONNX).
