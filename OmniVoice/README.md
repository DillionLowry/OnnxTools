# OmniVoice

Scripts for the [NeuralCodecs/OmniVoice-ONNX](https://huggingface.co/NeuralCodecs/OmniVoice-ONNX) model repository that `OmniVoiceTts` in NeuralCodecs loads.

| Script | Output | Environment |
|---|---|---|
| `export_omnivoice_core.py` | `omnivoice_core.onnx`, and with `--dtype fp16` the fp16 core (CUDA) | [../validation](../validation) (transformers 4.57.3, CUDA torch for fp16) |
| `export_higgs_audio_tokenizer.py` | `audio_tokenizer/` with the four Higgs Audio v2 tokenizer graphs | `requirements-higgs.txt` (transformers 5) |

The core is exported from the `k2-fsa/OmniVoice` weights without the checkpoint's Python code. It uses full bidirectional attention with a 4D block mask, which a GroupQueryAttention export from the GenAI model builder cannot express. The Higgs graphs have the same names and I/O as the `audio_tokenizer` folder of `onnx-community/OmniVoice-Onnx`.

```bash
python export_omnivoice_core.py --checkpoint path/to/OmniVoice --output OmniVoice-ONNX
python export_omnivoice_core.py --checkpoint path/to/OmniVoice --output OmniVoice-ONNX/fp16 --dtype fp16
python export_higgs_audio_tokenizer.py --checkpoint path/to/OmniVoice/audio_tokenizer \
    --audio speech.wav --output OmniVoice-ONNX/audio_tokenizer
```

Both scripts verify their graphs against PyTorch after export. `--verify-only` checks an existing folder, for example the onnx-community graphs.

The model repository also holds copies of both export scripts, `tokenizer.json` from `k2-fsa/OmniVoice`, and `audio_tokenizer/LICENSE` and `audio_tokenizer/LLAMA3_LICENSE`, which the Higgs license requires.

The OmniVoice weights are CC-BY-NC. The Higgs tokenizer is under the Boson Higgs Audio 2 Community License.
