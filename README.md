# OnnxTools

Scripts that export speech models to ONNX, and verify the exports against the PyTorch originals. They produce the custom exports that [NeuralCodecs](https://github.com/DillionLowry/NeuralCodecs) runs. Models that NeuralCodecs uses from existing ONNX repos are not covered here.

| Folder | Model | Output |
|---|---|---|
| [Maya1](Maya1) | maya-research/maya1 | ONNX Runtime GenAI model (fp16 CUDA) |
| [NeuTTS](NeuTTS) | neuphonic/neutts-air | ONNX Runtime GenAI model (fp32 and bf16 CUDA) |
| [OmniVoice](OmniVoice) | k2-fsa/OmniVoice | Bidirectional core (fp32 and fp16) and Higgs Audio v2 tokenizer graphs |
| [NeuCodec](NeuCodec) | neuphonic/neucodec | Complete encoder graph |
| [Qwen3](Qwen3) | Qwen3-TTS 12.5 Hz (0.6B and 1.7B, Base, CustomVoice, VoiceDesign) | Talker, code predictor, embedding and codec graphs in `cuda_fp16`, `cpu_fp32` and `cpu_int8` |
| [NeMo](NeMo) | NVIDIA NeMo Nano codecs (22 kHz, 0.6, 1.78 and 1.89 kbps) | Encoder and decoder graphs with config files |
| [validation](validation) | | Logit comparison of GenAI exports against PyTorch, Whisper intelligibility checks |

Each model folder has a README with the environment, the commands and the checks the scripts run.

## Environments

The scripts need different library versions, so each group has its own environment:

- [validation/requirements.txt](validation/requirements.txt): onnxruntime-genai 0.20, transformers 4.57.3 and CUDA torch. Used by Maya1, NeuTTS, the OmniVoice core and the NeuCodec encoder.
- [OmniVoice/requirements-higgs.txt](OmniVoice/requirements-higgs.txt): transformers 5 for the Higgs tokenizer export.
- [Qwen3/requirements.txt](Qwen3/requirements.txt): `qwen-tts` 0.1.1 with transformers 4.57.3.
- NeMo: `nemo_toolkit[all]`, `onnx` and `onnxruntime`.

## Licenses

The scripts are Apache 2.0. The exported models keep the license of their source weights, which differ per model. The model repositories state them.
