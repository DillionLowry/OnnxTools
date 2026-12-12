# NeuCodec encoder

`export_encoder_onnx.py` exports the complete NeuCodec encoder (acoustic encoder, truncated w2v-BERT 2.0 semantic model and FSQ quantizer) to one ONNX graph that `NeuCodecEncoder` in NeuralCodecs runs. Feature extraction stays outside the graph. NeuralCodecs computes it in C#.

Set up the environment in [../validation](../validation), which includes `neucodec`, then export:

```bash
hf download neuphonic/neucodec pytorch_model.bin --local-dir neucodec
hf download facebook/w2v-bert-2.0 --local-dir w2v-bert-2.0
python export_encoder_onnx.py --checkpoint neucodec/pytorch_model.bin --semantic-model w2v-bert-2.0 \
    --audio speech.wav --output neucodec-onnx-encoder/model.onnx
```

The export fails unless the codes match PyTorch at 1, 2.37, 5 and 11 seconds of the verification clip, so the clip must be at least 11 seconds long. `--verify-only` checks an existing graph.

`generate_encoder_golden.py` writes PyTorch reference inputs, features and codes for two clips, which the NeuralCodecs golden tests compare against.

The decoder is published by Neuphonic as `neuphonic/neucodec-onnx-decoder` and `neuphonic/neucodec-onnx-decoder-int8`.
