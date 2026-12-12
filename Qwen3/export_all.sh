#!/bin/bash
# Exports and verifies Qwen3-TTS NeuralCodecs exports (format version 2): every model in MODELS, in
# the variants cuda_fp16, cpu_fp32 and cpu_int8. Existing variant folders are verified again but
# not exported again.
#
# Usage: export_all.sh CHECKPOINTS OUTPUT CALIBRATION
#   CHECKPOINTS  folder with one PyTorch checkpoint per model, named Qwen3-TTS-{model}
#   OUTPUT       export root. Variants go to OUTPUT/Qwen3-TTS-12Hz-{model}-ONNX/{variant}
#   CALIBRATION  folder with peaks/{model}.json from talker_peaks.py and expected/{model}.npz
#                from talker_expected.py
# Environment:
#   MODELS                    models to export (default: all five)
#   QWEN3_CHECKPOINT_{model}  checkpoint of one model in another place, with . and - in the
#                             model name written as _, for example QWEN3_CHECKPOINT_1_7B_Base
#   PYTHON                    interpreter (default: the .venv next to this script)
# Writes logs/{export,native,batch}_{model}_{variant}.log to OUTPUT and prints one line per check.
# The codec folder (OUTPUT/codec) comes from export_decoder.py and export_encoder.py.
set -u
if [ $# -ne 3 ]; then
  sed -n '6,10p' "$0"
  exit 2
fi
CHECKPOINTS=$1
OUT=$2
CAL=$3
TOOLS=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-$TOOLS/.venv/Scripts/python.exe}
[ -x "$PY" ] || PY=$TOOLS/.venv/bin/python
MODELS=${MODELS:-"0.6B-Base 0.6B-CustomVoice 1.7B-Base 1.7B-CustomVoice 1.7B-VoiceDesign"}
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT/logs"
cd "$TOOLS" || exit 1

for model in $MODELS; do
  override=QWEN3_CHECKPOINT_$(echo "$model" | tr '.-' '__')
  ckpt=${!override:-$CHECKPOINTS/Qwen3-TTS-$model}
  dest=$OUT/Qwen3-TTS-12Hz-$model-ONNX
  for variant in cpu_fp32 cuda_fp16 cpu_int8; do
    logs=$OUT/logs
    if [ ! -d "$dest/$variant" ]; then
      extra=""
      [ "$variant" = cuda_fp16 ] && extra="--peaks $CAL/peaks/$model.json"
      if ! "$PY" export_qwen3.py --model "$ckpt" --variant $variant --output "$dest/$variant" $extra \
          > "$logs/export_${model}_$variant.log" 2>&1; then
        echo "EXPORT FAIL $model $variant"
        continue
      fi
    fi
    cpu=""
    [ "$variant" != cuda_fp16 ] && cpu="--cpu"
    "$PY" native_verify.py --model "$ckpt" --variant "$dest/$variant" --expected "$CAL/expected/$model.npz" $cpu \
      > "$logs/native_${model}_$variant.log" 2>&1
    echo "native $model $variant: $(tail -1 "$logs/native_${model}_$variant.log")"
    reference=""
    [ "$variant" = cuda_fp16 ] && reference="--reference $dest/cpu_fp32"
    "$PY" batch_verify.py --variant "$dest/$variant" --expected "$CAL/expected/$model.npz" $cpu $reference \
      > "$logs/batch_${model}_$variant.log" 2>&1
    echo "batch $model $variant: $(tail -1 "$logs/batch_${model}_$variant.log")"
  done
done
echo "ALL DONE"
