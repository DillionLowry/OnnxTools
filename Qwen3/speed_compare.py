"""Compare generation speed of the qwen_tts PyTorch model with the NeuralCodecs ONNX exports.

  python speed_compare.py pytorch --model path/to/Qwen3-TTS-0.6B-Base --device cuda --dtype bf16 \
      --ref-audio ref.wav --ref-text ref.txt
  python speed_compare.py report

`pytorch` times generate calls of the original model and writes one WAV per run and
pytorch_{model}_{device}_{dtype}.json. The C# test Qwen3SpeedComparisonTests writes
onnx_{model}_{variant}.json and its WAVs to the same folder. `report` prints a table of both.

Both sides use the same texts, the model's generate_config.json sampling defaults, English, and
for Base models an in-context voice clone built once before timing. A run is timed from text to
decoded audio. The first generation after loading is a warmup and is not recorded. The folder is
%TEMP%/qwen3_speed unless --output or NEURALCODECS_QWEN3_SPEED_DIR sets it.
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# Keep in sync with Qwen3SpeedComparisonTests.cs.
TEXTS = [
    "The weather is lovely today, so we are going for a long walk in the park.",
    "Every morning the baker opens the shop at six, and by seven the line of customers reaches the "
    "corner. Most of them buy bread, but the cinnamon rolls sell out first.",
]
INSTRUCT = "A calm, warm adult voice speaking clearly at a moderate pace."
LANGUAGE = "English"
SEED = 42
FRAME_SECONDS = 1920 / 24000


def default_output():
    return Path(os.environ.get("NEURALCODECS_QWEN3_SPEED_DIR") or Path(tempfile.gettempdir()) / "qwen3_speed")


def model_name(path):
    """Qwen3-TTS-12Hz-0.6B-Base from a checkpoint folder or its config."""
    config = json.loads((Path(path) / "config.json").read_text())
    size = "1.7B" if config["talker_config"]["hidden_size"] > 1024 else "0.6B"
    kind = {"base": "Base", "custom_voice": "CustomVoice", "voice_design": "VoiceDesign"}[config["tts_model_type"]]
    return f"{size}-{kind}"


def run_pytorch(args):
    from qwen_tts import Qwen3TTSModel

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    device = "cuda:0" if args.device == "cuda" else "cpu"
    if args.device == "cpu" and args.dtype != "fp32":
        raise SystemExit("Use --dtype fp32 on CPU")
    name = model_name(args.model)
    tts = Qwen3TTSModel.from_pretrained(args.model, dtype=dtype, device_map=device, attn_implementation="sdpa")
    kind = tts.model.tts_model_type

    frames = {}
    original = tts.model.generate

    def generate(*a, **kw):
        result = original(*a, **kw)
        frames["count"] = int(result[0][0].shape[0])
        return result

    tts.model.generate = generate

    if kind == "base":
        if not (args.ref_audio and args.ref_text):
            raise SystemExit("Base models need --ref-audio and --ref-text")
        prompt = tts.create_voice_clone_prompt(
            ref_audio=args.ref_audio, ref_text=Path(args.ref_text).read_text(encoding="utf-8").strip())
        speak = lambda text: tts.generate_voice_clone(text, LANGUAGE, voice_clone_prompt=prompt)
    elif kind == "custom_voice":
        speaker = sorted(tts.model.get_supported_speakers())[0]
        speak = lambda text: tts.generate_custom_voice(text, speaker=speaker, language=LANGUAGE)
    else:
        speak = lambda text: tts.generate_voice_design(text, language=LANGUAGE, instruct=INSTRUCT)

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    label = f"pytorch_{name}_{args.device}_{args.dtype}"
    torch.manual_seed(SEED)
    speak(TEXTS[0])
    synchronize()

    runs = []
    for index, text in enumerate(TEXTS):
        for run in range(args.runs):
            torch.manual_seed(SEED + run)
            synchronize()
            start = time.perf_counter()
            wavs, rate = speak(text)
            synchronize()
            seconds = time.perf_counter() - start
            wav = output / f"{label}_text{index}_run{run}.wav"
            sf.write(wav, np.asarray(wavs[0], dtype=np.float32), rate)
            runs.append(record(index, run, frames["count"], seconds, wav))
            print(f"{label} text{index} run{run}: {runs[-1]['ms_per_frame']:.1f} ms/frame, {frames['count']} frames")

    write_result(output / f"{label}.json", {
        "engine": "pytorch", "model": name, "variant": f"{args.device}_{args.dtype}",
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "threads": torch.get_num_threads(), "runs": runs})


def record(text, run, frames, seconds, wav):
    return {"text": text, "run": run, "frames": frames, "seconds": seconds,
            "ms_per_frame": 1000 * seconds / max(frames, 1),
            "real_time_factor": seconds / max(frames * FRAME_SECONDS, 1e-9), "wav": str(wav)}


def write_result(path, result):
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")


def report(args):
    results = [json.loads(p.read_text()) for p in sorted(Path(args.output).glob("*.json"))]
    if not results:
        raise SystemExit(f"No results in {args.output}")
    print(f"Results in {args.output}. Time per frame from text to audio, mean over runs. A frame is 80 ms of audio.\n")
    print("| Model | Engine | Variant | Device | ms per frame | Real-time factor | Frames per run |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: (r["model"], r["engine"] != "onnx", r["variant"])):
        runs = r["runs"]
        frames, seconds = sum(x["frames"] for x in runs), sum(x["seconds"] for x in runs)
        print(f"| {r['model']} | {r['engine']} | {r['variant']} | {r['device']} | {1000 * seconds / frames:.1f} | "
              f"{seconds / (frames * FRAME_SECONDS):.3f} | {', '.join(str(x['frames']) for x in runs)} |")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    pytorch = commands.add_parser("pytorch", help="time the qwen_tts PyTorch model")
    pytorch.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    pytorch.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    pytorch.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    pytorch.add_argument("--runs", type=int, default=2, help="timed runs per text")
    pytorch.add_argument("--ref-audio", help="reference speech for Base models")
    pytorch.add_argument("--ref-text", help="file with the reference transcript for Base models")
    pytorch.add_argument("--output", default=default_output())
    summary = commands.add_parser("report", help="print a table of all results in the folder")
    summary.add_argument("--output", default=default_output())
    args = parser.parse_args()
    run_pytorch(args) if args.command == "pytorch" else report(args)


if __name__ == "__main__":
    main()
