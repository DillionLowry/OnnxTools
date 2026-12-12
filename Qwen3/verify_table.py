"""Prints a markdown table of native_verify.py and batch_verify.py results from export logs.

export_all.sh writes native_{model}_{variant}.log and batch_{model}_{variant}.log for each variant.
For each model and variant the table holds the lowest talker first-code agreement and logits
cosine over all cases, the code predictor's greedy and sampled agreement with PyTorch, and whether
the batched checks passed.
Usage: verify_table.py LOG_FOLDER
"""
import argparse
import re
from pathlib import Path

MODELS = ["0.6B-Base", "0.6B-CustomVoice", "1.7B-Base", "1.7B-CustomVoice", "1.7B-VoiceDesign"]
VARIANTS = ["cuda_fp16", "cpu_fp32", "cpu_int8"]

TALKER = re.compile(r"^talker .*first code ([0-9.]+), logits cos min ([0-9.]+)", re.M)
PREDICTOR = re.compile(r"greedy codes vs PyTorch ([0-9.]+) .*sampled codes PyTorch would also pick ([0-9.]+)")


def percent(value):
    text = f"{100 * value:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def row(folder, model, variant):
    native = folder / f"native_{model}_{variant}.log"
    batch = folder / f"batch_{model}_{variant}.log"
    if not native.exists():
        return None
    text = native.read_text(encoding="utf-8", errors="replace")
    talker = TALKER.findall(text)
    predictor = PREDICTOR.search(text)
    if not talker or predictor is None:
        return f"| {model} | `{variant}` | incomplete log | | | | |"
    first = min(float(code) for code, _ in talker)
    cosine = min(float(cos) for _, cos in talker)
    batched = "not run"
    if batch.exists():
        lines = batch.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        batched = lines[-1] if lines else "empty log"
    return (f"| {model.replace('-', ' ')} | `{variant}` | {percent(first)} | {cosine:.5f} | "
            f"{percent(float(predictor.group(1)))} | {percent(float(predictor.group(2)))} | {batched} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    print("| Model | Variant | Talker first code | Talker logits cosine | Predictor greedy codes | "
          "Predictor sampled codes | Batched rows |")
    print("|---|---|---|---|---|---|---|")
    for model in MODELS:
        for variant in VARIANTS:
            line = row(args.logs, model, variant)
            if line:
                print(line)


if __name__ == "__main__":
    main()
