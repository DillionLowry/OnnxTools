"""Compare an onnxruntime-genai decoder export against its Hugging Face PyTorch checkpoint.

The PyTorch model generates a greedy continuation of the prompt. Both models are then
teacher forced on prompt plus continuation. The ONNX side runs through GenAI with the
prompt as one prefill call and each continuation token as a separate decode step, so
both the prefill and the KV-cache paths are checked.

Reported per position: max abs logit difference, cosine similarity, top-1 agreement and
top-5 overlap. The run fails when the thresholds given on the command line are not met.

Usage:
    python validate_genai_llm.py --hf-model maya-research/maya1 \
        --onnx-dir maya1-cuda-fp16-genai \
        --prompt-ids prompts/maya1.json --steps 128
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np


def load_prompt(args, tokenizer) -> list[int]:
    if args.prompt_ids:
        return [int(t) for t in json.loads(Path(args.prompt_ids).read_text(encoding="utf-8"))]
    text = Path(args.prompt_file).read_text(encoding="utf-8")
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def torch_reference(args, prompt: list[int]) -> tuple[list[int], np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.torch_dtype]
    model = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=dtype, attn_implementation="eager")
    model = model.to(args.torch_device).eval()

    ids = torch.tensor([prompt], device=args.torch_device)
    with torch.inference_mode():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.steps,
                             do_sample=False, min_new_tokens=args.steps,
                             repetition_penalty=args.repetition_penalty,
                             pad_token_id=model.config.pad_token_id or 0)
        continuation = out[0, len(prompt):].tolist()
        full = torch.tensor([prompt + continuation], device=args.torch_device)
        logits = model(full).logits[0, len(prompt) - 1:].float().cpu().numpy()

        # Same model cast to a lower precision, to show how much drift precision alone causes.
        baseline = None
        if args.baseline_dtype:
            model = model.to({"fp16": torch.float16, "bf16": torch.bfloat16}[args.baseline_dtype])
            baseline = model(full).logits[0, len(prompt) - 1:].float().cpu().numpy()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return continuation, logits, baseline


def genai_logits(args, prompt: list[int], continuation: list[int]) -> np.ndarray:
    import onnxruntime_genai as og

    config = og.Config(args.onnx_dir)
    if args.ort_provider != "follow_config":
        config.clear_providers()
        if args.ort_provider != "cpu":
            config.append_provider(args.ort_provider)
    model = og.Model(config)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(prompt) + len(continuation) + 1, do_sample=False)
    generator = og.Generator(model, params)

    rows = []
    start = time.perf_counter()
    generator.append_tokens(np.array(prompt, dtype=np.int32))
    rows.append(np.asarray(generator.get_logits(), dtype=np.float32).reshape(-1))
    for token in continuation:
        generator.append_tokens(np.array([token], dtype=np.int32))
        rows.append(np.asarray(generator.get_logits(), dtype=np.float32).reshape(-1))
    print(f"GenAI: {len(rows)} logit rows in {time.perf_counter() - start:.1f} s")
    del generator, model
    return np.stack(rows)


def compare(ref: np.ndarray, onnx: np.ndarray, prompt_len: int) -> dict:
    vocab = min(ref.shape[1], onnx.shape[1])
    if ref.shape[1] != onnx.shape[1]:
        print(f"Vocab size differs: torch {ref.shape[1]}, onnx {onnx.shape[1]}. Comparing the first {vocab}.")
    ref, onnx = ref[:, :vocab].astype(np.float64), onnx[:, :vocab].astype(np.float64)

    max_abs = np.abs(ref - onnx).max(axis=1)
    cos = (ref * onnx).sum(axis=1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(onnx, axis=1))
    top1 = ref.argmax(axis=1) == onnx.argmax(axis=1)
    top5_ref = np.argsort(-ref, axis=1)[:, :5]
    top5_onnx = np.argsort(-onnx, axis=1)[:, :5]
    top5 = np.array([len(set(a) & set(b)) / 5 for a, b in zip(top5_ref, top5_onnx)])

    # Softmax KL(ref || onnx) shows whether differences matter for sampling.
    def log_softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    lp_ref, lp_onnx = log_softmax(ref), log_softmax(onnx)
    kl = (np.exp(lp_ref) * (lp_ref - lp_onnx)).sum(axis=1)

    return {
        "prompt_tokens": prompt_len,
        "rows": int(ref.shape[0]),
        "prefill_max_abs": float(max_abs[0]),
        "prefill_cosine": float(cos[0]),
        "prefill_top1": bool(top1[0]),
        "decode_max_abs_max": float(max_abs[1:].max()) if len(max_abs) > 1 else None,
        "decode_max_abs_mean": float(max_abs[1:].mean()) if len(max_abs) > 1 else None,
        "cosine_min": float(cos.min()),
        "top1_agreement": float(top1.mean()),
        "top5_overlap": float(top5.mean()),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-model", required=True, help="Hugging Face checkpoint folder or repo id")
    p.add_argument("--onnx-dir", required=True, help="GenAI export folder (genai_config.json)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt-ids", help="JSON list of prompt token ids")
    src.add_argument("--prompt-file", help="Prompt text, tokenized without special tokens")
    p.add_argument("--steps", type=int, default=128, help="Greedy continuation tokens to teacher force")
    p.add_argument("--repetition-penalty", type=float, default=1.1,
                   help="Used only for the PyTorch greedy continuation so it does not loop")
    p.add_argument("--torch-dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--torch-device", default="cuda")
    p.add_argument("--baseline-dtype", choices=["fp16", "bf16"],
                   help="Also compare PyTorch in this dtype against the reference. Use it for fp16 or bf16 "
                        "exports: the export then passes when its drift is within 2x of that baseline.")
    p.add_argument("--ort-provider", default="follow_config", help="follow_config, cuda or cpu")
    p.add_argument("--min-top1", type=float, default=0.95)
    p.add_argument("--min-cosine", type=float, default=0.999)
    p.add_argument("--report", help="Write the metrics as JSON to this path")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    prompt = load_prompt(args, tokenizer)
    print(f"Prompt: {len(prompt)} tokens")

    continuation, ref, baseline = torch_reference(args, prompt)
    print(f"PyTorch: {len(continuation)} continuation tokens, first 16: {continuation[:16]}")
    onnx = genai_logits(args, prompt, continuation)

    metrics = compare(ref, onnx, len(prompt))
    metrics.update({"hf_model": args.hf_model, "onnx_dir": args.onnx_dir, "torch_dtype": args.torch_dtype})
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    ok = metrics["top1_agreement"] >= args.min_top1 and metrics["cosine_min"] >= args.min_cosine
    if baseline is not None:
        base = compare(ref, baseline, len(prompt))
        print(f"PyTorch {args.baseline_dtype} vs reference:")
        for k in ("prefill_max_abs", "decode_max_abs_max", "decode_max_abs_mean", "cosine_min",
                  "top1_agreement", "top5_overlap", "kl_mean", "kl_max"):
            print(f"  {k}: {base[k]}")
        within = (metrics["kl_mean"] <= 2 * base["kl_mean"]
                  and metrics["top1_agreement"] >= base["top1_agreement"] - 0.02)
        print(f"Export drift {'within' if within else 'outside'} 2x of the {args.baseline_dtype} baseline")
        ok = ok or within
        if args.report:
            metrics[f"baseline_{args.baseline_dtype}"] = base
            Path(args.report).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
