"""Move NeuralCodecs Qwen3-TTS exports to a single config.json.

Older export variants hold their graph settings in qwen3_tts_config.json or qwen3_tts_onnx.json,
and the PyTorch checkpoint's config.json next to it or only in the checkpoint folder. For each
variant folder under the given roots this script writes config.json with the export settings and
the model settings the C# model reads (see qwen3_config.py), then deletes qwen3_tts_config.json
and qwen3_tts_onnx.json. The PyTorch config.json is replaced. A variant config.json of an older
layout is rewritten without its graph lists, "format" and "format_version"
(qwen3_config.normalize). A variant folder holds talker.onnx.

The model settings come from the folder's own PyTorch config.json. A folder without one also
needs vocab.json, merges.txt and tokenizer_config.json, which are copied from the matching
checkpoint under --checkpoints. A checkpoint matches when its config.json has the export's
tts_model_type and tts_model_size. Of several matches, the one whose folder name is the export's
source checkpoint is used. Otherwise all matches must have the same files. Weights are not
needed, so a checkpoint folder without model.safetensors works.

A variant is skipped when qwen3_tts_config.json and qwen3_tts_onnx.json differ, or when an
existing tokenizer file differs from the checkpoint's.

    python migrate_config.py old_exports new_exports
    python migrate_config.py path/to/exports --checkpoints path/to/checkpoints --dry-run
"""
import argparse
import filecmp
import json
import shutil
import sys
from pathlib import Path

import qwen3_config

OLD_NAMES = ("qwen3_tts_config.json", "qwen3_tts_onnx.json")
TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_variant_config(folder):
    path = folder / qwen3_config.CONFIG_NAME
    return qwen3_config.is_variant_folder(folder) and path.is_file() and qwen3_config.is_variant_config(read_json(path))


def find_variants(root):
    """Variant folders holding an old graph config or a variant config.json: the root itself, or
    folders up to two levels below it."""
    candidates = [root, *root.glob("*"), *root.glob("*/*")]
    return sorted(folder for folder in candidates
                  if any((folder / name).is_file() for name in OLD_NAMES) or has_variant_config(folder))


def find_checkpoints(roots):
    """Maps (tts_model_type, tts_model_size) to checkpoint folders that hold config.json and the tokenizer."""
    checkpoints = {}
    for root in roots:
        for folder in sorted({root, *root.glob("*")}):
            if not all((folder / name).is_file() for name in ("config.json", *TOKENIZER_FILES)):
                continue
            config = read_json(folder / "config.json")
            if qwen3_config.is_variant_config(config):
                continue
            key = (config.get("tts_model_type"), config.get("tts_model_size"))
            checkpoints.setdefault(key, []).append(folder)
    return checkpoints


def pick_checkpoint(folders, key, name):
    """Returns the match named like the export's source checkpoint, or else one folder after
    checking that every match has the same files."""
    if not folders:
        raise ValueError(f"no checkpoint with tts_model_type {key[0]} and tts_model_size {key[1]}")
    named = [folder for folder in folders if folder.name == name]
    if len(named) == 1:
        return named[0]
    first = folders[0]
    for other in folders[1:]:
        differing = [file for file in ("config.json", *TOKENIZER_FILES)
                     if not filecmp.cmp(first / file, other / file, shallow=False)]
        if differing:
            raise ValueError(f"{first} and {other} both match but differ in {', '.join(differing)}")
    return first


def graph_settings(variant):
    """The settings of the old graph config files, which must agree when both exist."""
    present = [variant / name for name in OLD_NAMES if (variant / name).is_file()]
    settings = [read_json(path) for path in present]
    if any(other != settings[0] for other in settings[1:]):
        raise ValueError(f"{' and '.join(path.name for path in present)} differ")
    return settings[0], present


def plan(variant, checkpoints):
    """Returns (config or None, copies, deletions) for one variant, or raises ValueError on a conflict.
    A None config means config.json is already up to date."""
    config_path = variant / qwen3_config.CONFIG_NAME
    existing = read_json(config_path) if config_path.is_file() else None

    if existing is not None and qwen3_config.is_variant_config(existing):
        compact = qwen3_config.normalize(existing)
        if not any((variant / name).is_file() for name in OLD_NAMES):
            return (compact if compact != existing else None), [], []
        # An earlier run wrote config.json and stopped before deleting the old files.
        graphs, old_files = graph_settings(variant)
        expected = qwen3_config.combine(graphs, compact)
        stale = {key for key in expected.keys() | compact.keys() if expected.get(key) != compact.get(key)}
        if stale:
            raise ValueError(f"config.json is a variant config that differs in {', '.join(sorted(stale))}")
        return (compact if compact != existing else None), [], old_files

    graphs, old_files = graph_settings(variant)

    copies = []
    if existing is not None and all((variant / name).is_file() for name in TOKENIZER_FILES):
        checkpoint_config = existing
    else:
        source = graphs.get("source", {})
        key = (source.get("tts_model_type"), source.get("tts_model_size"))
        if None in key:
            raise ValueError("the graph config names no tts_model_type and tts_model_size")
        checkpoint = pick_checkpoint(checkpoints.get(key, []), key, source.get("checkpoint"))
        checkpoint_config = existing or read_json(checkpoint / "config.json")
        for name in TOKENIZER_FILES:
            target = variant / name
            if not target.exists():
                copies.append((checkpoint / name, target))
            elif not filecmp.cmp(checkpoint / name, target, shallow=False):
                raise ValueError(f"{target} differs from {checkpoint / name}")
    return qwen3_config.combine(graphs, checkpoint_config), copies, old_files


def write_atomic(target, write):
    """Writes through a temporary name so an interrupted run leaves no partial file."""
    temp = target.with_name(target.name + ".tmp")
    write(temp)
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", nargs="+", type=Path, help="export variant folders or folders above them")
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[],
                        help="checkpoint folders, or folders holding them, for variants without config.json")
    parser.add_argument("--dry-run", action="store_true", help="list the changes without writing")
    args = parser.parse_args()

    checkpoints = find_checkpoints(args.checkpoints)
    variants = [variant for root in args.exports for variant in find_variants(root)]
    if not variants:
        raise SystemExit(f"No folder with {' or '.join(OLD_NAMES)} found under {', '.join(map(str, args.exports))}")

    failures = 0
    for variant in variants:
        try:
            config, copies, deletions = plan(variant, checkpoints)
        except ValueError as error:
            print(f"SKIP {variant}: {error}")
            failures += 1
            continue
        changes = ([f"write {qwen3_config.CONFIG_NAME}"] if config is not None else []) + \
            [f"copy {target.name}" for _, target in copies] + [f"delete {path.name}" for path in deletions]
        if not args.dry_run:
            for source_file, target in copies:
                write_atomic(target, lambda temp, source_file=source_file: shutil.copyfile(source_file, temp))
            if config is not None:
                text = json.dumps(config, indent=2, ensure_ascii=False)
                write_atomic(variant / qwen3_config.CONFIG_NAME, lambda temp: temp.write_text(text, encoding="utf-8"))
                if read_json(variant / qwen3_config.CONFIG_NAME) != config:
                    raise SystemExit(f"{variant / qwen3_config.CONFIG_NAME} did not read back as written")
            for path in deletions:
                path.unlink()
        print(f"{variant}: {('would ' if args.dry_run and changes else '') + (', '.join(changes) or 'up to date')}")

    print(f"{len(variants) - failures} of {len(variants)} variants done")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
