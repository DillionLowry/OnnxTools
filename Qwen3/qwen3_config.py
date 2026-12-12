"""config.json of a NeuralCodecs Qwen3-TTS ONNX variant.

The file holds the model settings the C# Qwen3TTS reads (token ids, the codec prefix tokens,
languages, speakers and the talker and code predictor sizes) and the export settings (max_batch,
source, device, precision, fp32_linear_layers, quantization_config). The model settings are taken
from the PyTorch checkpoint's config.json without the PyTorch class names, training settings and
the generic Transformers fields of the code predictor.

The graphs have fixed file names (GRAPH_FILES), so config.json does not list them. A folder is a
variant folder when it holds talker.onnx. The talker's KV cache inputs and outputs are named by
PAST_KEY_NAMES, PAST_VALUE_NAMES, PRESENT_KEY_NAMES and PRESENT_VALUE_NAMES for each of the
talker's num_hidden_layers.

Older variant configs list the graphs in a top-level "graphs" entry or in "onnx" entries of the
model sections, and have "format" and "format_version". normalize() removes those.
"""
import copy
import json
from pathlib import Path

CONFIG_NAME = "config.json"

MODEL_KEYS = ("model_type", "tokenizer_type", "tts_model_type", "tts_model_size", "assistant_token_id",
              "im_start_token_id", "im_end_token_id", "tts_bos_token_id", "tts_eos_token_id", "tts_pad_token_id",
              "max_batch", "embedding_config", "speaker_encoder_config", "talker_config")
TALKER_KEYS = ("attention_bias", "codec_bos_id", "codec_eos_token_id", "codec_think_id", "codec_nothink_id",
               "codec_pad_id", "codec_think_bos_id", "codec_think_eos_id", "codec_language_id", "spk_id",
               "spk_is_dialect", "filename", "head_dim", "hidden_act", "hidden_size", "intermediate_size",
               "max_position_embeddings", "num_attention_heads", "num_code_groups", "num_hidden_layers",
               "num_key_value_heads", "position_id_per_seconds", "rms_norm_eps", "rope_scaling", "rope_theta",
               "sliding_window", "text_hidden_size", "text_vocab_size", "use_sliding_window", "vocab_size",
               "code_predictor_config")
PREDICTOR_KEYS = ("model_type", "attention_bias", "filename", "head_dim", "hidden_act", "hidden_size", "intermediate_size",
                  "layer_types", "max_position_embeddings", "num_attention_heads", "num_code_groups",
                  "num_hidden_layers", "num_key_value_heads", "rms_norm_eps", "rope_scaling", "rope_theta",
                  "sliding_window", "use_sliding_window", "vocab_size")
EMBEDDING_KEYS = ("text_embed", "codec_embed", "residual_embed")
# Export settings that come after the model settings in the file.
LEADING_KEYS = ()
# Graph file names by graph name.
GRAPH_FILES = {
    "talker": "talker.onnx",
    "code_predictor": "code_predictor.onnx",
    "text_embed": "text_embed.onnx",
    "codec_embed": "codec_embed.onnx",
    "residual_embed": "residual_embed.onnx",
    "speaker_encoder": "speaker_encoder.onnx",
}
PAST_KEY_NAMES = "past_key_values.%d.key"
PAST_VALUE_NAMES = "past_key_values.%d.value"
PRESENT_KEY_NAMES = "present.%d.key"
PRESENT_VALUE_NAMES = "present.%d.value"
# Entries of older variant configs that the graph files or the graphs themselves now give.
OBSOLETE_KEYS = ("format", "format_version", "graphs", "onnx", "source")
SECTION_PATHS = (("talker_config",), ("talker_config", "code_predictor_config"), ("embedding_config",), ("speaker_encoder_config",))


def pick(settings, keys):
    return {key: settings[key] for key in keys if key in settings}


def model_settings(checkpoint_config):
    """The settings of a PyTorch checkpoint's config.json that the C# model reads."""
    model = pick(checkpoint_config, MODEL_KEYS)
    talker = pick(model["talker_config"], TALKER_KEYS)
    if "code_predictor_config" in talker:
        talker["code_predictor_config"] = pick(talker["code_predictor_config"], PREDICTOR_KEYS)
    model["talker_config"] = talker
    if "embedding_config" in model:
        model["embedding_config"] = pick(model["embedding_config"], EMBEDDING_KEYS)
    if "speaker_encoder_config" in model:
        model["speaker_encoder_config"] = pick(model["speaker_encoder_config"], 
                                               tuple(k for k in model["speaker_encoder_config"].keys()))
    return model


def combine(export_settings, checkpoint_config):
    """The variant's config.json from the export settings and the checkpoint's model settings."""
    model = model_settings(checkpoint_config)
    clash = sorted(set(model) & set(export_settings))
    if clash:
        raise ValueError(f"export and model settings share keys: {', '.join(clash)}")
    return normalize({**model, **export_settings})


def normalize(settings):
    """The settings without the entries of older layouts: the graph lists in "graphs" and in the
    "onnx" entries of the model sections, "format", "format_version", "source", and "onnx". Renames 
    "quantization" to "quantization_config". Adds "filename" keys to model config sections. Raises 
    ValueError when the talker's max_positions differs from its max_position_embeddings."""
    fitted = copy.deepcopy(settings)
    listed = dict(fitted.get("graphs", {}))
    for path in SECTION_PATHS:
        section = fitted
        for key in path:
            section = section.get(key) if isinstance(section, dict) else None
        if isinstance(section, dict):
            listed.update(section.pop("onnx", {}))
    # The C# model sizes the talker's rotary tables from max_position_embeddings.
    if "talker_config" in fitted:
        positions = listed.get("talker", {}).get("max_positions")
        if positions is not None and positions != fitted["talker_config"]["max_position_embeddings"]:
            raise ValueError(f"the talker graph has max_positions {positions}, talker_config has "
                             f"max_position_embeddings {fitted['talker_config']['max_position_embeddings']}")
    for key in OBSOLETE_KEYS:
        fitted.pop(key, None)
    if "quantization" in fitted:
        if "quantization_config" in fitted:
            raise ValueError("both quantization and quantization_config are present")
        fitted["quantization_config"] = fitted.pop("quantization")
    # Add filename keys to model config sections
    if "talker_config" in fitted:
        fitted["talker_config"]["filename"] = GRAPH_FILES["talker"]
        if "code_predictor_config" in fitted["talker_config"]:
            fitted["talker_config"]["code_predictor_config"]["filename"] = GRAPH_FILES["code_predictor"]
    # Create or update embedding_config with filenames
    fitted["embedding_config"] = {}
    fitted["embedding_config"]["text_embedding"] = GRAPH_FILES["text_embed"]
    fitted["embedding_config"]["codec_embedding"] = GRAPH_FILES["codec_embed"]
    fitted["embedding_config"]["residual_embedding"] = GRAPH_FILES["residual_embed"]
    if "speaker_encoder_config" in fitted:
        fitted["speaker_encoder_config"]["filename"] = GRAPH_FILES["speaker_encoder"]
    return fitted


def kv_names(layers):
    """The per-layer KV cache inputs and outputs of the talker."""
    inputs = [name % i for i in range(layers) for name in (PAST_KEY_NAMES, PAST_VALUE_NAMES)]
    outputs = [name % i for i in range(layers) for name in (PRESENT_KEY_NAMES, PRESENT_VALUE_NAMES)]
    return inputs, outputs


def is_variant_folder(folder):
    """Whether folder holds a variant's graphs."""
    return (Path(folder) / GRAPH_FILES["talker"]).is_file()


def graph_path(folder, name):
    """The path of a graph in a variant folder."""
    return Path(folder) / GRAPH_FILES[name]


def is_variant_config(settings):
    """Whether settings are a variant config.json rather than a checkpoint's. A variant config has
    a format entry in older layouts."""
    return "format" in settings


def read(folder):
    """The config.json of a variant folder. Raises ValueError when the folder is no variant folder."""
    if not is_variant_folder(folder):
        raise ValueError(f"{folder} holds no {GRAPH_FILES['talker']}")
    return json.loads((Path(folder) / CONFIG_NAME).read_text(encoding="utf-8"))

def update(config_path):
    """Update an existing config.json file by normalizing it and ensuring filenames are present."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ValueError(f"{config_path} does not exist")
    
    old = json.loads(config_path.read_text(encoding="utf-8"))
    new = normalize(old)
    
    if new == old:
        print(f"{config_path} is already up to date")
        return
    
    temp = config_path.with_name(config_path.name + ".tmp")
    try:
        temp.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        new_check = json.loads(temp.read_text(encoding="utf-8"))
        if new_check != new:
            raise ValueError(f"written config did not read back as expected")
        temp.replace(config_path)
        print(f"updated {config_path}")
    except Exception as e:
        temp.unlink(missing_ok=True)
        raise


def update_all(root_paths):
    """Update all config.json files in variant folders under the given roots."""
    if isinstance(root_paths, (str, Path)):
        root_paths = [root_paths]
    
    candidates = []
    for root in root_paths:
        root = Path(root)
        candidates.extend([root, *root.glob("*"), *root.glob("*/*")])
    
    variants = [folder for folder in candidates if is_variant_folder(folder)]
    if not variants:
        raise ValueError(f"No variant folders found under {root_paths}")
    
    failures = 0
    for variant in sorted(variants):
        config_path = variant / CONFIG_NAME
        try:
            update(config_path)
        except Exception as e:
            print(f"SKIP {config_path}: {e}")
            failures += 1
    
    print(f"{len(variants) - failures} of {len(variants)} configs updated")
    return failures == 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Update variant config.json files to include filenames and remove obsolete keys")
    parser.add_argument("paths", nargs="+", type=Path, help="config.json files or folders containing variants")
    args = parser.parse_args()
    
    update_all(args.paths)