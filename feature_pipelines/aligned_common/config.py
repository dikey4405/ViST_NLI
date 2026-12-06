from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
PIPELINES = {
    "xlmr_whisper": ("FacebookAI/xlm-roberta-base", "openai/whisper-large-v3"),
    "phobert_mms": ("vinai/phobert-large", "facebook/mms-1b-all"),
    "infoxlm_xlsr": ("microsoft/infoxlm-base", "facebook/wav2vec2-xls-r-300m"),
    "mdeberta_whisper": ("microsoft/mdeberta-v3-base", "openai/whisper-large-v3"),
    "viclsr_xlsr": ("huynhtin/ViCLSR", "facebook/wav2vec2-xls-r-300m"),
}


def resolve_path(value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return ((ROOT.parent if path.parts and path.parts[0].lower() == ROOT.name.lower() else ROOT) / path).resolve()


def load_config(path, expected_pipeline=None):
    path = Path(path)
    if not path.is_file():
        path = resolve_path(path)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Pipeline YAML must be a mapping.")
    name = config.get("pipeline_name")
    if name not in PIPELINES or (expected_pipeline is not None and name != expected_pipeline):
        raise ValueError(f"Unexpected pipeline_name: {name!r}; expected {expected_pipeline!r}")
    for section in ("data", "text_encoder", "speech_encoder", "projector", "alignment", "cache", "checkpoint", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    for modality, model_id in zip(("text", "speech"), PIPELINES[name]):
        settings = config[f"{modality}_encoder"]
        if settings.get("model_name") != model_id:
            raise ValueError(f"{name}: expected {modality} model {model_id}")
        if not re.fullmatch(r"[0-9a-f]{40}", str(settings.get("revision", ""))):
            raise ValueError(f"{modality}_encoder.revision must be a full commit SHA.")
        pooling = "cls_mlp_l2" if name == "viclsr_xlsr" and modality == "text" else "masked_mean"
        if settings.get("pooling", "masked_mean") != pooling or not settings.get("freeze", True):
            raise ValueError(f"{name}: {modality} encoder must be frozen and use {pooling} pooling.")
        if int(settings["batch_size"]) < 1:
            raise ValueError("Encoder batch sizes must be positive.")
    if name == "viclsr_xlsr":
        validate_viclsr_settings(config["text_encoder"])
    speech = config["speech_encoder"]
    expected_family = "whisper" if "whisper" in name else "mms" if name == "phobert_mms" else "xlsr"
    if speech.get("family", expected_family) != expected_family:
        raise ValueError(f"{name} requires speech encoder family={expected_family}.")
    if speech["target_sample_rate"] != 16000 or not 0 < speech["max_audio_seconds"] <= 30:
        raise ValueError("Speech requires 16000 Hz and max_audio_seconds in (0,30].")
    if speech["overlength_policy"] not in {"truncate", "skip", "raise"}:
        raise ValueError("Invalid overlength_policy.")
    if name == "phobert_mms" and speech.get("target_lang") != "vie":
        raise ValueError("MMS must load target_lang=vie.")
    if config["text_encoder"].get("use_word_segmentation", False) != (name == "phobert_mms"):
        raise ValueError("Word segmentation must be enabled only for PhoBERT.")
    if not 0 < config["text_encoder"]["max_length"] <= (256 if name == "phobert_mms" else 512):
        raise ValueError("Text length exceeds the encoder limit.")
    p = config["projector"]
    if p.get("activation", "gelu") != "gelu":
        raise ValueError("Projectors use GELU.")
    pair = config.get("pair_feature", {})
    if pair.get("components", ["u", "v", "abs_diff", "product"]) != ["u", "v", "abs_diff", "product"] or pair.get("output_dim", 4096) != 4096:
        raise ValueError("Pair features must be [u,v,abs_diff,product] with dimension 4096.")
    if p.get("output_dim") != 1024 or p["hidden_dim"] < 1 or not 0 <= p["dropout"] < 1:
        raise ValueError("Invalid projector settings; output_dim must be 1024.")
    for key in ("text_input_dim", "speech_input_dim"):
        if p.get(key, "auto") != "auto" and (not isinstance(p[key], int) or p[key] < 1):
            raise ValueError(f"projector.{key} must be auto or a positive integer.")
    alignment = config["alignment"]
    for key in ("temperature", "batch_size", "learning_rate", "epochs", "patience"):
        if alignment[key] <= 0:
            raise ValueError(f"alignment.{key} must be positive.")
    if alignment["batch_size"] < 2 or alignment["weight_decay"] < 0 or not alignment.get("enabled", True):
        raise ValueError("Alignment must be enabled with batch_size >= 2 and weight_decay >= 0.")
    if config["cache"]["shard_size"] < 1 or config["cache"].get("dtype", "float32") != "float32" or config["output"].get("dtype", "float32") != "float32":
        raise ValueError("Use positive shard_size and float32 cache/output.")
    if config.get("precision", "float16") not in {"float16", "bfloat16", "float32"}:
        raise ValueError("Unsupported precision.")
    if config["data"].get("missing_audio_policy", "raise") not in {"raise", "skip"}:
        raise ValueError("missing_audio_policy must be raise or skip.")
    if set(config["data"]["split_files"]) != {"train", "dev", "test"}:
        raise ValueError("split_files must define train, dev, test.")
    config["data"]["raw_data_dir"] = str(resolve_path(config["data"]["raw_data_dir"]))
    if config["data"].get("audio_root"):
        config["data"]["audio_root"] = str(resolve_path(config["data"]["audio_root"]))
    for section in ("cache", "checkpoint", "output"):
        config[section]["directory"] = str(resolve_path(config[section]["directory"]))
    roots = [Path(config[s]["directory"]) for s in ("cache", "checkpoint", "output")]
    protected = [Path(config["data"]["raw_data_dir"]), ROOT / "Features/sonar", ROOT / "Features/sonar_16k", ROOT / "Features/sonar_full_16k", ROOT / "Features/phobert_xlmr", ROOT / "Features/phobert_xlsr", ROOT / "caches/phobert_xlsr", ROOT / "checkpoints/phobert_xlsr_alignment"]
    if config["data"].get("audio_root"):
        protected.append(Path(config["data"]["audio_root"]))
    for other_name in PIPELINES.keys() - {name}:
        protected.extend([ROOT / "caches" / other_name, ROOT / "Features" / other_name, ROOT / "checkpoints" / f"{other_name}_alignment"])
    for index, root in enumerate(roots):
        for other in protected + roots[:index]:
            if root == other or root in other.parents or other in root.parents:
                raise ValueError(f"Output roots must be disjoint and outside protected data: {root}, {other}")
    return config


def validate_viclsr_settings(settings):
    """Keep the official inference recipe explicit in config and fingerprints."""
    expected = {
        "family": "viclsr", "model_name": "huynhtin/ViCLSR",
        "pooling": "cls_mlp_l2", "padding_side": "right",
        "checkpoint_file": "pytorch_model.bin",
        "pretrained_mlp": {"weight_key": "mlp.dense.weight", "bias_key": "mlp.dense.bias", "activation": "none"},
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"ViCLSR text_encoder.{key} must be {value!r}.")
    if settings.get("use_word_segmentation", False) or settings.get("cache_segmented_text", False):
        raise ValueError("ViCLSR does not use word segmentation or segmented-text caching.")
