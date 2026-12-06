from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import torch

from ...data.config import DEFAULT_LABEL_MAPPING
from ...data.dataset import NLIMultimodalDataset
from ...data.utils import get_label
from .cache_identity import fingerprint, sentence_key
from .utils import atomic_json_save, atomic_torch_save, file_digest, torch_load

LOGGER = logging.getLogger(__name__)


def raw_dataset(config, split):
    data = config["data"]
    audio_root = Path(data["audio_root"]) / f"{split}_audio" if data.get("audio_root") else None
    return NLIMultimodalDataset(
        Path(data["raw_data_dir"]) / data["split_files"][split],
        audio_root=audio_root, label_mapping=DEFAULT_LABEL_MAPPING,
        validate_audio_exists=data.get("missing_audio_policy", "raise") == "raise",
        allow_ambiguous_audio=data.get("allow_ambiguous_audio", False),
    )


def cache_directory(config, split, modality):
    return Path(config["cache"]["directory"]) / split / modality


def _read_cache(config, split, modality, dataset=None):
    dataset = dataset if dataset is not None else raw_dataset(config, split)
    directory = cache_directory(config, split, modality)
    path = directory / "manifest.json"
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected = fingerprint(config, split, modality, dataset)
    if manifest.get("fingerprint") != expected or manifest.get("pipeline") != config["pipeline_name"] or manifest.get("modality") != modality or manifest.get("split") != split:
        raise ValueError(f"Incompatible cache: {path}. Use a new cache directory.")
    rows = []
    for shard in manifest["shards"]:
        source = directory / shard["file"]
        if not source.is_file() or file_digest(source) != shard["sha256"]:
            raise ValueError(f"Missing or corrupt cache shard: {source}")
        values = torch_load(source)
        if not isinstance(values, list) or len(values) != shard["count"]:
            raise ValueError(f"Invalid cache shard payload: {source}")
        for row in values:
            for side in ("premise", "hypothesis"):
                embedding = row[f"{side}_embedding"]
                if embedding.shape != (manifest["embedding_dim"],) or embedding.dtype != torch.float32 or not torch.isfinite(embedding).all():
                    raise ValueError(f"Invalid {side} embedding in {source}")
            index = row["sample_index"]
            if not isinstance(index, int) or not 0 <= index < len(dataset):
                raise ValueError(f"Invalid sample_index in {source}")
            record = dataset.records[index]
            if row["id"] != str(record.get("id")) or row["label"] != get_label(record):
                raise ValueError(f"Cache metadata differs from source row {index}")
        rows.extend(values)
    indices = [r["sample_index"] for r in rows]
    skipped = manifest["skipped_indices"]
    if indices != sorted(set(indices)) or indices != manifest["processed_indices"] or set(indices) & set(skipped):
        raise ValueError(f"Invalid cache row accounting: {path}")
    if manifest["complete"] and set(indices) | set(skipped) != set(range(len(dataset))):
        raise ValueError(f"Incomplete source accounting: {path}")
    return manifest, rows


def cache_embeddings(config, split, modality, *, encoder_factory=None):
    from .encoders import AudioSkippedError, SpeechEncoder, build_text_encoder

    if modality not in {"text", "speech"}:
        raise ValueError("modality must be text or speech")
    dataset = raw_dataset(config, split)
    directory = cache_directory(config, split, modality)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if config["cache"].get("overwrite", False) and path.exists():
        raise ValueError("Choose a new cache directory to rebuild; existing caches are never deleted automatically.")
    if path.exists():
        manifest, saved = _read_cache(config, split, modality, dataset)
        if manifest["complete"]:
            LOGGER.info("cache_complete split=%s modality=%s samples=%d", split, modality, len(saved))
            return manifest
    else:
        manifest = {"schema_version": 1, "pipeline": config["pipeline_name"], "split": split,
                    "modality": modality, "fingerprint": fingerprint(config, split, modality, dataset),
                    "embedding_dim": None, "shards": [], "processed_indices": [],
                    "skipped_indices": [], "errors": [], "complete": False, "source_count": len(dataset)}
        atomic_json_save(manifest, path)
    torch.manual_seed(config.get("seed", 42))
    factory = encoder_factory or (build_text_encoder if modality == "text" else SpeechEncoder)
    encoder = factory(config)
    pending = []
    pending_truncations = 0
    completed = set(manifest["processed_indices"]) | set(manifest["skipped_indices"])
    dimension = int(encoder.output_dim)
    requested = config["projector"].get(f"{modality}_input_dim", "auto")
    if requested != "auto" and requested != dimension:
        raise ValueError(f"Configured {modality}_input_dim does not match model: {dimension}")
    if manifest["embedding_dim"] not in (None, dimension):
        raise ValueError("Encoder dimension changed since cache creation.")
    manifest["embedding_dim"] = dimension
    batch_size = config[f"{modality}_encoder"]["batch_size"]
    started = time.monotonic()

    def commit():
        nonlocal pending_truncations
        if pending:
            name = f"shard_{len(manifest['shards']):06d}.pt"
            destination = directory / name
            atomic_torch_save(list(pending), destination)
            manifest["shards"].append({"file": name, "count": len(pending), "sha256": file_digest(destination)})
            manifest["processed_indices"].extend(r["sample_index"] for r in pending)
            pending.clear()
        manifest["truncated_audio_inputs"] = manifest.get("truncated_audio_inputs", 0) + pending_truncations
        pending_truncations = 0
        atomic_json_save(manifest, path)

    def encode_rows(samples):
        nonlocal pending_truncations
        mode = "text_text" if modality == "text" else "speech_speech"
        pair_values = [sample["input_pairs"][mode] for sample in samples]
        previous_truncations = getattr(encoder, "truncated_audio_count", 0)
        try:
            with torch.inference_mode():
                premise = encoder.encode([pair["premise"] for pair in pair_values]).detach().cpu().float()
                hypothesis = encoder.encode([pair["hypothesis"] for pair in pair_values]).detach().cpu().float()
        except AudioSkippedError:
            if hasattr(encoder, "truncated_audio_count"):
                encoder.truncated_audio_count = previous_truncations
            raise
        if premise.shape != (len(samples), dimension) or hypothesis.shape != premise.shape or not torch.isfinite(premise).all() or not torch.isfinite(hypothesis).all():
            raise ValueError("Encoder produced invalid embedding shape or NaN/Inf.")
        pending_truncations += getattr(encoder, "truncated_audio_count", 0) - previous_truncations
        return [{"id": sample["id"], "label": sample["label"], "sample_index": sample["sample_index"],
                 "premise_embedding": premise[i].clone(), "hypothesis_embedding": hypothesis[i].clone()}
                for i, sample in enumerate(samples)]

    def skip(index, error):
        manifest["skipped_indices"].append(index)
        manifest["errors"].append({"sample_index": index, "id": dataset.records[index].get("id"), "error": str(error)})

    try:
        for start in range(0, len(dataset), batch_size):
            samples = []
            for index in range(start, min(start + batch_size, len(dataset))):
                if index in completed:
                    continue
                try:
                    sample = dataset[index]
                    for side in ("premise", "hypothesis"):
                        audio = Path(sample["input_pairs"]["speech_speech"][side])
                        if not audio.is_file():
                            raise FileNotFoundError(f"Missing {side} audio at sample_index={index}: {audio}")
                    samples.append(sample)
                except FileNotFoundError as exc:
                    if config["data"].get("missing_audio_policy", "raise") != "skip":
                        raise
                    skip(index, exc)
            if samples:
                try:
                    pending.extend(encode_rows(samples))
                except AudioSkippedError:
                    for sample in samples:
                        try:
                            pending.extend(encode_rows([sample]))
                        except AudioSkippedError as exc:
                            skip(sample["sample_index"], exc)
            if len(pending) >= config["cache"]["shard_size"]:
                commit()
            LOGGER.info("cache split=%s modality=%s scanned=%d/%d errors=%d seconds=%.2f", split, modality, min(start + batch_size, len(dataset)), len(dataset), len(manifest["errors"]), time.monotonic() - started)
        manifest["skipped_indices"] = sorted(set(manifest["skipped_indices"]))
        commit()
        manifest["complete"] = True
        atomic_json_save(manifest, path)
    finally:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return manifest


def load_merged(config, split):
    dataset = raw_dataset(config, split)
    manifests, maps = {}, {}
    for modality in ("text", "speech"):
        manifest, rows = _read_cache(config, split, modality, dataset)
        if not manifest["complete"]:
            raise ValueError(f"Incomplete {modality} cache for {split}")
        manifests[modality] = manifest
        maps[modality] = {row["sample_index"]: row for row in rows}
    indices = sorted(set(maps["text"]) & set(maps["speech"]))
    if not indices:
        raise ValueError(f"No common cached samples: {split}")
    result = {"ids": [maps["text"][i]["id"] for i in indices], "labels": [maps["text"][i]["label"] for i in indices],
              "sample_indices": torch.tensor(indices), "source_count": len(dataset),
              "skipped_indices": sorted(set(range(len(dataset))) - set(indices)),
              "fingerprints": {m: v["fingerprint"] for m, v in manifests.items()}}
    for modality in ("text", "speech"):
        for side in ("premise", "hypothesis"):
            result[f"{side}_{modality}_embeddings"] = torch.stack([maps[modality][i][f"{side}_embedding"] for i in indices])
    for side in ("premise", "hypothesis"):
        result[f"{side}_sentence_keys"] = [sentence_key(dataset.records[i][side]) for i in indices]
    return result
