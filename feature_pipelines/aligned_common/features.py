from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from ...data.config import DEFAULT_LABEL_MAPPING
from ...data.schemas import INPUT_MODE_NAMES
from ...training.feature_dataset import FeatureTensorDataset
from ..phobert_xlsr_pipeline.pair_feature_builder import build_four_mode_features
from .alignment import checkpoint_path, load_projectors
from .cache_store import load_merged
from .utils import atomic_json_save, atomic_torch_save, file_digest, resolve_device

LOGGER = logging.getLogger(__name__)


def build_rows(config, cache, projectors, device):
    rows = []
    batch_size = config["alignment"]["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(cache["ids"]), batch_size):
            stop = min(start + batch_size, len(cache["ids"]))
            embeddings = {}
            for modality, projector in zip(("text", "speech"), projectors):
                for side in ("premise", "hypothesis"):
                    embeddings[f"{side}_{modality}"] = projector(
                        cache[f"{side}_{modality}_embeddings"][start:stop].to(device=device, dtype=torch.float32)
                    )
            features = build_four_mode_features(
                embeddings["premise_text"], embeddings["premise_speech"],
                embeddings["hypothesis_text"], embeddings["hypothesis_speech"],
            ).cpu().float()
            if features.shape != (stop - start, 4, 4096) or not torch.isfinite(features).all():
                raise ValueError("Projected features must be finite [B,4,4096].")
            for offset, index in enumerate(range(start, stop)):
                rows.append({"id": cache["ids"][index], "label": cache["labels"][index],
                             "sample_index": int(cache["sample_indices"][index]),
                             "features": {mode: features[offset, m].clone() for m, mode in enumerate(INPUT_MODE_NAMES)}})
            LOGGER.info("features samples=%d/%d", stop, len(cache["ids"]))
    return rows


def _identity(config):
    return {
        "schema_version": 1, "feature_source": config["pipeline_name"],
        "text_encoder": config["text_encoder"], "speech_encoder": config["speech_encoder"],
        "projector": config["projector"], "projector_sha256": file_digest(checkpoint_path(config)),
        "embedding_dim": 1024, "pair_feature_dim": 4096,
        "mode_order": list(INPUT_MODE_NAMES), "pair_feature_components": ["u", "v", "abs_diff", "product"],
        "label_mapping": DEFAULT_LABEL_MAPPING,
    }


def extract_features(config, split):
    directory = Path(config["output"]["directory"])
    destination = directory / f"{split}.pt"
    if destination.exists() and not config["output"].get("overwrite", False):
        raise FileExistsError(f"Features already exist: {destination}")
    device = resolve_device(config.get("device", "auto"))
    projectors = load_projectors(config, device=device)
    cache = load_merged(config, split)
    identity = _identity(config)
    metadata_path = directory / "metadata.json"
    metadata = {**identity, "splits": {}}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError("Output metadata belongs to a different pipeline or projector checkpoint.")
    rows = build_rows(config, cache, projectors, device)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(rows, destination)
    metadata["splits"][split] = {
        "samples": len(rows), "source_count": cache["source_count"],
        "skipped_indices": cache["skipped_indices"], "fingerprints": cache["fingerprints"],
        "sample_indices": cache["sample_indices"].tolist(),
        "feature_sha256": file_digest(destination),
    }
    atomic_json_save(metadata, metadata_path)
    LOGGER.info("SAVED split=%s shape=%s path=%s", split, (len(rows), 4, 4096), destination)
    return destination


def validate_features(config, splits=("train", "dev", "test")):
    directory = Path(config["output"]["directory"])
    errors, summaries = [], {}
    try:
        with (directory / "metadata.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        identity = _identity(config)
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError("Metadata encoder/revision/projector identity mismatch.")
        device = resolve_device(config.get("device", "auto"))
        projectors = load_projectors(config, device=device)
        for split in splits:
            path = directory / f"{split}.pt"
            cache = load_merged(config, split)
            summary = metadata["splits"][split]
            if summary["feature_sha256"] != file_digest(path):
                raise ValueError(f"Feature checksum mismatch: {split}")
            expected_summary = {"samples": len(cache["ids"]), "source_count": cache["source_count"],
                                "skipped_indices": cache["skipped_indices"], "fingerprints": cache["fingerprints"],
                                "sample_indices": cache["sample_indices"].tolist()}
            if any(summary.get(key) != value for key, value in expected_summary.items()):
                raise ValueError(f"Metadata/cache accounting mismatch: {split}")
            dataset = FeatureTensorDataset(path)
            rows = dataset.samples
            expected = build_rows(config, cache, projectors, device)
            if len(rows) != len(expected):
                raise ValueError(f"Wrong sample count: {split}")
            for index, (actual, target) in enumerate(zip(rows, expected)):
                if any(actual.get(key) != target[key] for key in ("id", "label", "sample_index")):
                    raise ValueError(f"Source/cache metadata mismatch: {split} row {index}")
                if tuple(actual["features"]) != INPUT_MODE_NAMES:
                    raise ValueError(f"Wrong mode order: {split} row {index}")
                for mode in INPUT_MODE_NAMES:
                    if actual["features"][mode].dtype != torch.float32 or not torch.allclose(actual["features"][mode], target["features"][mode], rtol=1e-4, atol=1e-5):
                        raise ValueError(f"Feature differs from projected cache: {split} row {index} mode {mode}")
            summaries[split] = expected_summary
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        errors.append(str(exc))
    report = {"status": "failed" if errors else "passed", "feature_source": config["pipeline_name"], "splits": summaries, "errors": errors}
    atomic_json_save(report, directory / "validation_report.json")
    if errors:
        raise ValueError(f"Feature validation failed: {errors}")
    LOGGER.info("VALIDATED %s", report)
    return report
