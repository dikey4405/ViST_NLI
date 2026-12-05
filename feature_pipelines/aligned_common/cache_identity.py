from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..phobert_xlsr_pipeline.cache_identity import sentence_key
from .utils import file_digest


def fingerprint(config, split, modality, dataset):
    versions = {}
    for package in ("torch", "transformers", "sentencepiece", "underthesea", "scipy", "soundfile"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    settings = dict(config[f"{modality}_encoder"])
    settings.pop("batch_size", None)
    identity = {
        "schema": 1, "pipeline": config["pipeline_name"], "split": split,
        "modality": modality, "source": file_digest(dataset.data_path),
        "encoder": settings, "versions": versions,
        "precision": config.get("precision", "float16"),
        "mixed_precision": config.get("mixed_precision", True),
        "data_policy": config["data"], "seed": config.get("seed", 42),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    audio = set(dataset.audio_index.values())
    for record in dataset.records:
        for side in ("premise", "hypothesis"):
            if record.get(f"{side}_audio"):
                path = Path(record[f"{side}_audio"])
                audio.add(str(path if path.is_absolute() else dataset.audio_root / path))
    for path in sorted(map(Path, audio)):
        signature = file_digest(path) if path.is_file() and modality == "speech" else str(path.is_file())
        digest.update(json.dumps([str(path.resolve()), signature]).encode())
    return digest.hexdigest()
