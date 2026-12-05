from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch


def resolve_device(value="auto"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return device


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def torch_load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _atomic_save(payload, path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        writer(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(payload, path):
    _atomic_save(payload, path, torch.save)


def atomic_json_save(payload, path):
    def write(value, destination):
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
    _atomic_save(payload, path, write)
