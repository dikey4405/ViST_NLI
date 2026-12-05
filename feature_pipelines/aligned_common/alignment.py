from __future__ import annotations

import copy
import math
import logging
from pathlib import Path
from typing import Any

import torch

from ..phobert_xlsr_pipeline.alignment_loss import SymmetricTextSpeechAlignmentLoss
from .cache_store import load_merged
from .projectors import build_projector_pair, infer_input_dims, projector_settings
from .utils import atomic_json_save, atomic_torch_save, resolve_device, torch_load


CHECKPOINT_SCHEMA = "aligned_common.projectors.v1"
LOGGER = logging.getLogger(__name__)


def checkpoint_path(config: dict[str, Any]) -> Path:
    return Path(config["checkpoint"]["directory"]) / "best_projectors.pt"


def _fingerprints(cache: dict[str, Any]) -> dict[str, str]:
    fingerprints = cache["fingerprints"]
    if not isinstance(fingerprints, dict) or any(
        not isinstance(fingerprints.get(key), str) or not fingerprints[key]
        for key in ("text", "speech")
    ):
        raise ValueError("Cache must supply nonempty text and speech fingerprints.")
    return {key: fingerprints[key] for key in ("text", "speech")}


def _identity(config: dict[str, Any], train: dict, dev: dict) -> dict[str, Any]:
    dims = infer_input_dims(train)
    if infer_input_dims(dev) != dims:
        raise ValueError("Train/dev cache input dimensions differ.")
    for section in ("text_encoder", "speech_encoder"):
        if not config[section].get("freeze", True):
            raise ValueError("Alignment requires frozen encoder caches.")
    return {
        "pipeline_name": config.get("pipeline_name"),
        "text_encoder": copy.deepcopy(config["text_encoder"]),
        "speech_encoder": copy.deepcopy(config["speech_encoder"]),
        "input_dims": dims,
        "projector": projector_settings(config, dims),
        "fingerprints": {"train": _fingerprints(train), "dev": _fingerprints(dev)},
    }


def _sentence_groups(cache: dict[str, Any]) -> dict[str, torch.Tensor]:
    result = {}
    for side in ("premise", "hypothesis"):
        keys = cache.get(f"{side}_sentence_keys")
        if keys is None or len(keys) != len(cache["ids"]):
            raise ValueError(f"Cache requires {side}_sentence_keys for duplicate-aware InfoNCE.")
        groups: dict[str, int] = {}
        for key in keys:
            if not isinstance(key, str) or not key:
                raise ValueError("Sentence keys must be nonempty strings.")
            groups.setdefault(key, len(groups))
        result[side] = torch.tensor([groups[key] for key in keys], dtype=torch.long)
    return result


def _run_epoch(cache, groups, projectors, criterion, device, batch_size, generator, optimizer=None):
    training = optimizer is not None
    for projector in projectors:
        projector.train(training)
    count = len(cache["ids"])
    order = torch.randperm(count, generator=generator) if training else torch.arange(count)
    batches = list(order.split(batch_size))
    # A singleton has no negative examples; include it in the preceding batch.
    if len(batches) > 1 and len(batches[-1]) == 1:
        tail = batches.pop()
        batches[-1] = torch.cat((batches[-1], tail))
    total = 0.0
    for indices in batches:
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            losses = []
            for side in ("premise", "hypothesis"):
                projected = []
                for modality, projector in zip(("text", "speech"), projectors):
                    cached = cache[f"{side}_{modality}_embeddings"]
                    batch = cached.detach().index_select(0, indices.to(cached.device))
                    projected.append(projector(batch.to(device=device, dtype=torch.float32)))
                group = groups[side][indices].to(device)
                positives = group[:, None].eq(group[None, :])
                losses.append(criterion(*projected, positives))
            loss = 0.5 * (losses[0] + losses[1])
            if not torch.isfinite(loss):
                raise ValueError("Alignment produced a non-finite loss.")
            if training:
                loss.backward()
                if any(
                    parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                    for projector in projectors for parameter in projector.parameters()
                ):
                    raise ValueError("Alignment produced non-finite gradients.")
                optimizer.step()
        total += float(loss.detach()) * len(indices)
    return {"loss": total / count, "num_samples": count}


def train_alignment(config: dict[str, Any]) -> Path:
    """Train independent projectors from frozen caches, returning the best checkpoint."""
    settings = config.get("alignment", {})
    if not settings.get("enabled", True):
        raise ValueError("Alignment training is disabled.")
    epochs = int(settings.get("epochs", 20))
    patience = int(settings.get("patience", 5))
    batch_size = int(settings.get("batch_size", 64))
    if epochs < 1 or patience < 1 or batch_size < 2:
        raise ValueError("epochs/patience must be positive and alignment batch_size at least two.")
    path = checkpoint_path(config)
    history_path = path.parent / "alignment_history.json"
    if not config["checkpoint"].get("overwrite", False) and (path.exists() or history_path.exists()):
        raise FileExistsError(f"Alignment artifacts already exist in {path.parent}.")
    train = load_merged(config, "train")
    dev = load_merged(config, "dev")
    identity = _identity(config, train, dev)
    if min(len(train["ids"]), len(dev["ids"])) < 2:
        raise ValueError("Train and dev must each contain at least two cached samples.")
    train_groups, dev_groups = _sentence_groups(train), _sentence_groups(dev)
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    device = resolve_device(config.get("device", "auto"))
    projectors = build_projector_pair(**identity["projector"], device=device)
    temperature = float(settings.get("temperature", settings.get("temp", 0.07)))
    learning_rate = float(settings.get("learning_rate", settings.get("lr", 1e-4)))
    weight_decay = float(settings.get("weight_decay", settings.get("wd", 0.01)))
    if not all(math.isfinite(value) for value in (temperature, learning_rate, weight_decay)):
        raise ValueError("Alignment hyperparameters must be finite.")
    if temperature <= 0 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Temperature/lr must be positive and weight_decay nonnegative.")
    criterion = SymmetricTextSpeechAlignmentLoss(temperature)
    optimizer = torch.optim.AdamW(
        [parameter for projector in projectors for parameter in projector.parameters()],
        lr=learning_rate, weight_decay=weight_decay,
    )
    best_loss, stale_epochs = float("inf"), 0
    history = []
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            train, train_groups, projectors, criterion, device, batch_size, generator, optimizer,
        )
        dev_metrics = _run_epoch(
            dev, dev_groups, projectors, criterion, device, batch_size, generator,
        )
        history.append({"epoch": epoch, "train": train_metrics, "validation": dev_metrics})
        if dev_metrics["loss"] < best_loss:
            best_loss, stale_epochs = dev_metrics["loss"], 0
            atomic_torch_save({
                "schema": CHECKPOINT_SCHEMA, "identity": identity,
                "input_dims": identity["input_dims"], "fingerprints": identity["fingerprints"],
                "config": copy.deepcopy(config), "epoch": epoch,
                "best_validation_loss": best_loss,
                "text_projector_state_dict": _cpu_state(projectors[0]),
                "speech_projector_state_dict": _cpu_state(projectors[1]),
            }, path)
        else:
            stale_epochs += 1
        atomic_json_save({
            "checkpoint": str(path.resolve()), "best_validation_loss": best_loss,
            "history": history,
        }, history_path)
        LOGGER.info(
            "ALIGN epoch=%d/%d train_loss=%.6f dev_loss=%.6f best_dev_loss=%.6f patience=%d/%d",
            epoch, epochs, train_metrics["loss"], dev_metrics["loss"], best_loss, stale_epochs, patience,
        )
        if stale_epochs >= patience:
            break
    return path


def _cpu_state(projector) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()}


def load_projectors(config: dict[str, Any], *, device=None):
    """Verify cache/config identity and load projectors without instantiating encoders."""
    checkpoint = torch_load(checkpoint_path(config))
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Not an aligned_common projector checkpoint; legacy artifacts are unsupported.")
    train = load_merged(config, "train")
    dev = load_merged(config, "dev")
    identity = _identity(config, train, dev)
    if checkpoint.get("identity") != identity:
        raise ValueError("Checkpoint encoder settings, input dimensions or train/dev fingerprints differ.")
    if (
        checkpoint.get("input_dims") != identity["input_dims"]
        or checkpoint.get("fingerprints") != identity["fingerprints"]
        or not isinstance(checkpoint.get("config"), dict)
        or _identity(checkpoint["config"], train, dev) != identity
    ):
        raise ValueError("Checkpoint provenance fields are inconsistent.")
    projectors = build_projector_pair(**identity["projector"], device=device)
    for modality, projector in zip(("text", "speech"), projectors):
        state = checkpoint[f"{modality}_projector_state_dict"]
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError(f"Non-finite {modality} projector weights.")
        projector.load_state_dict(state, strict=True)
        projector.eval()
        projector.requires_grad_(False)
    return projectors
