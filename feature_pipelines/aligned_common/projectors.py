from __future__ import annotations

from typing import Any

import torch
from torch import nn


class ModalityProjector(nn.Module):
    """A modality-specific MLP; normalization for InfoNCE lives in the loss."""

    def __init__(
        self, input_dim: int, hidden_dim: int = 1024,
        output_dim: int = 1024, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, output_dim) < 1 or not 0 <= dropout < 1:
            raise ValueError("Projector dimensions must be positive and dropout in [0, 1).")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.input_dim:
            raise ValueError(f"Expected embeddings [B, {self.input_dim}], got {embeddings.shape}.")
        return self.net(embeddings)


class TextProjector(ModalityProjector):
    """Project frozen text embeddings."""


class SpeechProjector(ModalityProjector):
    """Project frozen speech embeddings."""


def build_projector_pair(
    *, text_input_dim: int, speech_input_dim: int, hidden_dim: int = 1024,
    output_dim: int = 1024, dropout: float = 0.1,
    device: torch.device | None = None,
) -> tuple[TextProjector, SpeechProjector]:
    text = TextProjector(text_input_dim, hidden_dim, output_dim, dropout)
    speech = SpeechProjector(speech_input_dim, hidden_dim, output_dim, dropout)
    if device is not None:
        text.to(device)
        speech.to(device)
    return text, speech


def infer_input_dims(cache: dict[str, Any]) -> dict[str, int]:
    """Validate a merged cache and resolve independent text/speech widths."""
    count = len(cache["ids"])
    indices = cache["sample_indices"]
    if (
        not isinstance(indices, torch.Tensor) or indices.shape != (count,)
        or indices.dtype not in (torch.int32, torch.int64)
        or len(cache["labels"]) != count
    ):
        raise ValueError("Cache ids, labels and integer sample_indices must have equal lengths.")
    values = indices.tolist()
    if values != sorted(set(values)) or any(value < 0 for value in values):
        raise ValueError("Cache sample_indices must be nonnegative, unique and sorted.")
    dims = {}
    for modality in ("text", "speech"):
        for side in ("premise", "hypothesis"):
            name = f"{side}_{modality}_embeddings"
            tensor = cache[name]
            if (
                not isinstance(tensor, torch.Tensor) or tensor.ndim != 2
                or tensor.shape[0] != count or tensor.shape[1] < 1
                or not tensor.is_floating_point() or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"{name} must be a finite floating-point [N, D] tensor.")
            width = int(tensor.shape[1])
            if modality in dims and dims[modality] != width:
                raise ValueError(f"Premise and hypothesis {modality} dimensions differ.")
            dims[modality] = width
    return dims


def projector_settings(config: dict[str, Any], dims: dict[str, int]) -> dict[str, Any]:
    settings = config.get("projector", {})
    if settings.get("activation", "gelu").lower() != "gelu":
        raise ValueError("Only GELU projectors are supported.")
    for modality, width in dims.items():
        declared = settings.get(f"{modality}_input_dim", settings.get("input_dim", "auto"))
        if declared not in (None, "auto") and int(declared) != width:
            raise ValueError(f"Configured {modality} input dimension does not match cache ({width}).")
    return {
        "text_input_dim": dims["text"], "speech_input_dim": dims["speech"],
        "hidden_dim": int(settings.get("hidden_dim", 1024)),
        "output_dim": int(settings.get("output_dim", 1024)),
        "dropout": float(settings.get("dropout", 0.1)),
    }
