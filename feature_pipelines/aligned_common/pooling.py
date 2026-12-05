"""Float32 pooling and length masks for the aligned encoder wrappers."""

from __future__ import annotations

import torch


def lengths_to_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    """Build a right-padding mask, rejecting empty or out-of-range sequences."""
    if lengths.ndim != 1 or max_length < 1:
        raise ValueError("Expected one-dimensional lengths and a positive max_length.")
    if not torch.all(torch.isfinite(lengths) & (lengths == lengths.long())):
        raise ValueError("Sequence lengths must be finite integers.")
    if torch.any((lengths <= 0) | (lengths > max_length)):
        raise ValueError("Sequence lengths must be in [1, max_length].")
    return torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]


def masked_mean_pooling(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Pool [B,T,D] into [B,D], with float32 accumulation even under autocast."""
    if hidden_states.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("Expected hidden states [B,T,D] and attention mask [B,T].")
    if hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError("Hidden states and attention mask dimensions do not match.")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("Attention mask must be binary.")
    mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
    counts = mask.sum(dim=1, keepdim=True)
    if torch.any(counts == 0):
        raise ValueError("Each sequence must contain at least one valid position.")
    # masked_fill also excludes NaN/Inf padding, unlike multiplication by zero.
    values = hidden_states.float().masked_fill(~mask.unsqueeze(-1), 0.0)
    if not torch.isfinite(values).all():
        raise ValueError("Encoder produced non-finite hidden states at valid positions.")
    return values.sum(dim=1) / counts.float()
