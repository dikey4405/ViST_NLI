"""Frozen ViCLSR CLS -> pretrained Linear -> FP32 L2 sentence embeddings."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .config import validate_viclsr_settings
from .encoders import _FrozenEncoder


def _load_pretrained_weights(model: nn.Module, state: Mapping, settings: dict) -> None:
    """Strictly restore the backbone and head, allowing only the legacy buffer."""
    if not isinstance(state, Mapping) or any(not isinstance(key, str) for key in state):
        raise ValueError("ViCLSR checkpoint must be a tensor state dictionary.")
    head = settings["pretrained_mlp"]
    head_keys = {head["weight_key"], head["bias_key"]}
    extra = {key for key in state if not key.startswith("roberta.") and key not in head_keys}
    if extra:
        raise ValueError(f"Unexpected ViCLSR checkpoint keys: {sorted(extra)}")
    backbone = {key.removeprefix("roberta."): value for key, value in state.items() if key.startswith("roberta.")}
    expected = model.state_dict()
    legacy_key = "embeddings.position_ids"
    if legacy_key in backbone and legacy_key not in expected:
        positions = backbone.pop(legacy_key)
        canonical = torch.arange(model.config.max_position_embeddings, dtype=torch.long).unsqueeze(0)
        if not isinstance(positions, torch.Tensor) or positions.dtype != torch.long or not torch.equal(positions, canonical):
            raise ValueError("Invalid ViCLSR legacy embeddings.position_ids buffer.")
    missing, unexpected = set(expected) - set(backbone), set(backbone) - set(expected)
    if missing or unexpected:
        raise ValueError(f"ViCLSR backbone keys mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    shapes = {key: value.shape for key, value in expected.items()}
    for key, value in backbone.items():
        _validate_weight(key, value, shapes[key])
    for key, shape in ((head["weight_key"], (1024, 1024)), (head["bias_key"], (1024,))):
        if key not in state:
            raise ValueError(f"Missing pretrained ViCLSR MLP weight: {key}")
        _validate_weight(key, state[key], shape)
    model.load_state_dict(backbone, strict=True)
    model.mlp = nn.Linear(1024, 1024, device="cpu", dtype=torch.float32)
    model.mlp.load_state_dict({"weight": state[head["weight_key"]], "bias": state[head["bias_key"]]}, strict=True)


def _validate_weight(key, value, shape):
    if not isinstance(value, torch.Tensor) or value.shape != shape:
        raise ValueError(f"ViCLSR weight {key} must have shape {tuple(shape)}.")
    if not torch.isfinite(value).all():
        raise ValueError(f"ViCLSR weight {key} contains NaN/Inf.")
    if not value.is_floating_point():
        raise ValueError(f"ViCLSR weight {key} must be floating point.")


class ViCLSRTextEncoder(_FrozenEncoder):
    """Use the official pretrained head, independently of trainable alignment."""

    def __init__(self, config: dict):
        super().__init__(config, "text_encoder", expected_pooling="cls_mlp_l2")
        validate_viclsr_settings(self.settings)
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            if torch.cuda.get_device_capability(self.device)[0] < 8:
                raise ValueError("ViCLSR requires native BF16 hardware; use float16 on Tesla T4.")
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

        self.max_length = int(self.settings["max_length"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, revision=self.revision, padding_side="right",
        )
        backbone_config = XLMRobertaConfig.from_pretrained(self.model_name, revision=self.revision)
        if backbone_config.hidden_size != 1024:
            raise ValueError("ViCLSR backbone hidden_size must be 1024.")
        limit = min(int(self.tokenizer.model_max_length), backbone_config.max_position_embeddings - backbone_config.pad_token_id - 1)
        if not 0 < self.max_length <= limit:
            raise ValueError(f"ViCLSR max_length must be in [1,{limit}].")
        checkpoint = hf_hub_download(
            self.model_name, filename=self.settings["checkpoint_file"], revision=self.revision,
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("cpu"):
            self.model = XLMRobertaModel(backbone_config, add_pooling_layer=False).float()
            _load_pretrained_weights(self.model, state, self.settings)
        del state
        self._finish_loading(1024)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> torch.Tensor:
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("ViCLSRTextEncoder.encode expects a list of strings.")
        self.model.eval()
        batches = []
        for start in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(
                texts[start : start + self.batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.use_autocast):
                cls = self.model(**inputs).last_hidden_state[:, 0, :]
            # Explicitly disable even an outer autocast context for the pretrained head.
            with torch.autocast(self.device.type, enabled=False):
                projected = self.model.mlp(cls.float())
                norms = torch.linalg.vector_norm(projected, dim=-1)
                if not torch.isfinite(projected).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
                    raise ValueError("ViCLSR MLP produced non-finite or zero-norm embeddings.")
                embeddings = F.normalize(projected, p=2, dim=-1)
                expected_shape = (inputs["input_ids"].shape[0], self.output_dim)
                if embeddings.shape != expected_shape or not torch.isfinite(embeddings).all():
                    raise ValueError(f"ViCLSR embeddings must be finite with shape {expected_shape}.")
                if not torch.allclose(torch.linalg.vector_norm(embeddings, dim=-1), torch.ones_like(norms), atol=1e-5, rtol=1e-5):
                    raise ValueError("ViCLSR embeddings must have unit L2 norm.")
            batches.append(embeddings.to(device="cpu", dtype=torch.float32))
        return self._combine(batches)
