"""Frozen, revision-pinned encoders for aligned NLI pipelines.

Both wrappers accept the full plain config dict. ``encode`` batches internally
and returns an ordinary CPU float32 tensor [B, output_dim], including [0,D] for
empty input. Dimensions come from the loaded HF config; an optional section
``output_dim`` is checked against it. No ASR decoding or CTC logits are used.
"""

from __future__ import annotations

import math
import re
import unicodedata
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .pooling import lengths_to_mask, masked_mean_pooling
from .utils import resolve_device


class AudioSkippedError(RuntimeError):
    """Only an overlength waveform with policy='skip'; callers may retry rows."""


class AudioOverlengthError(ValueError):
    """An overlength waveform with policy='raise'."""


def load_audio(
    path: str | Path,
    *,
    target_sample_rate: int = 16000,
    max_audio_seconds: float = 30.0,
    overlength_policy: str = "raise",
) -> tuple[np.ndarray, bool]:
    """Return finite mono float32 samples and whether they were truncated."""
    import soundfile as sf
    from scipy.signal import resample_poly

    _validate_audio_settings(target_sample_rate, max_audio_seconds, overlength_policy)
    path = Path(path)
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate <= 0 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError(f"Audio must be nonempty and finite with a valid sample rate: {path}")
    # Accumulate in float64 so downmixing large, finite float32 samples cannot overflow.
    waveform = samples.mean(axis=1, dtype=np.float64).astype(np.float32)
    if sample_rate != target_sample_rate:
        divisor = math.gcd(sample_rate, target_sample_rate)
        waveform = resample_poly(
            waveform, target_sample_rate // divisor, sample_rate // divisor
        ).astype(np.float32, copy=False)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Audio is empty or non-finite after resampling: {path}")
    max_samples = int(round(max_audio_seconds * target_sample_rate))
    truncated = waveform.size > max_samples
    if truncated:
        message = (
            f"Audio duration {waveform.size / target_sample_rate:.6f}s exceeds "
            f"max_audio_seconds={max_audio_seconds}: {path}"
        )
        if overlength_policy == "skip":
            raise AudioSkippedError(message)
        if overlength_policy == "raise":
            raise AudioOverlengthError(message)
        waveform = waveform[:max_samples]
    return np.ascontiguousarray(waveform, dtype=np.float32), truncated


def _validate_audio_settings(sample_rate, seconds, policy):
    if sample_rate != 16000:
        raise ValueError("target_sample_rate must be 16000.")
    if not math.isfinite(seconds) or not 0 < seconds <= 30 or round(seconds * sample_rate) < 1:
        raise ValueError("max_audio_seconds must be in (0,30] and allow at least one sample.")
    if policy not in {"truncate", "skip", "raise"}:
        raise ValueError("overlength_policy must be truncate, skip, or raise.")


class _FrozenEncoder:
    def __init__(self, config: dict, section: str, *, expected_pooling: str = "masked_mean"):
        self.settings = dict(config[section])
        self.model_name = self.settings["model_name"]
        self.revision = self.settings["revision"]
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", self.revision):
            raise ValueError(f"{section}.revision must be a full 40-character commit SHA.")
        self.batch_size = int(self.settings["batch_size"])
        if self.batch_size < 1:
            raise ValueError(f"{section}.batch_size must be positive.")
        if not self.settings.get("freeze", True) or self.settings.get("pooling", "masked_mean") != expected_pooling:
            raise ValueError(f"Aligned encoders must be frozen and use {expected_pooling} pooling.")
        self.device = resolve_device(config.get("device", "auto"))
        precision = config.get("precision", "float16")
        if precision not in {"float16", "bfloat16", "float32"}:
            raise ValueError("precision must be float16, bfloat16, or float32.")
        self.dtype = getattr(torch, precision)
        self.use_autocast = (
            self.device.type == "cuda"
            and config.get("mixed_precision", True)
            and self.dtype != torch.float32
        )
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("precision=bfloat16 requires BF16 support on the selected CUDA device.")

    def _finish_loading(self, dimension: int):
        self.output_dim = int(dimension)
        if self.output_dim < 1:
            raise ValueError("Model output_dim must be positive.")
        expected = self.settings.get("output_dim", self.output_dim)
        if int(expected) != self.output_dim:
            raise ValueError(f"Configured output_dim={expected} differs from model dimension {self.output_dim}.")
        self.model.requires_grad_(False).eval()
        self.model.to(self.device)

    def _autocast(self):
        return torch.autocast("cuda", dtype=self.dtype) if self.use_autocast else nullcontext()

    def _pool(self, hidden, mask):
        pooled = masked_mean_pooling(hidden, mask)
        if pooled.shape != (hidden.shape[0], self.output_dim):
            raise ValueError(f"Expected pooled shape [B,{self.output_dim}], got {tuple(pooled.shape)}.")
        if not torch.isfinite(pooled).all():
            raise ValueError("Encoder produced non-finite pooled features.")
        return pooled.to(device="cpu", dtype=torch.float32)

    def _combine(self, batches):
        # Inference tensors cannot be saved for backward by a trainable projector.
        # Allocate ordinary output tensors even when the caller uses inference_mode.
        with torch.inference_mode(False):
            return torch.cat(batches, dim=0) if batches else torch.empty((0, self.output_dim), dtype=torch.float32)


def build_text_encoder(config: dict):
    """Dispatch only ViCLSR away from the existing masked-mean encoder."""
    if config["text_encoder"].get("family") == "viclsr":
        from .viclsr import ViCLSRTextEncoder

        return ViCLSRTextEncoder(config)
    return TextEncoder(config)


class TextEncoder(_FrozenEncoder):
    """HF AutoModel/tokenizer; PhoBERT alone uses underthesea word segmentation."""

    def __init__(self, config: dict):
        super().__init__(config, "text_encoder")
        from transformers import AutoModel, AutoTokenizer

        self.max_length = int(self.settings["max_length"])
        if self.max_length < 1:
            raise ValueError("text_encoder.max_length must be positive.")
        self.is_phobert = (
            "phobert" in self.model_name.lower()
            or str(self.settings.get("family", "")).lower() == "phobert"
        )
        self.preprocessor = None
        if self.is_phobert:
            from ..phobert_xlsr_pipeline.text_preprocessor import VietnameseTextPreprocessor

            cache_enabled = self.settings.get("cache_segmented_text", False)
            cache_directory = config.get("cache", {}).get("directory")
            if cache_enabled and not cache_directory:
                raise ValueError("cache.directory is required for cached PhoBERT segmentation.")
            self.preprocessor = VietnameseTextPreprocessor(
                use_word_segmentation=True,
                cache_segmented_text=cache_enabled,
                cache_path=Path(cache_directory or ".") / "segmented_text.json",
            )
        elif self.settings.get("use_word_segmentation", False):
            raise ValueError("Word segmentation is supported only for PhoBERT.")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        with torch.device("cpu"):
            self.model = AutoModel.from_pretrained(
                self.model_name, revision=self.revision, dtype=torch.float32
            )
        limits = [int(self.tokenizer.model_max_length)]
        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        if model_limit is not None:
            if getattr(self.model.config, "model_type", "") in {"roberta", "xlm-roberta"}:
                model_limit -= (getattr(self.model.config, "pad_token_id", None) or 0) + 1
            limits.append(int(model_limit))
        if self.is_phobert:
            limits.append(256)
        if self.max_length > min(limits):
            raise ValueError(f"text_encoder.max_length exceeds the supported limit {min(limits)}.")
        self._finish_loading(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> torch.Tensor:
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("TextEncoder.encode expects a list of strings.")
        self.model.eval()
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if self.preprocessor is not None:
                batch = self.preprocessor.preprocess_many([
                    unicodedata.normalize("NFC", text) for text in batch
                ])
            inputs = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length,
                return_attention_mask=True, return_tensors="pt",
            )
            inputs = {name: value.to(self.device) for name, value in inputs.items()}
            with self._autocast():
                hidden = self.model(**inputs, return_dict=True).last_hidden_state
            batches.append(self._pool(hidden, inputs["attention_mask"]))
        return self._combine(batches)


class SpeechEncoder(_FrozenEncoder):
    """XLS-R, MMS Vietnamese, or Whisper encoder-only frozen speech features.

    ``truncated_audio_count`` counts truncations in successful encode calls;
    failed batches do not increment it, so a row-wise retry does not double count.
    """

    def __init__(self, config: dict):
        super().__init__(config, "speech_encoder")
        from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2ForCTC, WhisperModel

        self.target_sample_rate = self.settings.get("target_sample_rate", 16000)
        self.max_audio_seconds = float(self.settings.get("max_audio_seconds", 30))
        self.overlength_policy = self.settings.get("overlength_policy", "raise")
        _validate_audio_settings(self.target_sample_rate, self.max_audio_seconds, self.overlength_policy)
        self.truncated_audio_count = 0
        name = self.model_name.lower()
        self.family = str(self.settings.get("family") or (
            "whisper" if "whisper" in name else "mms" if "mms" in name else "xlsr"
        )).lower()
        if self.family not in {"whisper", "mms", "xlsr"}:
            raise ValueError(f"Unsupported speech encoder family: {self.family}")
        if self.family == "mms" and self.settings.get("target_lang", "vie") != "vie":
            raise ValueError("MMS requires target_lang='vie'.")
        extractor_options = {"feature_size": 128, "chunk_length": 30} if self.family == "whisper" else {}
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_name, revision=self.revision, **extractor_options
        )
        if self.feature_extractor.sampling_rate != self.target_sample_rate:
            raise ValueError("Feature extractor sampling rate does not match target_sample_rate.")
        # Never put a full Whisper decoder or MMS CTC head on the GPU.
        with torch.device("cpu"):
            if self.family == "whisper":
                full_model = WhisperModel.from_pretrained(
                    self.model_name, revision=self.revision, dtype=torch.float32
                )
                self.model = full_model.encoder
                del full_model
            elif self.family == "mms":
                full_model = Wav2Vec2ForCTC.from_pretrained(
                    self.model_name, revision=self.revision, target_lang=None, dtype=torch.float32
                )
                # Automatic target_lang loading drops revision in HF tie_weights.
                full_model.load_adapter("vie", revision=self.revision)
                self.model = full_model.wav2vec2
                del full_model
            else:
                self.model = AutoModel.from_pretrained(
                    self.model_name, revision=self.revision, dtype=torch.float32
                )
        if self.family == "whisper":
            if (
                self.feature_extractor.feature_size != 128
                or self.feature_extractor.hop_length != 160
                or self.feature_extractor.n_samples != 480000
                or self.model.config.num_mel_bins != 128
                or self.model.config.max_source_positions != 1500
            ):
                raise ValueError("Whisper requires 128 mel bins and fixed 30-second (3000 mel/1500 encoder) frames.")
            dimension = self.model.config.d_model
        else:
            dimension = (
                self.model.config.output_hidden_size
                if getattr(self.model.config, "add_adapter", False)
                else self.model.config.hidden_size
            )
        self._finish_loading(dimension)

    @torch.inference_mode()
    def encode(self, audio_paths: list[str | Path]) -> torch.Tensor:
        self.model.eval()
        batches = []
        truncated_count = 0
        for start in range(0, len(audio_paths), self.batch_size):
            loaded = [load_audio(
                path, target_sample_rate=self.target_sample_rate,
                max_audio_seconds=self.max_audio_seconds, overlength_policy=self.overlength_policy,
            ) for path in audio_paths[start : start + self.batch_size]]
            waveforms = [waveform for waveform, _ in loaded]
            truncated_count += sum(truncated for _, truncated in loaded)
            if self.family == "whisper":
                pooled = self._encode_whisper(waveforms)
            else:
                pooled = self._encode_wav2vec2(waveforms)
            batches.append(pooled)
        result = self._combine(batches)
        self.truncated_audio_count += truncated_count
        return result

    def _encode_wav2vec2(self, waveforms):
        lengths = torch.tensor([len(waveform) for waveform in waveforms], device=self.device)
        frame_lengths = self.model._get_feat_extract_output_lengths(lengths)
        if torch.any(frame_lengths <= 0):
            raise ValueError("Audio is too short for the Wav2Vec2 convolutional encoder.")
        inputs = self.feature_extractor(
            waveforms, sampling_rate=self.target_sample_rate, padding=True,
            truncation=False, return_attention_mask=True, return_tensors="pt",
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with self._autocast():
            hidden = self.model(**inputs, return_dict=True).last_hidden_state
        return self._pool(hidden, lengths_to_mask(frame_lengths, hidden.shape[1]))

    def _encode_whisper(self, waveforms):
        inputs = self.feature_extractor(
            waveforms, sampling_rate=self.target_sample_rate, padding="max_length",
            max_length=480000, truncation=False, return_attention_mask=False, return_tensors="pt",
        )
        features = inputs["input_features"].to(self.device)
        if features.shape != (len(waveforms), 128, 3000):
            raise ValueError(f"Expected Whisper features [B,128,3000], got {tuple(features.shape)}.")
        with self._autocast():
            hidden = self.model(input_features=features, return_dict=True).last_hidden_state
        # Whisper ignores attention_mask. Pool only frames covering real audio:
        # ceil(samples / hop_length), followed by its stride-2 convolution.
        lengths = torch.tensor([len(waveform) for waveform in waveforms], device=hidden.device)
        frame_lengths = (lengths + 319) // 320
        return self._pool(hidden, lengths_to_mask(frame_lengths, hidden.shape[1]))
