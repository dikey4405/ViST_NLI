"""Encoder contracts without downloading pretrained weights."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch
from torch import nn

from KLTN.source.feature_pipelines.aligned_common.config import PIPELINES, load_config
from KLTN.source.feature_pipelines.aligned_common.encoders import (
    AudioOverlengthError, AudioSkippedError, SpeechEncoder, TextEncoder, load_audio,
)
from KLTN.source.feature_pipelines.aligned_common.pooling import lengths_to_mask, masked_mean_pooling


class FakeModel(nn.Module):
    def __init__(self, family, dimension):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))
        self.family = family
        self.config = SimpleNamespace(
            hidden_size=dimension, d_model=dimension, max_position_embeddings=514,
            model_type="xlm-roberta", pad_token_id=1, num_mel_bins=128,
            max_source_positions=1500, add_adapter=False,
        )

    def _get_feat_extract_output_lengths(self, lengths):
        return (lengths + 319) // 320

    def forward(self, input_features=None, input_values=None, input_ids=None, **kwargs):
        if input_features is not None:
            batch, frames = input_features.shape[0], 1500
        elif input_values is not None:
            batch, frames = input_values.shape[0], (input_values.shape[1] + 319) // 320
        else:
            batch, frames = input_ids.shape
        hidden = torch.arange(frames).float()[None, :, None].expand(batch, -1, self.config.hidden_size)
        return SimpleNamespace(last_hidden_state=hidden * self.anchor)


class FakeExtractor:
    sampling_rate = 16000
    feature_size = 128
    hop_length = 160
    n_samples = 480000

    def __init__(self, whisper=False):
        self.whisper = whisper

    def __call__(self, waveforms, **kwargs):
        if self.whisper:
            return {"input_features": torch.zeros(len(waveforms), 128, 3000)}
        longest = max(map(len, waveforms))
        return {
            "input_values": torch.zeros(len(waveforms), longest),
            "attention_mask": lengths_to_mask(torch.tensor(list(map(len, waveforms))), longest),
        }


class FakeTokenizer:
    model_max_length = 512

    def __init__(self):
        self.seen = []

    def __call__(self, texts, **kwargs):
        self.seen.extend(texts)
        return {"input_ids": torch.zeros(len(texts), 3, dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 0]]).expand(len(texts), -1)}


class AlignedEncoderTests(unittest.TestCase):
    def config(self, name):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}_pipeline.yaml")
        config["device"] = "cpu"
        config["text_encoder"]["cache_segmented_text"] = False
        config["speech_encoder"]["batch_size"] = 2
        return config

    def test_text_encoders_dimensions_padding_and_frozen(self):
        for name in PIPELINES:
            if name == "viclsr_xlsr":
                continue  # Its pretrained CLS/MLP recipe has dedicated tests.
            with self.subTest(pipeline=name):
                config = self.config(name)
                tokenizer = FakeTokenizer()
                model = FakeModel("text", 7)
                api = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                                      AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)))
                with patch.dict(sys.modules, {"transformers": api}):
                    encoder = TextEncoder(config)
                    output = encoder.encode(["da_phan_doan", "van_ban"])
                self.assertEqual(encoder.output_dim, 7)
                self.assertEqual(output.shape, (2, 7))
                self.assertTrue(torch.equal(output, torch.full((2, 7), .5)))
                self.assertEqual(output.dtype, torch.float32)
                self.assertFalse(output.is_inference())
                self.assertFalse(output.requires_grad)
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                self.assertEqual(encoder.preprocessor is not None, name == "phobert_mms")
                self.assertEqual(tokenizer.seen, ["da_phan_doan", "van_ban"])
                self.assertEqual(api.AutoModel.from_pretrained.call_args.kwargs["revision"], config["text_encoder"]["revision"])

    def test_speech_families_pool_real_frames_and_pin_vie_adapter(self):
        for name in PIPELINES:
            with self.subTest(pipeline=name):
                config = self.config(name)
                whisper = "whisper" in name
                model = FakeModel("speech", 9)
                full = SimpleNamespace(encoder=model, wav2vec2=model, load_adapter=Mock())
                api = SimpleNamespace(
                    AutoFeatureExtractor=SimpleNamespace(from_pretrained=Mock(return_value=FakeExtractor(whisper))),
                    AutoModel=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                    WhisperModel=SimpleNamespace(from_pretrained=Mock(return_value=full)),
                    Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=Mock(return_value=full)),
                )
                def audio(path, **kwargs):
                    return np.zeros(640 if path == "short" else 1280, dtype=np.float32), False

                with patch.dict(sys.modules, {"transformers": api}), patch(
                    "KLTN.source.feature_pipelines.aligned_common.encoders.load_audio", side_effect=audio,
                ):
                    encoder = SpeechEncoder(config)
                    output = encoder.encode(["short", "long"])
                    self.assertEqual(encoder.encode([]).shape, (0, 9))
                self.assertEqual(output.shape, (2, 9))
                self.assertTrue(torch.equal(output[0], torch.full((9,), .5)))
                self.assertTrue(torch.equal(output[1], torch.full((9,), 1.5)))
                self.assertFalse(output.requires_grad)
                self.assertFalse(output.is_inference())
                self.assertIs(encoder.model, model)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                if name == "phobert_mms":
                    full.load_adapter.assert_called_once_with("vie", revision=config["speech_encoder"]["revision"])
                else:
                    full.load_adapter.assert_not_called()

    def test_phobert_uses_existing_segmentation(self):
        config = self.config("phobert_mms")
        tokenizer = FakeTokenizer()
        api = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=Mock(return_value=FakeModel("text", 7))),
                              AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)))
        segment = Mock(return_value="xin_chao")
        with patch.dict(sys.modules, {"transformers": api, "underthesea": SimpleNamespace(word_tokenize=segment)}):
            TextEncoder(config).encode(["xin chao", "da_phan_doan"])
        segment.assert_called_once_with("xin chao", format="text")
        self.assertEqual(tokenizer.seen, ["xin_chao", "da_phan_doan"])

    def test_pooling_handles_padding_and_mixed_precision(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            hidden = torch.tensor([[[2., 4.], [4., 8.], [float("nan"), float("inf")]]], dtype=dtype)
            result = masked_mean_pooling(hidden, torch.tensor([[1, 1, 0]]))
            self.assertTrue(torch.equal(result, torch.tensor([[3., 6.]])))
            self.assertEqual(result.dtype, torch.float32)
        with self.assertRaises(ValueError):
            masked_mean_pooling(torch.ones(1, 3, 2), torch.zeros(1, 3))
        with self.assertRaises(ValueError):
            lengths_to_mask(torch.tensor([0]), 3)
        with self.assertRaises(ValueError):
            lengths_to_mask(torch.tensor([4]), 3)

    def test_audio_resampling_downmix_and_duration_policies(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            sf.write(path, np.ones((4800, 2), dtype=np.float32) * .2, 48000)
            original = path.read_bytes()
            waveform, truncated = load_audio(path)
            self.assertEqual(waveform.shape, (1600,))
            self.assertFalse(truncated)
            self.assertTrue(np.isfinite(waveform).all())
            waveform, truncated = load_audio(path, max_audio_seconds=.05, overlength_policy="truncate")
            self.assertEqual(waveform.shape, (800,))
            self.assertTrue(truncated)
            with self.assertRaises(AudioSkippedError):
                load_audio(path, max_audio_seconds=.05, overlength_policy="skip")
            with self.assertRaises(AudioOverlengthError):
                load_audio(path, max_audio_seconds=.05, overlength_policy="raise")
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_revision_rejected_before_loading(self):
        config = copy.deepcopy(self.config("xlmr_whisper"))
        config["text_encoder"]["revision"] = "main"
        with self.assertRaisesRegex(ValueError, "commit SHA"):
            TextEncoder(config)


if __name__ == "__main__":
    unittest.main()
