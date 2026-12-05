from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import yaml

from KLTN.source.feature_pipelines.aligned_common.cache_store import cache_embeddings, load_merged
from KLTN.source.feature_pipelines.aligned_common.config import PIPELINES, load_config
from KLTN.source.feature_pipelines.aligned_common.encoders import AudioSkippedError


class FakeEncoder:
    def __init__(self, config, dim=6):
        self.output_dim = dim

    def encode(self, values):
        return torch.stack([torch.arange(self.output_dim).float() + len(str(v)) for v in values])


class AlignedCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = {
            "pipeline_name": "xlmr_whisper", "seed": 42, "device": "cpu",
            "data": {"raw_data_dir": str(root / "raw"), "split_files": {s: f"{s}.json" for s in ("train", "dev", "test")}, "missing_audio_policy": "raise"},
            "text_encoder": {"batch_size": 1, "model_name": PIPELINES["xlmr_whisper"][0], "revision": "a" * 40},
            "speech_encoder": {"batch_size": 1, "model_name": PIPELINES["xlmr_whisper"][1], "revision": "b" * 40},
            "projector": {"text_input_dim": "auto", "speech_input_dim": "auto"},
            "cache": {"directory": str(root / "cache"), "shard_size": 1},
        }
        raw = root / "raw"
        raw.mkdir()
        rows = [{"id": str(i), "premise": f"premise {i}", "hypothesis": f"hypothesis {i}", "gold_label": "entailment"} for i in range(3)]
        (raw / "train.json").write_text(json.dumps(rows), encoding="utf-8")
        for side, prefix in (("premise", "prem"), ("hypothesis", "hypo")):
            folder = raw / "train_audio" / f"{side}_audio"
            folder.mkdir(parents=True)
            for i in range(3):
                sf.write(folder / f"{prefix}_{i}_entailment.wav", np.zeros(800), 16000)

    def test_completed_cache_skips_model_and_different_dims_merge(self):
        cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        cache_embeddings(self.config, "train", "speech", encoder_factory=lambda c: FakeEncoder(c, 9))
        with patch(__name__ + ".FakeEncoder", side_effect=AssertionError("must not load")) as factory:
            cache_embeddings(self.config, "train", "text", encoder_factory=factory)
        cache = load_merged(self.config, "train")
        self.assertEqual(cache["premise_text_embeddings"].shape, (3, 6))
        self.assertEqual(cache["premise_speech_embeddings"].shape, (3, 9))
        self.assertEqual(cache["sample_indices"].tolist(), [0, 1, 2])

    def test_resume_retries_only_uncommitted_rows(self):
        class Interrupted(FakeEncoder):
            calls = 0

            def encode(self, values):
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError("interrupted")
                return super().encode(values)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            cache_embeddings(self.config, "train", "text", encoder_factory=Interrupted)
        manifest = cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        self.assertEqual(manifest["processed_indices"], [0, 1, 2])
        self.assertEqual(len(manifest["shards"]), 3)

    def test_revision_change_refuses_resume(self):
        cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        self.config["text_encoder"]["revision"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "Incompatible cache"):
            cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)

    def test_orphan_shard_after_interruption_is_rebuilt(self):
        from KLTN.source.feature_pipelines.aligned_common.utils import atomic_json_save

        def interrupted_save(payload, path):
            if payload.get("processed_indices"):
                raise RuntimeError("interrupted before manifest commit")
            atomic_json_save(payload, path)

        with patch("KLTN.source.feature_pipelines.aligned_common.cache_store.atomic_json_save", side_effect=interrupted_save):
            with self.assertRaisesRegex(RuntimeError, "manifest commit"):
                cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        orphan = Path(self.config["cache"]["directory"]) / "train/text/shard_000000.pt"
        self.assertTrue(orphan.exists())
        orphan.write_bytes(b"uncommitted")
        manifest = cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        self.assertEqual(manifest["processed_indices"], [0, 1, 2])
        self.assertEqual(len(manifest["shards"]), 3)

    def test_corrupt_shard_is_not_accepted(self):
        cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)
        path = Path(self.config["cache"]["directory"]) / "train/text/shard_000000.pt"
        path.write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            cache_embeddings(self.config, "train", "text", encoder_factory=FakeEncoder)

    def test_four_yaml_contracts(self):
        root = Path(__file__).resolve().parents[1]
        for name in PIPELINES:
            with self.subTest(pipeline=name):
                config = load_config(root / "configs" / f"{name}_pipeline.yaml", name)
                self.assertEqual(config["projector"]["output_dim"], 1024)
                self.assertEqual(config["speech_encoder"]["batch_size"], 1)

    def test_missing_explicit_audio_skip_is_accounted_in_both_caches(self):
        raw = Path(self.config["data"]["raw_data_dir"])
        rows = json.loads((raw / "train.json").read_text())
        rows[1]["premise_audio"] = str(raw / "missing.wav")
        (raw / "train.json").write_text(json.dumps(rows))
        self.config["data"]["missing_audio_policy"] = "skip"
        for modality in ("text", "speech"):
            manifest = cache_embeddings(self.config, "train", modality, encoder_factory=FakeEncoder)
            self.assertEqual(manifest["skipped_indices"], [1])
            self.assertEqual(manifest["processed_indices"], [0, 2])
        merged = load_merged(self.config, "train")
        self.assertEqual(merged["sample_indices"].tolist(), [0, 2])
        self.assertEqual(merged["skipped_indices"], [1])

    def test_overlength_skip_retries_rows_without_hiding_other_errors(self):
        class SkippingEncoder(FakeEncoder):
            def encode(self, values):
                if any("prem_1_" in str(value) for value in values):
                    raise AudioSkippedError("overlength")
                return super().encode(values)

        self.config["speech_encoder"]["batch_size"] = 3
        manifest = cache_embeddings(self.config, "train", "speech", encoder_factory=SkippingEncoder)
        self.assertEqual(manifest["skipped_indices"], [1])
        self.assertEqual(manifest["processed_indices"], [0, 2])
        self.assertEqual(len(manifest["errors"]), 1)

    def test_audio_content_change_rejects_speech_cache(self):
        cache_embeddings(self.config, "train", "speech", encoder_factory=FakeEncoder)
        path = Path(self.config["data"]["raw_data_dir"]) / "train_audio/premise_audio/prem_0_entailment.wav"
        sf.write(path, np.ones(800) * .1, 16000)
        with self.assertRaisesRegex(ValueError, "Incompatible cache"):
            cache_embeddings(self.config, "train", "speech", encoder_factory=FakeEncoder)

    def test_training_yaml_sources_resolve_without_trainer_changes(self):
        from KLTN.source.training.trainer import resolve_feature_source_paths

        root = Path(__file__).resolve().parents[1]
        count = 0
        for path in (root / "configs").glob("*.yaml"):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            if "model_name" not in config:
                continue
            count += 1
            self.assertTrue({"sonar", "phobert_xlsr", *PIPELINES} <= set(config["feature_sources"]))
            for source in PIPELINES:
                selected, paths = resolve_feature_source_paths(config, feature_source=source)
                self.assertEqual(selected, source)
                for split, feature_path in paths.items():
                    self.assertEqual(feature_path, root.parent / "Features" / source / f"{split}.pt")
        self.assertEqual(count, 11)


if __name__ == "__main__":
    unittest.main()
