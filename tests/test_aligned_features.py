import copy
import json
import unittest
from pathlib import Path

import torch

from KLTN.source.feature_pipelines.aligned_common.alignment import train_alignment
from KLTN.source.feature_pipelines.aligned_common.cache_store import cache_embeddings
from KLTN.source.feature_pipelines.aligned_common.config import PIPELINES
from KLTN.source.feature_pipelines.aligned_common.features import extract_features, validate_features
from KLTN.source.feature_pipelines.aligned_common.projectors import build_projector_pair
from KLTN.source.training.feature_dataset import FeatureTensorDataset, FeatureBatchCollator
from KLTN.source.tests import test_aligned_cache as fixtures

FakeEncoder = fixtures.FakeEncoder


class AlignedFeatureTests(unittest.TestCase):
    def setUp(self):
        fixtures.AlignedCacheTests.setUp(self)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        root = Path(self.temp.name)
        raw = root / "raw"
        records = json.loads((raw / "train.json").read_text())
        for split in ("dev", "test"):
            rows = copy.deepcopy(records)
            for row in rows:
                for side, prefix in (("premise", "prem"), ("hypothesis", "hypo")):
                    row[f"{side}_audio"] = str(raw / "train_audio" / f"{side}_audio" / f"{prefix}_{row['id']}_entailment.wav")
            (raw / f"{split}.json").write_text(json.dumps(rows))
            for side in ("premise", "hypothesis"):
                (raw / f"{split}_audio" / f"{side}_audio").mkdir(parents=True)
        self.config.update({"alignment": {"batch_size": 2, "epochs": 1, "patience": 1, "temperature": .07, "learning_rate": .0001, "weight_decay": .0001},
                            "checkpoint": {"directory": str(root / "checkpoint")}, "output": {"directory": str(root / "features")}})
        self.config["projector"].update(hidden_dim=8, output_dim=1024, dropout=0.)

    def test_all_four_pipelines_cache_alignment_feature_roundtrip(self):
        for name, models in PIPELINES.items():
            with self.subTest(pipeline=name):
                config = copy.deepcopy(self.config)
                config["pipeline_name"] = name
                for section in ("cache", "checkpoint", "output"):
                    config[section]["directory"] += "/" + name
                config["text_encoder"]["model_name"], config["speech_encoder"]["model_name"] = models
                for split in ("train", "dev", "test"):
                    cache_embeddings(config, split, "text", encoder_factory=FakeEncoder)
                    cache_embeddings(config, split, "speech", encoder_factory=lambda c: FakeEncoder(c, 9))
                train_alignment(config)
                for split in ("train", "dev", "test"):
                    path = extract_features(config, split)
                    ds = FeatureTensorDataset(path)
                    batch = FeatureBatchCollator()([ds[0], ds[1]])
                    self.assertEqual(batch["features"].shape, (2, 4, 4096))
                    self.assertEqual(len(ds), 3)
                self.assertEqual(validate_features(config)["status"], "passed")
                with self.assertRaises(FileExistsError):
                    extract_features(config, "test")
                metadata = Path(config["output"]["directory"]) / "metadata.json"
                payload = json.loads(metadata.read_text())
                payload["projector_sha256"] = "wrong"
                metadata.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "validation failed"):
                    validate_features(config)

    def test_independent_projectors_backward(self):
        text, speech = build_projector_pair(text_input_dim=6, speech_input_dim=9, hidden_dim=8)
        u, v = text(torch.randn(3, 6)), speech(torch.randn(3, 9))
        self.assertEqual(u.shape, (3, 1024))
        (u - v).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in text.parameters()))
        self.assertTrue(all(p.grad is not None for p in speech.parameters()))


if __name__ == "__main__":
    unittest.main()
