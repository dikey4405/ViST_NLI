"""Mock contracts by default; real pretrained inference is explicitly opt-in."""

from __future__ import annotations

import copy
import gc
import json
import os
import platform
import runpy
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from KLTN.source.feature_pipelines.aligned_common.cache_identity import fingerprint
from KLTN.source.feature_pipelines.aligned_common.cache_store import cache_embeddings, load_merged, raw_dataset
from KLTN.source.feature_pipelines.aligned_common.config import load_config
from KLTN.source.feature_pipelines.aligned_common.encoders import build_text_encoder
from KLTN.source.feature_pipelines.aligned_common.projectors import build_projector_pair
from KLTN.source.feature_pipelines.aligned_common.viclsr import ViCLSRTextEncoder
from KLTN.source.tests import test_aligned_features as feature_fixtures
from KLTN.source.training.feature_dataset import FeatureBatchCollator, FeatureTensorDataset

SOURCE = Path(__file__).resolve().parents[1]
CONFIG_PATH = SOURCE / "configs/viclsr_xlsr_pipeline.yaml"
REVISION = "f12baf4eb088cb6ddfa2eaf43ca7bfbca0942305"
COMMON = "KLTN.source.feature_pipelines.aligned_common"
PACKAGE = "KLTN.source.feature_pipelines.viclsr_xlsr_pipeline"


def config():
    value = load_config(CONFIG_PATH, "viclsr_xlsr")
    value["device"] = "cpu"
    return value


class FakeBackbone(nn.Module):
    def __init__(self, settings, add_pooling_layer=False):
        super().__init__()
        assert not add_pooling_layer
        self.config = settings
        self.anchor = nn.Parameter(torch.linspace(-1, 1, 1024))

    def forward(self, input_ids, attention_mask=None):
        hidden = self.anchor[None, None, :] + input_ids[:, :, None].float()
        return SimpleNamespace(last_hidden_state=hidden)


class FakeTokenizer:
    model_max_length = 512

    def __call__(self, texts, **kwargs):
        lengths = [min(len(text) + 2, kwargs["max_length"]) for text in texts]
        ids = torch.zeros(len(texts), max(lengths), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, (text, length) in enumerate(zip(texts, lengths)):
            ids[i, :length] = torch.arange(length)
            ids[i, 0] = len(text) % 17 + 1
            mask[i, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}


def pretrained_state():
    return {
        "roberta.anchor": torch.linspace(-2, 2, 1024),
        "roberta.embeddings.position_ids": torch.arange(514).unsqueeze(0),
        "mlp.dense.weight": torch.diag(torch.linspace(.5, 1.5, 1024)),
        "mlp.dense.bias": torch.linspace(1, -1, 1024),
    }


@contextmanager
def fake_hf(state=None):
    settings = SimpleNamespace(hidden_size=1024, max_position_embeddings=514, pad_token_id=1)
    api = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=FakeTokenizer())),
        XLMRobertaConfig=SimpleNamespace(from_pretrained=Mock(return_value=settings)),
        XLMRobertaModel=Mock(side_effect=FakeBackbone),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pytorch_model.bin"
        torch.save(pretrained_state() if state is None else state, path)
        download = Mock(return_value=str(path))
        with patch.dict(sys.modules, {"transformers": api, "huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            yield api, download


class ViCLSRTextEncoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_pinned_config_and_unchanged_alignment_and_speech(self):
        current = config()
        original = load_config(SOURCE / "configs/infoxlm_xlsr_pipeline.yaml")
        self.assertEqual(current["text_encoder"]["revision"], REVISION)
        self.assertEqual(current["speech_encoder"]["revision"], "1a640f32ac3e39899438a2931f9924c02f080a54")
        for section in ("speech_encoder", "alignment", "projector", "pair_feature", "data"):
            self.assertEqual(current[section], original[section])
        self.assertEqual(current["text_encoder"]["batch_size"], 4)
        self.assertEqual(current["text_encoder"]["max_length"], 256)

    def test_exact_pretrained_backbone_head_and_recipe(self):
        state = pretrained_state()
        with fake_hf(state) as (api, download), patch(COMMON + ".viclsr.torch.load", wraps=torch.load) as loader:
            encoder = build_text_encoder(config())
            result = encoder.encode(["xin chao", "van ban dai hon"])
        self.assertIsInstance(encoder, ViCLSRTextEncoder)
        self.assertTrue(torch.equal(encoder.model.anchor, state["roberta.anchor"]))
        self.assertTrue(torch.equal(encoder.model.mlp.weight, state["mlp.dense.weight"]))
        self.assertTrue(torch.equal(encoder.model.mlp.bias, state["mlp.dense.bias"]))
        tokens = FakeTokenizer()(["xin chao", "van ban dai hon"], max_length=256)
        cls = state["roberta.anchor"][None] + tokens["input_ids"][:, :1].float()
        reference = F.normalize(F.linear(cls, state["mlp.dense.weight"], state["mlp.dense.bias"]), dim=-1)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        mean = encoder.model(**tokens).last_hidden_state.mean(dim=1)
        self.assertFalse(torch.allclose(result, F.normalize(encoder.model.mlp(mean), dim=-1)))
        for factory in (api.AutoTokenizer.from_pretrained, api.XLMRobertaConfig.from_pretrained, download):
            self.assertEqual(factory.call_args.kwargs["revision"], REVISION)
            self.assertNotIn("trust_remote_code", factory.call_args.kwargs)
        download.assert_called_once_with("huynhtin/ViCLSR", filename="pytorch_model.bin", revision=REVISION)
        self.assertEqual(loader.call_args.kwargs, {"map_location": "cpu", "weights_only": True, "mmap": True})
        self.assertFalse(api.XLMRobertaModel.call_args.kwargs["add_pooling_layer"])

    def test_frozen_fp32_ordinary_output_and_projector_backward(self):
        with fake_hf():
            encoder = ViCLSRTextEncoder(config())
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                result = encoder.encode(["mot", "hai"])
            self.assertEqual(encoder.encode([]).shape, (0, 1024))
        self.assertEqual(result.shape, (2, 1024))
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result.device.type, "cpu")
        self.assertFalse(result.is_inference())
        self.assertFalse(result.requires_grad)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result.norm(dim=-1), torch.ones(2))
        self.assertFalse(encoder.model.training)
        self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
        text, speech = build_projector_pair(text_input_dim=1024, speech_input_dim=1024, hidden_dim=8)
        (text(result) - speech(torch.randn_like(result))).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in text.parameters()))
        self.assertTrue(all(p.grad is not None for p in speech.parameters()))
        self.assertTrue(all(p.grad is None for p in encoder.model.parameters()))

    def test_batch_padding_does_not_change_embedding(self):
        with fake_hf():
            encoder = ViCLSRTextEncoder(config())
            alone = encoder.encode(["ngan"])[0]
            padded = encoder.encode(["ngan", "van ban " * 100])[0]
        torch.testing.assert_close(alone, padded)

    def test_installed_transformers_backbone_roundtrip_without_download(self):
        from transformers import XLMRobertaConfig, XLMRobertaModel

        # Small synthetic architecture tests HF key mapping, not pretrained accuracy.
        settings = XLMRobertaConfig(
            vocab_size=32, hidden_size=1024, num_hidden_layers=1,
            num_attention_heads=16, intermediate_size=32, max_position_embeddings=514,
        )
        reference_model = XLMRobertaModel(settings, add_pooling_layer=False).eval()
        state = {f"roberta.{key}": value for key, value in reference_model.state_dict().items()}
        state.update({key: value for key, value in pretrained_state().items() if key != "roberta.anchor"})
        with fake_hf(state) as (api, _):
            api.XLMRobertaConfig.from_pretrained.return_value = settings
            api.XLMRobertaModel.side_effect = XLMRobertaModel
            encoder = ViCLSRTextEncoder(config())
            actual = encoder.encode(["xin chao", "chao"])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                outer_autocast = encoder.encode(["xin chao", "chao"])
        tokens = FakeTokenizer()(["xin chao", "chao"], max_length=256)
        with torch.inference_mode():
            cls = reference_model(**tokens).last_hidden_state[:, 0, :]
            expected = F.normalize(F.linear(cls, state["mlp.dense.weight"], state["mlp.dense.bias"]), dim=-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(outer_autocast, actual, rtol=0, atol=0)

    def test_invalid_checkpoint_rejected_without_fallback(self):
        cases = (
            ("missing backbone", lambda s: s.pop("roberta.anchor"), "backbone keys"),
            ("extra backbone", lambda s: s.update({"roberta.pooler.dense.weight": torch.ones(1)}), "backbone keys"),
            ("backbone shape", lambda s: s.update({"roberta.anchor": torch.ones(3)}), "shape"),
            ("missing head weight", lambda s: s.pop("mlp.dense.weight"), "Missing pretrained"),
            ("missing head bias", lambda s: s.pop("mlp.dense.bias"), "Missing pretrained"),
            ("head shape", lambda s: s.update({"mlp.dense.weight": torch.ones(3, 3)}), "shape"),
            ("head nan", lambda s: s["mlp.dense.bias"].fill_(float("nan")), "NaN/Inf"),
            ("backbone inf", lambda s: s["roberta.anchor"].fill_(float("inf")), "NaN/Inf"),
            ("head integer", lambda s: s.update({"mlp.dense.bias": torch.ones(1024, dtype=torch.long)}), "floating point"),
            ("legacy buffer", lambda s: s["roberta.embeddings.position_ids"].zero_(), "legacy"),
            ("unknown head", lambda s: s.update({"other.weight": torch.ones(1)}), "Unexpected"),
        )
        for name, mutate, error in cases:
            with self.subTest(case=name):
                state = pretrained_state()
                mutate(state)
                with fake_hf(state), self.assertRaisesRegex(ValueError, error):
                    ViCLSRTextEncoder(config())

    def test_zero_and_nonfinite_sentence_vectors_rejected(self):
        with fake_hf():
            encoder = ViCLSRTextEncoder(config())
            with torch.no_grad():
                encoder.model.mlp.weight.zero_()
                encoder.model.mlp.bias.zero_()
            with self.assertRaisesRegex(ValueError, "zero-norm"):
                encoder.encode(["text"])
            with torch.no_grad():
                encoder.model.mlp.bias.fill_(float("inf"))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                encoder.encode(["text"])

    def test_invalid_settings_fail_before_model_loading(self):
        cases = {"revision": "main", "family": "roberta", "pooling": "masked_mean", "freeze": False,
                 "use_word_segmentation": True, "cache_segmented_text": True, "padding_side": "left",
                 "checkpoint_file": "optimizer.pt", "pretrained_mlp": {"activation": "tanh"}}
        for key, value in cases.items():
            with self.subTest(key=key), fake_hf() as (api, download):
                current = config()
                current["text_encoder"][key] = value
                with self.assertRaises(ValueError):
                    ViCLSRTextEncoder(current)
                api.XLMRobertaModel.assert_not_called()
                download.assert_not_called()

    def test_invalid_length_dimension_and_input(self):
        with fake_hf() as (api, _):
            current = config()
            current["text_encoder"]["max_length"] = 513
            with self.assertRaisesRegex(ValueError, "max_length"):
                ViCLSRTextEncoder(current)
            api.XLMRobertaConfig.from_pretrained.return_value.hidden_size = 768
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                ViCLSRTextEncoder(config())
        with fake_hf():
            encoder = ViCLSRTextEncoder(config())
            with self.assertRaises(TypeError):
                encoder.encode([None])

    def test_t4_rejects_emulated_bf16_before_loading(self):
        current = config()
        current.update(device="cuda", precision="bfloat16")
        with patch(COMMON + ".encoders.resolve_device", return_value=torch.device("cuda:0")), patch(
            "torch.cuda.device", return_value=nullcontext(),
        ), patch("torch.cuda.is_bf16_supported", return_value=True), patch(
            "torch.cuda.get_device_capability", return_value=(7, 5),
        ), fake_hf() as (_, download):
            with self.assertRaisesRegex(ValueError, "native BF16"):
                ViCLSRTextEncoder(current)
            download.assert_not_called()

    def test_common_factory_preserves_legacy_encoder_path_and_public_exports(self):
        from KLTN.source.feature_pipelines.viclsr_xlsr_pipeline.text_encoder import TextEncoder
        from KLTN.source.feature_pipelines.viclsr_xlsr_pipeline.speech_encoder import SpeechEncoder
        from KLTN.source.feature_pipelines.aligned_common.encoders import SpeechEncoder as CommonSpeechEncoder

        self.assertIs(TextEncoder, ViCLSRTextEncoder)
        self.assertIs(SpeechEncoder, CommonSpeechEncoder)
        legacy = load_config(SOURCE / "configs/infoxlm_xlsr_pipeline.yaml")
        with patch(COMMON + ".encoders.TextEncoder") as factory:
            self.assertIs(build_text_encoder(legacy), factory.return_value)
            factory.assert_called_once_with(legacy)


class ViCLSRPipelineTests(unittest.TestCase):
    def setUp(self):
        feature_fixtures.AlignedFeatureTests.setUp(self)
        original = self.config
        self.config = config()
        for section in ("data", "cache", "checkpoint", "output", "alignment", "projector"):
            self.config[section].update(original[section])
        self.config["text_encoder"]["batch_size"] = 1
        self.config["speech_encoder"]["batch_size"] = 1
        self.yaml_path = Path(self.temp.name) / "pipeline.yaml"
        self.yaml_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")

    def cli(self, name, *arguments):
        with patch.object(sys, "argv", [name, "--config", str(self.yaml_path), *arguments]):
            runpy.run_module(f"{PACKAGE}.{name}", run_name="__main__")

    def test_cli_cache_alignment_extract_validate_and_six_models(self):
        from KLTN.source.training.model_factory import build_model
        from KLTN.source.training.trainer import resolve_feature_source_paths

        with fake_hf(), patch(COMMON + ".encoders.SpeechEncoder", side_effect=lambda c: feature_fixtures.FakeEncoder(c, 1024)), patch(
            COMMON + ".encoders.build_text_encoder", wraps=build_text_encoder,
        ) as factory:
            for split in ("train", "dev", "test"):
                self.cli("cache_embeddings", "--split", split, "--modality", "all")
            self.assertEqual(factory.call_count, 3)
            self.cli("cache_embeddings", "--split", "train", "--modality", "all")
            self.assertEqual(factory.call_count, 3)
        self.cli("train_alignment")
        for split in ("train", "dev", "test"):
            self.cli("extract_features", "--split", split)
        self.cli("validate_features", "--splits", "train", "dev", "test")
        output = Path(self.config["output"]["directory"])
        report = json.loads((output / "validation_report.json").read_text())
        self.assertEqual(report["status"], "passed")
        rows = torch.load(output / "test.pt", weights_only=True)
        self.assertEqual([r["id"] for r in rows], ["0", "1", "2"])
        self.assertEqual([r["sample_index"] for r in rows], [0, 1, 2])
        self.assertTrue(all(r["label"] == "entailment" for r in rows))
        self.assertEqual(list(rows[0]["features"]), ["text_text", "text_speech", "speech_text", "speech_speech"])
        for row in rows:
            for feature in row["features"].values():
                self.assertEqual(feature.shape, (4096,))
                self.assertEqual(feature.dtype, torch.float32)
                u, v, difference, product = feature.chunk(4)
                torch.testing.assert_close(difference, (u - v).abs())
                torch.testing.assert_close(product, u * v)
        dataset = FeatureTensorDataset(output / "test.pt")
        batch = FeatureBatchCollator()([dataset[0], dataset[1]])
        self.assertEqual(batch["features"].shape, (2, 4, 4096))
        for name in ("dense_ffn_mean", "dense_ffn_attention", "dense_ffn_full", "conventional_moe", "fine_grained_moe", "deepseek_moe"):
            with self.subTest(model=name):
                settings = yaml.safe_load((SOURCE / "configs" / f"{name}.yaml").read_text())
                selected, paths = resolve_feature_source_paths(settings, feature_source="viclsr_xlsr")
                self.assertEqual(selected, "viclsr_xlsr")
                self.assertEqual(paths["test"], SOURCE.parent / "Features/viclsr_xlsr/test.pt")
                settings.update(hidden_dim=8, expert_ffn_dim=16, num_routed_experts=2, routed_top_k=2,
                                num_shared_experts=int(name == "deepseek_moe"), alignment_hidden_dim=8)
                model = build_model(settings).eval()
                model(batch["features"])["logits"].sum().backward()
                del model

    def test_new_cache_resume_and_fingerprint_head_recipe(self):
        class Interrupted(feature_fixtures.FakeEncoder):
            def __init__(self, settings):
                super().__init__(settings, 1024)
                self.calls = 0

            def encode(self, values):
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError("interrupted")
                return super().encode(values)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            cache_embeddings(self.config, "train", "text", encoder_factory=Interrupted)
        factory = lambda c: feature_fixtures.FakeEncoder(c, 1024)
        manifest = cache_embeddings(self.config, "train", "text", encoder_factory=factory)
        self.assertEqual(manifest["processed_indices"], [0, 1, 2])
        self.assertEqual(len(manifest["shards"]), 3)
        cache_embeddings(self.config, "train", "speech", encoder_factory=factory)
        self.assertEqual(load_merged(self.config, "train")["premise_text_embeddings"].shape, (3, 1024))
        dataset = raw_dataset(self.config, "train")
        original = fingerprint(self.config, "train", "text", dataset)
        for key, value in (("revision", "b" * 40), ("pooling", "masked_mean"), ("padding_side", "left"),
                           ("pretrained_mlp", {"weight_key": "other.weight"})):
            changed = copy.deepcopy(self.config)
            changed["text_encoder"][key] = value
            self.assertNotEqual(fingerprint(changed, "train", "text", dataset), original)
            with self.assertRaisesRegex(ValueError, "Incompatible cache"):
                cache_embeddings(changed, "train", "text", encoder_factory=factory)

    def test_invalid_yaml_recipe_and_cache_collision(self):
        original = copy.deepcopy(self.config)
        for section, key, value in (("text_encoder", "pooling", "masked_mean"),
                                    ("text_encoder", "family", "roberta"),
                                    ("text_encoder", "revision", "main"),
                                    ("text_encoder", "pretrained_mlp", {"activation": "gelu"}),
                                    ("speech_encoder", "pooling", "cls_mlp_l2"),
                                    ("cache", "directory", str(SOURCE.parent / "caches/infoxlm_xlsr"))):
            current = copy.deepcopy(original)
            current[section][key] = value
            self.yaml_path.write_text(yaml.safe_dump(current), encoding="utf-8")
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                load_config(self.yaml_path)

    def test_all_training_yamls_register_new_source(self):
        from KLTN.source.training.trainer import resolve_feature_source_paths

        count = 0
        for path in (SOURCE / "configs").glob("*.yaml"):
            settings = yaml.safe_load(path.read_text(encoding="utf-8"))
            if "feature_sources" not in settings:
                continue
            count += 1
            self.assertNotEqual(settings.get("feature_source"), "viclsr_xlsr")
            _, paths = resolve_feature_source_paths(settings, feature_source="viclsr_xlsr")
            for split in ("train", "dev", "test"):
                self.assertEqual(paths[split], SOURCE.parent / "Features/viclsr_xlsr" / f"{split}.pt")
        self.assertEqual(count, 11)


@unittest.skipUnless(os.environ.get("RUN_VICLSR_SMOKE") == "1", "Opt-in real pretrained encoders; requires model downloads and dataset audio")
class RealEncoderSmokeTests(unittest.TestCase):
    def test_pretrained_text_and_speech_sequential_inference(self):
        import transformers
        from KLTN.source.feature_pipelines.aligned_common.encoders import SpeechEncoder

        self.assertEqual(transformers.__version__, "5.16.1", "Acceptance smoke test targets Transformers 5.16.1; do not silently change dependencies.")
        current = load_config(CONFIG_PATH)
        dataset = raw_dataset(current, "train")
        self.assertGreater(len(dataset), 0)
        first = dataset[0]
        texts = [first["input_pairs"]["text_text"][side] for side in ("premise", "hypothesis")]
        paths = [first["input_pairs"]["speech_speech"][side] for side in ("premise", "hypothesis")]
        self.assertTrue(all(Path(p).is_file() for p in paths))
        print(json.dumps({"python": platform.python_version(), "torch": torch.__version__,
                          "transformers": transformers.__version__, "cuda": torch.version.cuda,
                          "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                          "capability": torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
                          "text_revision": current["text_encoder"]["revision"],
                          "speech_revision": current["speech_encoder"]["revision"]}))
        encoder = ViCLSRTextEncoder(current)
        text_embeddings = encoder.encode(texts)
        print(f"text_device={encoder.device} autocast={encoder.use_autocast} dtype={encoder.dtype} attention={encoder.model.config._attn_implementation}")
        self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
        torch.testing.assert_close(text_embeddings.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(encoder.encode(texts[:1])[0], text_embeddings[0], atol=2e-3, rtol=2e-3)
        with torch.inference_mode():
            tokens = encoder.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            tokens = {k: v.to(encoder.device) for k, v in tokens.items()}
            with encoder._autocast():
                cls = encoder.model(**tokens).last_hidden_state[:, 0, :]
            reference = F.normalize(F.linear(cls.float(), encoder.model.mlp.weight, encoder.model.mlp.bias), dim=-1).cpu()
        torch.testing.assert_close(text_embeddings, reference)
        del encoder, tokens, cls, reference
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        encoder = SpeechEncoder(current)
        speech_embeddings = encoder.encode(paths)
        self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for value in (text_embeddings, speech_embeddings):
            self.assertEqual(value.shape, (2, 1024))
            self.assertEqual(value.dtype, torch.float32)
            self.assertEqual(value.device.type, "cpu")
            self.assertFalse(value.is_inference())
            self.assertTrue(torch.isfinite(value).all())
        text, speech = build_projector_pair(text_input_dim=1024, speech_input_dim=1024, hidden_dim=16)
        (text(text_embeddings) - speech(speech_embeddings)).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in text.parameters()))
        self.assertTrue(all(p.grad is not None for p in speech.parameters()))


if __name__ == "__main__":
    unittest.main()
