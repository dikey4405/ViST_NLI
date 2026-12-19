# MoE_NLI_Multimodal
Vietnamese Text-Speech Multimodal Natural Language Inference

## Pipeline boundaries

All feature pipelines save the same per-sample interface: four ordered
`4096`-dimensional pair features for `text_text`, `text_speech`, `speech_text`,
and `speech_speech`. They do not train an MoE classifier.

`phobert_xlsr_pipeline/train_alignment.py` trains only the modality-specific
text and speech projectors used before pair-feature extraction. It does not
replace or duplicate the MoE trainer.

All saved-feature model training is implemented in `source/training`. A run
loads exactly one configured feature source and never loads SONAR, PhoBERT, or
XLS-R encoders.

## Additional aligned pipelines

Four independent configurations use thin entry points backed by
`feature_pipelines/aligned_common`. Each package delegates configuration loading,
encoder classes, and the cache/align/extract/validate stages to that shared
implementation; the original pipelines remain independent.

| Feature source | Text model | Speech model | Configuration |
| --- | --- | --- | --- |
| `xlmr_whisper` | `FacebookAI/xlm-roberta-base` | `openai/whisper-large-v3` | `configs/xlmr_whisper_pipeline.yaml` |
| `phobert_mms` | `vinai/phobert-large` | `facebook/mms-1b-all` | `configs/phobert_mms_pipeline.yaml` |
| `infoxlm_xlsr` | `microsoft/infoxlm-base` | `facebook/wav2vec2-xls-r-300m` | `configs/infoxlm_xlsr_pipeline.yaml` |
| `mdeberta_whisper` | `microsoft/mdeberta-v3-base` | `openai/whisper-large-v3` | `configs/mdeberta_whisper_pipeline.yaml` |

Every encoder revision is pinned to a full commit SHA returned by the public
Hugging Face model API on 2026-12-05. These pairings use seven distinct model
repositories, with the same Whisper revision shared by two pipelines.

Run from `D:/Python`. Select any feature source from the table and run the four
stages in order:

```powershell
$pipeline = "xlmr_whisper"
$package = "KLTN.source.feature_pipelines.${pipeline}_pipeline"
$config = "KLTN/source/configs/${pipeline}_pipeline.yaml"
foreach ($split in @("train", "dev", "test")) {
  python -m "${package}.cache_embeddings" --config $config --split $split --modality all
}
python -m "${package}.train_alignment" --config $config
foreach ($split in @("train", "dev", "test")) {
  python -m "${package}.extract_features" --config $config --split $split
}
python -m "${package}.validate_features" --config $config
```

To run another pairing, set `$pipeline` to `phobert_mms`, `infoxlm_xlsr`, or
`mdeberta_whisper`, then rerun the block from the `$package` assignment onward.
The default inputs are `KLTN/Dataset/{train,dev,test}.json`; caches, alignment
checkpoints, and final features are isolated under `KLTN/caches/<pipeline>`,
`KLTN/checkpoints/<pipeline>_alignment`, and `KLTN/Features/<pipeline>`.
Cache shards target 100 entries (whole encoder batches are committed together), and both caches and outputs use float32 with
overwrite disabled. Encoder settings request float16 mixed precision on an
automatically selected device, with text/speech batch sizes of 8/1. Audio uses
16 kHz with truncation at 30 seconds; PhoBERT alone enables word segmentation,
and MMS selects `target_lang: vie`.

On Kaggle, run the equivalent block in a notebook `%%bash` cell. The repository
must be available as `/kaggle/working/KLTN`; paths inside YAML are relative to
`KLTN`, not the notebook directory. Set `data.raw_data_dir` and, when necessary,
`data.audio_root` to your actual dataset roots before caching.

```bash
cd /kaggle/working
set -e
pipeline=xlmr_whisper
package=KLTN.source.feature_pipelines.${pipeline}_pipeline
config=KLTN/source/configs/${pipeline}_pipeline.yaml
for split in train dev test; do
  python -m "$package.cache_embeddings" --config "$config" --split "$split" --modality all
done
python -m "$package.train_alignment" --config "$config"
for split in train dev test; do
  python -m "$package.extract_features" --config "$config" --split "$split"
done
python -m "$package.validate_features" --config "$config"
```

These pipelines use the existing PyTorch, Transformers, NumPy, SciPy,
SoundFile, PyYAML, SentencePiece and underthesea dependencies in
`source/requirements.txt`. Wrapper API checks use Transformers 5.5.4. Install a
CUDA-compatible PyTorch build on Kaggle; CPU uses float32, CUDA uses configured
autocast, and BF16 requires device support. Initial downloads need internet and
sufficient disk/RAM for Whisper/MMS weights. Only the encoder is moved to GPU;
no ASR generation is performed. `--modality all` releases the text encoder
before loading speech. The encoders are frozen in eval/inference mode.

Rerun an interrupted cache command with unchanged config and source files.
Only checksum-verified, manifest-committed shards are reused. Fingerprints cover
encoder revisions, preprocessing, source JSON/audio and library versions;
mismatches require a new cache directory. Missing audio defaults to `raise`;
`missing_audio_policy: skip` and `overlength_policy: skip` record excluded row
indices explicitly. Truncation counts refer to committed audio inputs, not
unique WAV files. No source WAV/JSON is modified.

Alignment writes `best_projectors.pt` and `alignment_history.json`; extraction
writes split `.pt` files plus `metadata.json`, and validation writes
`validation_report.json`. By default existing projector/feature artifacts are
not overwritten. Use fresh checkpoint/output directories for a new alignment
run. Validation recomputes features from caches and projectors without loading
pretrained encoders; retain the train/dev caches for provenance checks.

Both projector input widths are inferred from the encoders. Projectors use
1024 hidden/output dimensions and dropout 0.1, producing the existing ordered
four-mode, 4096-dimensional pair-feature interface. Alignment trains these
projectors only, with temperature 0.07, batch size 64, learning rate and weight
decay 0.0001, at most 20 epochs, and patience 5.

All 11 saved-feature model YAMLs register the four additional feature sources
without changing the default `sonar` source or existing source paths. After
feature extraction and validation, select one for classifier training:

```powershell
python -m KLTN.source.training.train --config conventional_moe.yaml --feature-source xlmr_whisper
python -m KLTN.source.training.train --config fine_grained_moe.yaml --feature-source phobert_mms
python -m KLTN.source.training.train --config deepseek_moe.yaml --feature-source infoxlm_xlsr
python -m KLTN.source.training.train --config dense_ffn_mean.yaml --feature-source mdeberta_whisper
```

## Shared training commands

Run commands from the directory containing the `KLTN` package.

```powershell
python -m KLTN.source.training.train_conventional_moe --feature-source sonar
python -m KLTN.source.training.train_conventional_moe --feature-source phobert_xlsr
```

The same `--feature-source` option is available for `train_fine_grained_moe`
and `train_deepseek_moe`. The generic entry point also accepts any model config:

```powershell
python -m KLTN.source.training.train `
  --config conventional_moe.yaml `
  --feature-source phobert_xlsr
```

Checkpoints and logs are separated by both model and feature source, for
example `outputs/conventional_moe_counterfactual_utility/sonar` and
`outputs/conventional_moe_counterfactual_utility/phobert_xlsr`.

The primary DeepSeek configuration uses pre-MoE evidence, detached utility
supervision, and no fusion modality dropout:

```powershell
python -m KLTN.source.training.train `
  --config deepseek_moe.yaml `
  --feature-source sonar
```

The post-MoE evidence configurations are retained only as reproducible negative
ablations. They use separate output directories and are not the primary model:

```powershell
python -m KLTN.source.training.train `
  --config deepseek_moe_post_moe_evidence.yaml `
  --feature-source sonar
```

The detached B2 variant keeps the same forward values while preventing mode and
invariance losses from updating the MoE backbone:

```powershell
python -m KLTN.source.training.train `
  --config deepseek_moe_post_moe_evidence_detached.yaml `
  --feature-source sonar
```

## Dense FFN baselines

Three controlled non-MoE baselines reuse the same saved feature files and
training entry point:

```powershell
python -m KLTN.source.training.train --config dense_ffn_mean.yaml --feature-source sonar
python -m KLTN.source.training.train --config dense_ffn_attention.yaml --feature-source sonar
python -m KLTN.source.training.train --config dense_ffn_full.yaml --feature-source sonar
```

Replace `sonar` with `phobert_xlsr` to run the other three experiments. Each
baseline applies one shared `FeedForwardExpert` to all four modes through the
same residual and `LayerNorm` structure used around routed experts.

`DenseFFN-Mean` uses arithmetic mean pooling and final cross entropy only.
`DenseFFN-Attention` adds semantic `ModeAttentionPooling`, still with final
cross entropy only. `DenseFFN-Full` additionally retains the shared mode head,
entropy reliability, reliability-aware attention, mode/invariance losses, and
the separate relation branch. None of the dense baselines creates a router,
top-k selection, expert list, shared routed expert, or balancing loss.

## Data and cache integrity

The default raw dataset is `KLTN/Dataset/{train,dev,test}.json`. Each split
uses `<split>_audio/premise_audio` and `<split>_audio/hypothesis_audio`.
The shared data loader also supports the older split-local
`Premise`/`Hypothesis` folders and explicit per-record audio paths.

To prepare WAVs for the independent SONAR 16 kHz pipeline, run from the
directory containing `KLTN`:

```powershell
python -m KLTN.source.feature_pipelines.sonar_16k_pipeline.resample_audio --splits train dev test
python -m KLTN.source.feature_pipelines.sonar_16k_pipeline.extract_features --splits train dev test --device cuda
```

The first command writes `KLTN/Dataset_resampled_16k` without changing the
original audio. Use `--resume` on the resampling command to validate and skip
completed WAVs after an interruption. The second command writes fresh text and
speech features to `KLTN/Features/sonar_full_16k`; it does not read old `.pt`
features. The separate `sonar_16k_pipeline.rebuild_speech_features` script is
available only for the legacy speech-only rebuild workflow; full extraction
does not import it or read old `.pt` files.

PhoBERT/XLS-R manifests record a fingerprint of the source JSON and encoder
preprocessing settings. Speech fingerprints include WAV contents; text
fingerprints include audio availability because all four inputs are required.
Fingerprints are checked at resume and when loading caches for alignment or
extraction. This requires reading the audio files, but does not run an encoder.
An old manifest without a fingerprint must be rebuilt explicitly with
`cache.overwrite: true`; mismatched caches are never silently reused.

Alignment identifies sentences by normalized text, independently of NLI ids
and labels. Equal sentences in a batch are multiple positives in symmetric
InfoNCE and retrieval metrics. The relation loss in MoE training remains a
separate label-aware premise/hypothesis objective.

## Training and evaluation

The input projection produces `h_pre [B, 4, D]`. A shared `ModeNLIHead` predicts
three-class evidence for every mode, and normalized prediction entropy produces
a reliability value in `[0, 1]`. `mode_evidence_stage: pre_moe` applies this head
to `h_pre` and is the primary DeepSeek architecture. The controlled
`deepseek_moe_post_moe_evidence.yaml` experiment instead uses `post_moe`, applying
the same head to the residual, normalized MoE output. This lets mode and
invariance objectives supervise the routed and shared experts directly.
Set `detach_post_moe_evidence_from_backbone: true` to feed a detached view of
that output to the evidence head. The evidence head still learns, but its mode
and invariance gradients stop before the input projection, router, output norm,
and experts. Final classification continues to use the original, attached MoE
output, so its gradient path is unchanged. The flag is valid only with
`mode_evidence_stage: post_moe` and does not change parameters, state-dict keys,
forward values, or inference.
Reliability represents evidence trustworthiness and conditions final modality
fusion; it is not an input to the counterfactual utility router. Post-MoE
evidence is rejected for reliability-aware routing because that router needs
reliability before expert selection.

The counterfactual utility router predicts expert suitability from `h_pre` and
learned mode identity. Its logits estimate the expected reduction in final NLI
cross entropy from forcing one mode through each candidate expert. Detached
targets use `U = L_base - L_counterfactual`; positive utility means that the
candidate expert improves the final decision. Target generation runs only for
labeled training/evaluation diagnostics. Standard inference remains a sparse
top-k forward without labels or counterfactual enumeration.
For post-MoE evidence, every counterfactual candidate recomputes mode evidence
and reliability before final fusion. Pre-MoE evidence continues to reuse the
teacher reliability exactly as before.

The shared trainer supports `detach_utility_from_input_projection: true` for
counterfactual utility routing. During training with a positive utility-loss
coefficient, it recomputes utility logits with the same router and detached
`pre_moe_output`. Utility loss then updates only the router and mode embedding,
not `InputProjection`. Classification and all other losses keep their original
gradient paths. The Smooth L1 objective and counterfactual targets are unchanged.

Set this flag to `false` (also the default when absent) to restore the original
utility gradient path. All DeepSeek experiment YAMLs enable detached utility
supervision; Conventional and Fine-Grained YAMLs explicitly disable it. The
flag must be a YAML boolean and cannot be enabled for dense or non-utility
routing models. A zero utility-loss coefficient skips the extra branch. This is
a trainer option, not
a model-constructor option: direct model forward, inference, dev/test, parameter
counts, and state-dict keys are unchanged. The flag is logged at run start and
stored in checkpoint `config`; old model weights still load with `strict=True`.

For MoE models, each routed expert runs only on its assigned rows. The routed output is added
to `h_pre` through a residual connection and normalized; DeepSeek also adds its
always-on shared-expert output. Learnable semantic attention then pools the four
ordered mode representations. When enabled, a small reliability score branch is
added to the attention score; reliability is detached on this path by default.

MoE expert activation is selected with `activation_function` in the model YAML.
Supported values are `relu`, `gelu`, `silu`, and `swiglu` (case-insensitive);
missing values default to `gelu` for legacy compatibility. ReLU, GELU, and SiLU
keep the existing `Linear(H,F) -> activation -> Dropout -> Linear(F,H)` expert.
SwiGLU uses a fused value/gate projection with a parameter-matched width
`round(2 * F / 3)`. One setting applies to every routed and shared expert, while
input projection and all Dense FFN baselines continue to use GELU.

Classification pair features are always rebuilt from the original premise and
hypothesis embeddings. `PairAlignmentProjection` is an auxiliary head used only
by the label-aware relation contrastive loss, so it does not transform the
classification representation.

The shared evidence head is supervised by the original NLI label for all four
modes. Cross-mode invariance is the mean Jensen-Shannon divergence over the six
unordered mode pairs. Optional reliability weighting uses detached pair weights.
The complete training objective is:

```text
L_total = L_cls
        + lambda_balance * L_balance
        + lambda_relation * L_relation
        + lambda_mode * L_mode
        + lambda_invariance * L_invariance
        + lambda_cf * L_counterfactual_routing
```

The relation loss uses separate sums and counts for entailment and contradiction
pairs; neutral pairs do not contribute. `PairAlignmentProjection` remains an
auxiliary relation-only branch over the original premise and hypothesis vectors.
It never changes mode evidence, routing, attention, or final classification.

Epoch metrics are accumulated over the complete split. Reports include final
accuracy, macro/weighted F1, per-mode accuracy, reliability mean/std/median,
attention mean, row-normalized expert usage by mode, and router entropy by mode.
Utility runs additionally report signed target mean/standard deviation and
router top-1 agreement with the target-best expert. Router balancing remains a
sample-weighted mean because it is batch-dependent.

Training selects `best_model.pt` by maximizing dev macro-F1. The total loss
remains the optimization objective and is still reported for every split. On completion the shared
trainer restores that checkpoint, evaluates `test.pt` without gradient updates,
and writes `test_metrics.json` next to the checkpoint. `train.log` groups the
available main, auxiliary, mode, fusion, and routing metrics by epoch and split.
`metrics_history.jsonl` stores one complete machine-readable record after every
epoch so interrupted and consecutive runs retain their history. Both log files
use append mode, and a unique `run_id` identifies each training invocation.
After the selected checkpoint is evaluated on Test, the trainer writes
`loss_total_<run_id>.png`, `loss_classification_<run_id>.png`,
`training_dynamics_<run_id>.png`, and count and row-percentage confusion
matrices for Dev and Test directly beside `train.log`. The first two figures
show Train/Dev loss above the recorded epoch-end learning rate; the combined
figure also shows Dev macro-F1 as a percentage. The LR trace has one point per
epoch, so it does not resolve optimizer-step warmup within an epoch. Missing
observations are left as gaps, not interpolated.
The count matrices are also saved as `confusion_matrix_{dev,test}_<run_id>.csv`
in entailment, neutral, contradiction label-ID order. The Dev matrix comes
from the best-macro-F1 epoch, while the Test matrix comes from the existing
best-checkpoint evaluation; plotting does not rerun inference. PNGs use a
headless Matplotlib backend at 300 DPI. Missing Dev data are warned about and
never imputed. Figures from successive runs remain separated by `run_id`.
The test report includes the selected epoch, selection metric and score, feature
source, and number of test samples. Test results do not participate in checkpoint
selection or early stopping.

The shared trainer uses AdamW. Training configs may enable an optimizer-step
cosine schedule with `scheduler_name: cosine_with_warmup`; `learning_rate` is
the peak rate, while `scheduler_warmup_ratio` and
`scheduler_min_learning_rate` control warmup and the final rate. Set
`scheduler_name: none` (the default when the key is absent) to keep a fixed
learning rate. `label_smoothing` controls both the final NLI cross-entropy and
the per-mode auxiliary cross-entropy and defaults to `0.0`. Counterfactual
utility targets continue to use hard-label cross-entropy.

Run the core tests from the directory containing `KLTN`:

```powershell
python -m unittest discover -s KLTN/source/tests -v
```

The retained tests cover SONAR features, PhoBERT/XLS-R extraction, dense and
MoE architectures, and the NLI auxiliary losses. They use synthetic data and
do not download models. These tests are independent of the runtime entry points.

## ViCLSR + XLS-R Features

The seventh feature source is `viclsr_xlsr`. Its CLI wrappers reuse
`aligned_common` for cache shards, checksums/resume, alignment, extraction and
validation. No model, trainer, label mapping or feature schema is changed.

The text encoder is [huynhtin/ViCLSR](https://huggingface.co/huynhtin/ViCLSR), pinned
to `f12baf4eb088cb6ddfa2eaf43ca7bfbca0942305`. Config, tokenizer and weights all use
that revision. The backbone is XLM-R Large with no default pooler; the frozen
pretrained head restores `mlp.dense.weight` and `mlp.dense.bias` from the checkpoint:

```text
ViCLSR -> CLS -> pretrained Linear(1024, 1024) -> FP32 L2 normalization
       -> trainable Text Alignment Projector
XLS-R  -> masked mean -> trainable Speech Alignment Projector
       -> TT, TS, ST, SS: [u, v, abs(u-v), u*v]
```

There is no extra activation in the pretrained head, no word segmentation,
and no fallback to raw CLS or mean pooling. The backbone and head are checked
strictly; only the validated legacy `position_ids` buffer may be omitted.
The downstream alignment projectors are separate trainable modules. Alignment
uses Train for updates and Dev for checkpoint selection, never Test.

XLS-R uses the unchanged shared encoder and revision
`1a640f32ac3e39899438a2931f9924c02f080a54`: mono/resample to 16 kHz, truncate at
30 seconds, attention-mask-aware mean pooling, and FP32 output. Text max length
is 256 and batch sizes default to text=4, speech=1. Alignment settings match
InfoXLM/XLS-R. Cache and feature tensors are ordinary CPU FP32 tensors, suitable
for projector backward. Each `.pt` contains N sample dictionaries, each with
four `[4096]` features; the training loader produces `[B,4,4096]`.

The new YAML is `source/configs/viclsr_xlsr_pipeline.yaml`. Relative data and
output paths resolve under `KLTN`, not the notebook working directory. Configure
`data.raw_data_dir`, `data.split_files`, and optionally `data.audio_root` there
before running. Outputs are isolated:

```text
KLTN/caches/viclsr_xlsr/
KLTN/checkpoints/viclsr_xlsr_alignment/
KLTN/Features/viclsr_xlsr/{train,dev,test}.pt
KLTN/Features/viclsr_xlsr/metadata.json
KLTN/Features/viclsr_xlsr/validation_report.json
```

Encoder revision, pooling/head recipe, tokenizer settings, precision and data
identity participate in existing cache fingerprints. Projector identity is
checked by the alignment checkpoint and feature metadata. Do not reuse caches
from other sources, even though XLS-R is shared. Completed compatible shards
are resumed; incompatible or corrupt caches are rejected, not overwritten.

### Runtime And Smoke Test

No dependency upgrade/downgrade is required by this addition. The target Kaggle
environment is Python 3.13.15, PyTorch 2.11.0+cu128, Transformers 5.16.1, CUDA
12.8 and Tesla T4. CPU uses FP32; CUDA uses FP16 autocast by default. The
pretrained Linear and normalization remain FP32 even under an outer autocast.
Do not select BF16 on T4. FlashAttention 2 and INT8/INT4 quantization are not
required or used. Two T4 GPUs do not pool their VRAM automatically.

ViCLSR loads only the necessary ~2.24 GB checkpoint on CPU with
`weights_only=True` and memory mapping, then transfers the frozen model to the
selected device. CPU RAM is still needed for model construction and copying.
Text and speech are cached sequentially and released between modalities; reduce
their independent batch sizes if memory is insufficient. No checksum checks are
disabled for performance.

From the parent directory of `KLTN`, run the opt-in real-encoder smoke test
before full extraction. It requires Transformers 5.16.1, downloads both pinned
encoders sequentially, and uses the first Train sample's texts and WAV files
from the new YAML. It prints runtime/revision details, checks the official text
formula, both encoder outputs and projector backward. Ordinary unit tests use
mocks and skip this test; passing mocks does not establish pretrained inference
compatibility on Kaggle.

```bash
cd /kaggle/working
RUN_VICLSR_SMOKE=1 python -m unittest \
  KLTN.source.tests.test_viclsr_xlsr_pipeline.RealEncoderSmokeTests -v
```

### Extraction And Training

In a Kaggle notebook, put `%%bash` on the first line of the following cell.
These commands assume the package is `/kaggle/working/KLTN`; for a nested clone,
change to the directory containing `KLTN` and adjust the absolute config path.

```bash
set -e
cd /kaggle/working
P=KLTN.source.feature_pipelines.viclsr_xlsr_pipeline
C=/kaggle/working/KLTN/source/configs/viclsr_xlsr_pipeline.yaml
for s in train dev test; do
  python -m "$P.cache_embeddings" --config "$C" --split "$s" --modality all
done
python -m "$P.train_alignment" --config "$C"
for s in train dev test; do
  python -m "$P.extract_features" --config "$C" --split "$s"
done
python -m "$P.validate_features" --config "$C" --splits train dev test
python -m KLTN.source.training.train \
  --config KLTN/source/configs/deepseek_moe.yaml --feature-source viclsr_xlsr
```

All 11 training YAMLs register the new source. Substitute `dense_ffn_mean.yaml`,
`dense_ffn_attention.yaml`, `dense_ffn_full.yaml`, `conventional_moe.yaml` or
`fine_grained_moe.yaml` for the other model families; existing ablation YAMLs
also work. Existing feature sources, default selections and hyperparameters
are unchanged. Use the full config path above: `--config deepseek_moe.yaml`
does not refer to a file in `/kaggle/working`.

If precomputed features are attached as a Kaggle input dataset rather than
extracted under `KLTN/Features`, update only the selected source's paths in the
training YAML. For the verified mount `/kaggle/input/kltn-features-extraction`,
the entry inside `feature_sources` is:

```yaml
  viclsr_xlsr:
    train: /kaggle/input/kltn-features-extraction/Features/viclsr_xlsr/train.pt
    dev: /kaggle/input/kltn-features-extraction/Features/viclsr_xlsr/dev.pt
    test: /kaggle/input/kltn-features-extraction/Features/viclsr_xlsr/test.pt
```

Check the actual mount in each notebook; the dataset's display name does not
establish its absolute path. The trainer resolves all sources identically and
does not search `/kaggle/input` automatically. An older source can work with a
relative path when its files or symlinks exist under `KLTN/Features`, while a new
source existing only under `/kaggle/input` fails. Local YAML defaults remain
relative and portable; no feature needs to be extracted again to fix a path.

### Experimental Fairness

ViCLSR is an NLI-supervised encoder, not an otherwise equivalent generic text
encoder. The [paper](https://arxiv.org/abs/2603.21084) reports training on ViNLI
and Vietnamese XNLI training splits, excluding official ViNLI Dev/Test. This
does not independently establish absence of overlap with this project's derived
splits or XNLI-derived evaluation sets: an exact encoder-training sample
manifest is not available here. Document this limitation and audit provenance
before claiming out-of-domain generalization or attributing gains solely to
the downstream NLI architecture. The current model card declares
**CC BY-NC-SA 4.0**; retain attribution and observe noncommercial/share-alike
conditions. The pinned weight commit predates the README, but its config,
tokenizer and weight hashes match the later documented checkpoint.
