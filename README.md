# PET/CT Research Code

Official repository of the paper **“Radiogenomic Signatures Derived from Pretreatment
PET/CT Predict Pathological Complete Response to Neoadjuvant Chemoimmunotherapy in
Non-Small Cell Lung Cancer.”**

This repository contains the reproducible training and preprocessing code for a
multimodal PET/CT binary-classification study. Python 3.10 or newer is required.
The public code deliberately excludes label-table contents, images, patient-level
results, and legacy checkpoints. Server data paths are configured in YAML.

Chinese documentation: [README.zh-CN.md](README.zh-CN.md)

## Installation

```bash
python -m venv .venv
python -m pip install -e ".[dev,hpo,two-stage]"
```

Core training installs PyTorch, TorchVision, TorchIO, SimpleITK, and the
scientific Python stack. Optuna and boosted-tree libraries are optional extras.

## Commands

```bash
python -m petct split --config configs/split.yaml
python -m petct train --config configs/train.yaml
python -m petct hpo --config configs/hpo.yaml
python -m petct crossval --config configs/compare.yaml
python -m petct two-stage --config configs/two_stage.yaml
python -m petct preprocess all --config configs/preprocess.yaml
python -m petct evaluate --config configs/evaluate.yaml
```

Splitting and cross-validation default to five stratified folds (approximately
80% training / 20% validation per fold). Run `split` first to generate
`dataset/generated_splits_5fold`, then `crossval` to train all five folds.
The single-run `train`, `hpo`, and `two-stage` configurations use fold 1 by
default. See the configuration guide for five-fold training of the main model.

For conservative full fine-tuning or a frozen-backbone control, use the separate
`configs/train_regularized.yaml` five-fold preset. See
[regularized R3D-18 retraining](configs/README.md#regularized-r3d-18-retraining).
Existing training defaults are unchanged.

An alternative five-times repeated stratified 70:30 holdout is available through
`configs/split_70_30.yaml` and `configs/train_spatial_70_30.yaml`. This is not
disjoint five-fold cross-validation: validation cases can recur across repeats.
The original five-fold defaults and manifests are unchanged.

```bash
python -m petct split --config configs/split_70_30.yaml
python -m petct crossval --config configs/train_spatial_70_30.yaml
```

Any YAML value can be overridden without editing the file:

```bash
python -m petct train --config configs/train.yaml \
  --set training.optimizer.learning_rate=0.0002 --set device=cuda:0
```

The historical scripts remain as thin wrappers. For example,
`python train_petct.py --config configs/train.yaml` calls the same public API.
An HPO best configuration should keep `evaluation.external_after_training: false`;
enable `output.save_checkpoint: true` during final training if you plan to use
`configs/evaluate.yaml` for separate final checkpoint evaluation.

## Random split-seed batches

`python run_seed_sweep.py --runs 6 --sampler-seed 42 --gpus 3 5 --parallel 2`
generates six independent split seeds, splits each group, then runs five-fold
training with at most two groups in parallel. Each group has its own manifests,
logs and outputs. Training seed remains the YAML's seed (42 by default).
Use `--set` for training settings and `--dry-run` to inspect commands without
running them. See [the batch guide](configs/README.md#random-split-seed-batches).

## Data contract

The `metadata` setting can point directly to an existing CSV or XLSX label table;
no additional metadata file or conversion to CSV is required. Server YAML files
reuse the original radiomics XLSX tables, with `影像组学序列号` as the ID column
and `pCR` as the outcome. Clinical and radiomics feature columns are not used.
Manifests contain one case ID per line. Each configured CT and PET root must have
matching case directories with exactly 64 naturally sorted grayscale slices of
64 x 64 pixels. Missing modalities, unknown labels, duplicate IDs, invalid image
sizes, and invalid slice counts are errors.

Training-only spatial augmentation is applied to CT and PET in a shared TorchIO
`Subject`. Validation and external cohorts are never augmented. The external
cohort is not constructed during HPO and, by default, is evaluated only after
validation-based model selection.

Default final evaluation uses three groups: `multi_hospital` (pooled wuhan,
ruijin, and FUSCC), `france`, and `SPH_test`. The pooled group retains each
hospital's image roots and manifest; metrics are recomputed over all its cases,
not averaged across hospitals. It produces one combined prediction CSV.

For exploratory `train` / `crossval` runs, the opt-in setting
`evaluation.external_selection: per_cohort_best_auc` selects each test cohort's
highest-AUC epoch separately, keeping its metrics and probabilities together.
Output schemas stay unchanged. This uses test labels for selection and is not
unbiased final evaluation. The default is `validation_best`; validation-only
checkpoint selection and early stopping remain unchanged. See the configuration
guide for limitations.

An explicit `training.leakage_simulation.enabled: true` switch is available for
test-contamination sensitivity experiments only (default: false). Each epoch
draws fresh labeled cases from selected external groups into training; original
manifests and evaluation cohorts remain unchanged. Such results are contaminated,
not unbiased generalization estimates. Existing output paths, metrics, and CSV
schemas are preserved; the existing resolved config and log record the setting.
Use `training.leakage_simulation.cohort_samples` to set independent group counts
(0 skips a group); unspecified groups retain `samples_per_cohort`. See the
configuration guide for details.

## Models and outputs

Training and cross-validation now default to `output.save_validation_predictions: true`,
including older custom configurations that omit this field. After the validation-AUC-best model
is restored, `predictions_validation.csv` saves its labels and probabilities
alongside the existing test CSVs, inside each fold's output directory. This only
adds an export: training, checkpoint selection, test metrics, and the 0.5 decision
threshold remain unchanged. Use these matching validation/test predictions for
offline threshold selection and reevaluation. Disable with
`--set output.save_validation_predictions=false`. HPO trials keep export off by
default; HPO-derived configurations explicitly containing false must override it to true.

Original training scores are also saved by default as `predictions_train.csv`
(`output.save_training_predictions: true`). The validation-best model performs
one unaugmented, sequential pass over the original training manifest only, even
when leakage simulation adds external cases during training. The existing
prediction schema and ID switch apply; training, epoch selection, and metric JSONs
are unchanged. Two-stage runs export the final tree's training probabilities.
HPO trials keep this export off by default. Set the flag to false to disable it.

The explicit registry provides `fusion3d`, `fusion3d_spatial`, `densenet`, and
`feature_extractor`.
TorchVision's weights API is used, and pretrained first-layer weights are expanded
to the required input channels.

`fusion3d` retains the original global-feature fusion for baseline comparisons.
The experimental `fusion3d_spatial` retains both R3D-18 backbones but takes their
spatial maps before global pooling. Each modality is pooled to 4 x 4 x 4 regions,
projected to 64 tokens of dimension 128, and processed by one bidirectional,
four-head cross-attention block with pre-normalization and residual connections.
The updated tokens are mean-pooled, concatenated, and passed to the classification
head. There are no gates, auxiliary heads, extra Transformer feed-forward blocks,
or positional encodings in this first experimental version.

```bash
python -m petct train --config configs/train_spatial.yaml
```

This uses the same data, fold-1 manifests, optimizer, and training settings as
`train.yaml`, with a separate `runs/fusion3d_spatial` output directory. Seed 42,
three final-test cohorts, validation-only default selection, prediction export
format, and opt-in checkpoint export are unchanged. Use the same folds for a fair
comparison; the existing preprocessing and crop geometry are not modified.
New spatial-model checkpoints are not interchangeable with global-fusion
checkpoints. See the configuration guide for five-fold and checkpoint commands.

By default, a run writes `resolved_config.yaml`, `metrics.json`, `history.csv`,
and `run.log`, but does not write `best.pt`. The validation-best weights are
copied to CPU memory and restored before final evaluation or second-stage
feature extraction. Set `output.save_checkpoint: true` (or
`--set output.save_checkpoint=true`) to also export a pure `best.pt` state dict.
Standalone checkpoint evaluation requires an existing saved checkpoint.
Previously saved checkpoints are not deleted or used to restore a new training run.
The training and two-stage server
configurations explicitly enable final prediction CSVs with case IDs; the
checkpoint evaluation configuration does the same. These private files are
excluded from Git. External test export remains opt-in: `save_predictions` enables it,
and `save_prediction_ids` adds identified, five-column tables. With the latter
disabled, exports contain only anonymous `label,probability` rows. HPO keeps
prediction export disabled and does not access external cohorts.

Identified CSV headers are `影像组学序列号`, `是否预测成功`, `预测概率`, `预测结果`,
and `ground truth`. Probability is P(pCR=1), not confidence in the predicted
class. Predicted class uses a fixed 0.5 threshold; correctness, prediction, and
ground truth are numeric 0/1. Probabilities are not rounded during export.

## Full-development training with three validation cohorts

```bash
CUDA_VISIBLE_DEVICES=3 python -m petct train --config configs/train_full.yaml --set device=cuda:0
```

This preset merges and deduplicates `dataset/train.txt` and `dataset/valid.txt`.
The former multi-hospital, France and SPH_test test sets become validation cohorts.
One shared epoch is selected by their equal-weight mean AUC, not pooled-patient AUC
or separate cohort maxima. Early stopping uses this mean AUC; ReduceLROnPlateau
uses their equal-weight mean loss. Undefined cohort AUC or reused CT/PET directories
raise an error. Local IDs may repeat across institutions with different image paths;
this check does not replace a patient-level cross-institution linkage audit.
No independent test cohort is evaluated. Leakage simulation is off.
The model/optimizer settings follow the current `train.yaml`, not a recovered
historical checkpoint configuration. This preset enables `best.pt` and exports
`predictions_train.csv` plus one CSV per validation cohort, all from that same epoch.

中文：该配置合并原训练与验证名单、去重后全量训练。原三个测试队列改为验证队列，
按三组 AUC 等权均值选同一个 epoch，不再是五折，也不代表独立外部测试。
保存一份公共最佳模型及各组预测概率；原有五折配置保持不变。

For an explicit validation-leakage sensitivity experiment only:

```bash
CUDA_VISIBLE_DEVICES=5 python -m petct train --config configs/train_full.yaml \
  --set device=cuda:0 --set training.leakage_simulation.enabled=true \
  --set output.run_name=fusion3d_full_cohort_mean_213
```

The preset keeps leakage disabled unless explicitly enabled. Its cohort counts
are multi_hospital=2, france=1, SPH_test=3. Every epoch draws without replacement
within each cohort using seed+epoch; cases can recur across epochs and are never
accumulated into the original training manifest. Sampled views use paired training
augmentation, while validation cohorts stay complete and unaugmented. Selection
still uses one common epoch maximizing mean validation-cohort AUC. These validation
metrics are contaminated, not estimates of independent generalization. Predictions
for the training cohort still contain only the original development cases.

中文：显式启用后，每轮从三组验证队列分别重抽 2、1、3 例加入当轮训练，
不累计、不修改原名单。验证集保持完整，训练预测仍仅导出原始开发集。
这是验证集泄露模拟，所得验证指标不能视为独立泛化性能。

Run 100 reproducible random training seeds, without generating new data splits:

```bash
python run_seed_sweep.py --mode train --config configs/train_full.yaml \
  --runs 100 --sampler-seed 42 --gpus 5 --parallel 1 \
  --run-prefix pcfnet_full_213 \
  --set training.leakage_simulation.enabled=true
```

Use `--gpus 3 5 --parallel 2` for two simultaneous jobs on separate GPUs.
Each job overrides the actual training `seed`, uses `cuda:0` within its assigned
GPU, and writes a separate directory. `batch_summary.json` records sampled seeds,
commands, GPU assignment and failures. Replay seeds with `--seeds 123 456` instead
of `--runs`. Add `--dry-run` to inspect without writing or training. The default
mode remains split-seed five-fold cross-validation for existing commands.
All training presets save predictions and metrics without exporting CNN
checkpoints by default. Set `--set output.save_checkpoint=true` to export
the selected state dict for standalone checkpoint evaluation.

中文：此处是固定数据名单、随机训练 seed 的 100 次重复训练，不是 100 次划分或五折。
seed 同时影响初始化、shuffle、增强及每轮泄露抽样；模型仍由三队列平均 AUC 选统一 epoch。
批量比较依赖验证队列，不构成独立测试。正式启动前请激活 `pcfnet` 环境。

## Regularized full-development retraining

```bash
CUDA_VISIBLE_DEVICES=5 python -m petct train --config configs/train_full_regularized.yaml \
  --set device=cuda:0
```

The preset follows `train_full.yaml` for cohort membership and common epoch selection.
It fine-tunes only `layer4` of the pretrained PET and CT streams at a learning rate
of `1e-5`. The fusion and classification head uses `1e-4`, a 128-unit hidden layer,
and dropout of `0.6`. AdamW weight decay is `0.001`, training-only focal label
smoothing is `0.05`, and paired spatial augmentation is applied with probability
`0.65`. Training runs up to 40 epochs with early-stopping patience of eight epochs.
Validation loss uses the original hard labels and drives the learning rate scheduler.
The preset exports the usual per-cohort prediction CSVs. Set `output.save_checkpoint: true` to export the selected weights.

中文：该配置用于全量重训，冻结大部分预训练骨干。三队列平均 AUC 仍用于选同一轮权重。
标签平滑仅用于训练损失，归档的逐例预测和指标继续使用原始标签。

### Moderate regularization

`configs/train_full_moderate.yaml` fine-tunes `layer3` and `layer4` at a
backbone learning rate of `3e-5`. It uses a 192-unit fusion classifier,
dropout `0.5`, attention dropout `0.1`, AdamW weight decay `3e-4`,
training-only label smoothing `0.02`, and paired augmentation probability
`0.55`. The head learning rate is `1e-4`, with at most 80 epochs and
early-stopping patience of 15 epochs. Use the same training seeds for
comparison with the stronger regularization preset.

中文：`train_full_moderate.yaml` 为较温和的全量训练配置，解冻 layer3、layer4，
降低 dropout、权重衰减及标签平滑，并延长训练期。使用相同训练 seed 进行对照，
三队列平均验证 AUC 仍用于选择统一 epoch。

## Reproducibility checks

```bash
pytest
ruff check .
python -m petct --help
```

See [preprocess/README.md](preprocess/README.md) for image processing and
[configs/README.md](configs/README.md) for the configuration schema.
