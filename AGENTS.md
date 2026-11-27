# Guide for coding agents

[Documentation index](README.MD#documentation) ·
[Data contract](DATASET_NAMING.md) ·
[Preparation](DATASET_PREPARATION.md) ·
[Annotation lifecycle](ANNOTATION_LIFECYCLE.md) ·
[Testing](tests/README.md)

Read [ANNOTATION_CYCLE_GAPS.md](ANNOTATION_CYCLE_GAPS.md) and
[ANNOTATION_PILOT.md](ANNOTATION_PILOT.md) before continuing the annotation
pilot. Its biological rubric is still draft: do not invent lab sign-off or
replace human approval with an automated browser test.

New dataset contracts are schema version 2. Keep per-image acquisition identity,
split role (train/val/test/pool), image/label/raw hashes, annotation origin and
review/teacher lineage. Legacy manifests need explicit acknowledged migration
before export/compile, not silent hash refreshing. Candidate datasets and their
YAML must never train or evaluate as ground truth. Compiled datasets and labelled
holdouts are read-only in the browser; only isolated candidate train/pool copies
can be edited. Review POST requests require expected image and label hashes.

Fresh PNG records must preserve `record.source_format`: changing CZI to TIFF
selects the wrong crop and recreates the 39-versus-54 contour bug. Select HDF5
frames by exact T<n> names, not lexical dataset iteration. Keep the quarantine
and frozen holdouts unchanged. The supported test entry point is
`python tests/run_tests.py`; the opt-in real GPU/Fiji/browser runner is
`python tests/run_annotation_cycle_smoke.py --help`.

This repository segments yeast fusion microscopy images with YOLOv8 instance
segmentation. Preserve the notebook-compatible, seven-class data contract.
Read `DATASET_NAMING.md`, `DATASET_PREPARATION.md`, and `TRAINING_CLI.md`
before changing image discovery, annotation conversion, or model interfaces.

## Non-negotiable data contract

**Filenames are part of the dataset API.** Do not implement fuzzy matching,
alphabetical pairing, or silent fallback for malformed names: discovery,
conversion, training, and annotation must fail rather than pair a wrong mask.

```text
data/raw/
  40x/
    images/czi/<sample-id>.czi
    images/tiff/<sample-id>__bf.tiff
    images/tiff/<sample-id>__gfp.tiff       # optional
    images/tiff/<sample-id>__rfp.tiff       # optional
    annotations/<sample-id>__mask.h5        # optional; .hdf5 is accepted
  other/
    images/czi/...
    images/tiff/...
    annotations/...
```

- `<sample-id>` is lowercase letters, digits, and single hyphens only.
- Extensions are lowercase; a sample ID is unique within its magnification
  across CZI and TIFF sources.
- `40x` contains only 40× acquisitions; every other magnification belongs in
  `other`.
- Raw CZI/TIFF/HDF5 files are immutable. Generated PNGs belong under
  `data/derived/png`, and generated YOLO data under `data/yolo_datasets`.
- An image without a mask is inference-only. Do not fabricate a biological
  ground-truth label for it.

## Dataset implementation rules

`MicroscopyImageDataset` in `image_dataset.py` is the sole raw-data entry
point. It discovers records, resolves the deterministic `annotation_path`,
materializes model-ready PNGs, and saves/loads dataset-info JSON. Call it
instead of globbing raw files in training, annotation, or inference code.

- CZI reading uses ImageJ/Fiji through `pyimagej`; run CZI conversion in the
  `yeast_fusion_segmenter` mamba environment.
- TIFF data use the required BF channel plus optional GFP/RFP channels. The
  generated RGB channel order is BF/GFP/RFP; channel normalization happens
  before writing PNGs.
- Stack frames receive a deterministic `__f0000`-style suffix. If a PNG frame
  is named with this suffix, select its matching HDF5 `T<n>` frame, not the
  first mask frame.
- `prepare_yolo_data.py --file-format raw` now preserves full native XY frames
  and masks by default. Explicit `--crop-size 1024` applies the legacy notebook
  crop/pad jointly: centered for CZI, upper-left for TIFF. Never crop them
  independently. Polygon X is normalized by width and Y by height; square-only
  tests cannot catch swapped axes. Read [IMAGE_RESOLUTION.md](IMAGE_RESOLUTION.md)
  before high-resolution runs. Raw sources remain immutable.
- CZI masks undergo the notebook's deterministic boundary-alignment check
  across original, vertical-flip, horizontal-flip, and 180° orientations. A
  flip is applied only when overlap improves by more than 0.10 and mean edge
  distance decreases. Do not remove this check or replace it with filename
  heuristics; some source CZI files require a vertical mask flip.
- The current mixed CZI-holdout dataset quarantines `p1-1g7-08` and
  `p1-3c12-15` after visual orientation QC. Build it with
  `--exclude-samples p1-1g7-08,p1-3c12-15`; do not delete or modify raw files.
  Its validation/test source IDs are `p1-1g2-09` and `p1-1e3-13` respectively.
- Use `manual_orientation_review_app.py` for a human-approved mask transform
  when automatic CZI alignment is ambiguous. It records exact keys in
  `data/manual_orientation_overrides.json`; pass that file through
  `prepare_yolo_data.py --orientation-overrides` during a rebuild to export
  corrected PNG/YOLO labels directly. Derived HDF5 copies are fallback only
  for tools that explicitly require HDF5.
- Use `manual_yolo_annotation_app.py --dataset <dataset-info.json> --split
  <train|val|test>` to review and correct individual *derived* YOLO polygons.
  It supports selecting one of the fixed seven classes, adding polygons, and
  removing a polygon by clicking inside it. It creates a one-time label backup
  and an audit log; it must never be used to alter raw CZI/TIFF/HDF5 files.
- Rebuilding an output dataset replaces that output directory. Do not point it
  at user source data or a broad directory.
- For the review/retraining loop, use `annotation_cycle.py export` to produce
  `purpose: candidate_review` datasets; never train on predictions directly.
  The browser's Save and approve action records reviewer/image/label hashes.
  `annotation_cycle.py compile` imports only approved non-empty labels, rejects
  stale approvals and heldout acquisition promotion, and preserves raw HDF5
  provenance. New manually approved YOLO labels do not require a fabricated HDF5
  file. Keep the compiled version: a rebuild from raw masks loses corrections.
- Fractional splits operate on whole acquisitions, not independent TIFF frames.
  Run `annotation_cycle.py qc` and contour overlays before each fresh iteration.

### Fixed annotation classes

The class IDs and order are immutable:

| ID | Class | HDF5 pixel rule |
| ---: | --- | --- |
| 0 | `f` | `0 <= value < 1000`, excluding zero background |
| 1 | `h` | `1000 <= value < 2000` |
| 2 | `lmcf` | `2000 <= value < 3000` |
| 3 | `lmsgfp` | `3000 <= value < 4000` |
| 4 | `lsgfp` | `4000 <= value < 5000` |
| 5 | `dip` | `5000 <= value < 6000` |
| 6 | `d2` | `6000 <= value < 7000` |

Do not collapse, reorder, or renumber these classes. Older three-class data
and checkpoints are historical segmentation baselines only and are invalid for
phenotype classification.

## Building datasets

Activate the supported environment before CZI operations:

```bash
mamba activate yeast_fusion_segmenter
```

Create a manifest or inspect records programmatically:

```python
from image_dataset import MicroscopyImageDataset

dataset = MicroscopyImageDataset("data/raw")
dataset.write_manifest()
png_records = dataset.materialize_pngs()
```

Build reproducible datasets through `build_dataset.py`. The dataset-info JSON
is the durable contract passed to training, evaluation, browser correction,
and batch inference. It delegates to `prepare_yolo_data.py --file-format raw`,
which remains the sole conversion implementation.

```bash
# 40× CZI only
python build_dataset.py --name 40x_only --raw-root data/raw \
  --magnification 40x --source-format czi \
  --val-split 0.10 --test-split 0.10 --random-seed 42

# All CZI images
python build_dataset.py --name all_czi --raw-root data/raw \
  --magnification all --source-format czi \
  --val-split 0.10 --test-split 0.10 --random-seed 42

# All TIFF and CZI images
python build_dataset.py --name all_images --raw-root data/raw \
  --magnification all --source-format all \
  --val-split 0.10 --test-split 0.10 --random-seed 42
```

Splits are deterministic by `--random-seed`. Validation/test fractions apply
to non-empty YOLO labels, so unannotated or empty-mask images cannot consume a
small supervised hold-out. Raw images with no HDF5 pairing stay in `test` for
inference. Inspect split and per-class coverage before interpreting metrics.

## YOLO data layout and YAML

The builder writes:

```text
data/yolo_datasets/<name>/
  train/images/*.png   train/labels/*.txt
  val/images/*.png     val/labels/*.txt
  test/images/*.png    test/labels/*.txt
  dataset.yaml
```

Each label file contains normalized YOLO segmentation polygons:
`<class-id> x1 y1 x2 y2 ...`. `dataset.yaml` has this shape:

```yaml
path: /absolute/path/to/data/yolo_datasets/<name>
train: train/images
val: val/images
test: test/images
names:
  0: f
  1: h
  2: lmcf
  3: lmsgfp
  4: lsgfp
  5: dip
  6: d2
```

`train_yolo.py --annotated-only` writes an adjacent `annotated_only/dataset.yaml`
whose splits are text files listing only images with non-empty labels. Prefer
`--dataset data/dataset_info/<name>.json` over directly passing YAML: it
retains raw-image and HDF5 provenance. Use `--data` only for a standalone
standard YOLO dataset.

## Training and augmentation

The default CLI uses `yolov8n-seg.pt`, a 1000-epoch safety cap, automatic full-frame input size, batch 8,
device `0`, and four workers. Default training augmentation/hyperparameters in
`train_yolo.py` are: HSV H/S/V 0.01/0.01/0.01; rotation ±180°; translate 0.1;
scale 0.1; shear 0.1; vertical/horizontal flips 0.5/0.5; mosaic 0.2; mixup
0.0; perspective 0.0. Optimizer-related defaults are `lr0=0.001`,
`lrf=0.0001`, momentum 0.5, weight decay 0.0001, and 3 warmup epochs.
Override them only with a versioned `--hyp` YAML and document the change.

Those geometric values are now an opt-in preset: default training disables
rotation/scale/translation/shear, perspective, mosaic/mixup/copy-paste/cutmix
and multi-scale transforms to retain field edges. Flips and photometric jitter
remain. Use `--spatial-augmentation` to restore the configured preset;
`--zoom-augmentation` also opts into destructive spatial augmentation.

For full-resolution work, build a fresh canonical dataset without `--crop-size`;
do not stretch old 1024px crops and claim recovery of source information. The
trainer chooses the largest prepared side rounded up to stride 32 (2208 for
the current mixed native set). `--img-size` below that requires explicit
`--downsample`; this flag defaults to 1024 when no size is supplied. Ground-truth
`--mask-ratio 1` is the default; a larger value requires `--downsample` too.
Report `resolution_policy`, source preprocessing and mask-head resolution
limits, not just `imgsz`. Neither RGB uint8 PNGs nor YOLO's mask prototypes
preserve all original 16-bit intensity information or pixel-level boundaries.
Compiled human corrections cannot be recovered by rebuilding original HDF5 masks.
`CheckpointedSegmentationLoss` preserves the stock loss and gradients while
bounding dense target expansion to eight anchors at a time. Keep both train
and EMA validation on this loss, and exclude it from portable checkpoints.
Do not replace memory chunking with silent mask/image downsampling. Regression
tests must compare values and gradients for overlap/non-overlap targets.

CUDA devices are hidden in the workspace sandbox on this workstation. Check
`nvidia-smi` and execute CUDA 0 jobs in an authorized host context before
declaring GPU failure. The supported mamba environment was verified on the
Blackwell GPU with PyTorch 2.8.0+cu128 and `sm_120` kernels. GPU memory is shared:
start at batch 1, check free VRAM, and never silently reduce resolution after OOM.
Keep quarantined sources and frozen acquisition IDs unchanged; a native-frame
test covers different pixels/objects from the old crop and is not a matched
old-test-set comparison. Inspect complete contour overlays before scientific claims.

All current training uses seed 42 by default, `deterministic=True`, an explicit
AdamW optimizer and validation-loss `ReduceLROnPlateau`, not fixed linear/cosine
decay or mAP early stopping. After warmup (minimum 100 batches), monitor the sum
of `val/*_loss`; relative improvement threshold is `1e-4`. Defaults:
`--lr-patience 10 --lr-factor 0.5 --min-lr 1e-6 --convergence-patience 40`.
Convergence requires 40 non-improving epochs at the LR floor; significant
improvement resets the wait. `--epochs` is a safety cap, not proof of convergence.
Read `convergence.json` and the training report before claiming convergence.
`best.pt` still uses validation fitness. Never use test metrics to control
stopping, scheduling or hyperparameter selection. Only single-device training
is supported by this loss controller; use CUDA 0. Do not silently fall back to CPU
for a scientific run if CUDA is unavailable. CPU is appropriate for smoke checks.

### Parameter selection: resolution and loss

Follow the [four-way comparison and runnable commands](README.MD#choose-resolution-and-classification-loss)
when determining the best settings. No winning configuration is established by
the native-resolution probe or synthetic focal smoke checks. YOLO's baseline
cross entropy is sigmoid BCE, not multiclass softmax cross entropy; focal
reweights classification while preserving box/mask objectives.

- Compare native/BCE, native/focal, downsampled/BCE and downsampled/focal using
  **one reviewed full-frame version-2 manifest**. Run paired focal CV twice:
  automatic native size, then `--downsample --img-size 1024`. Keep
  `--mask-ratio 1` in both. Do not substitute a cropped dataset: that changes
  the evaluated biological content. Full spatial resolution still uses
  normalized uint8 RGB and does not preserve all raw intensity information.
- Budget **40 fresh models** for the default 10 grouped holdouts × two loss
  arms × two resolutions. Use CUDA 0, seed 42 (runs 42–51), the same stock
  weight hash, batch size (start at 1), augmentation, optimizer and convergence
  controls. Preserve all frozen acquisitions, quarantine and compiled labels.
  Verify matching acquisition memberships/seeds in both plans and source
  image/label hashes. Do not restart an existing baseline job for this analysis.
- Predeclare validation mask AP50–95 as the primary criterion, minority-class
  AP/recall requirements and practical accuracy/resource tolerances. Compare
  matched runs/classes; report sample SD, valid-pair counts, training/evaluation
  support and convergence/cap status. Separate unseen-training classes, retain
  real zero metrics and leave unsupported metrics null. Raw BCE/focal loss
  magnitudes cannot rank models. Error-bar overlap is not an equivalence test.
- Each resolution has paired `report.md`, `per_class_effects.csv` and
  `focal_effect.png`, plus `bce/` and `focal/` summaries/support tables.
  Cross-resolution comparisons require matching per-run validation reports;
  the CLI does not produce a combined four-way ranking. Include same-hardware
  runtime/VRAM observations and favour cheaper settings only when they meet
  the predefined accuracy and minority requirements.
- Initially use gamma 2 and omitted alpha; these defaults are not evidence of
  optimality. Any further gamma/alpha search needs a recorded validation-only
  plan, matched splits and an explicit additional run budget. Never derive
  class weights from heldouts. Five native training `dip` instances and zero
  frozen val/test `dip` instances cannot substantiate test improvement for it.
- CV currently evaluates test for every candidate; do not use those scores to
  choose parameters, stopping or LR. This is repeated grouped holdout, not
  nested CV. The repeatedly inspected CZI test field supports exploratory
  reporting; independent new acquisition-level test data are needed for a
  confirmatory claim after tuning. Do not alter the existing frozen holdout.
- Once parameters are locked, retrain from the stock base on the original full
  training split, retaining original validation for the loss controller and
  checkpoint selection. Use a fresh output, then evaluate the frozen labelled
  test split with matching resolution flags. Do not select a lucky CV fold or
  resume a prior experiment. Evaluation/inference needs no focal flag.

### Agent-run CV and dropout analyses

Focal classification is optional: `--focal-loss --focal-gamma 2` retains soft
targets and YOLO's original elementwise sum/target-score normalization, with
unchanged box/mask loss. Default BCE remains intact; gamma 0 with no alpha must
match BCE values and gradients exactly. `--focal-alpha` is optional (one or
seven explicit values in fixed class order); never derive weights from holdouts.
Use `--cross-validate --compare-focal` to compare matched objectives: default
10 splits × 2 arms = 20 fresh runs. Do not also pass `--focal-loss`. Both arms
share each prepared fold, seed, initialization and non-loss settings; frozen
holdouts, quarantine and acquisition grouping must remain unchanged. Existing
running BCE jobs must not be silently changed or restarted.

Inspect per-arm `class_support.csv` and paired `per_class_effects.csv`:
evaluation-absent classes are null/NA and excluded **pairwise**, never fake zeros.
A training-absent class with evaluation labels is still evaluated, flagged
`unseen_in_training`, and summarized separately from seen-training cases.
Report valid-pair counts for every effect; no SD for a single pair and no
effect estimate for zero pairs. A frozen test set with no `dip` cannot establish
a test-set `dip` improvement. Sparse acquisition coverage is not fixed by focal
loss. Compare AP/recall, not raw BCE/focal loss magnitudes; stop epochs can
differ under their respective validation objectives. Keep loss helpers out of
portable checkpoints and apply focal settings consistently to training and EMA.
See [focal CV instructions](TRAINING_CLI.md#focal-classification-and-paired-cv)
before budgeting/launching this potentially multi-day study on CUDA 0.

Read [the analysis CLI instructions](TRAINING_CLI.md#cross-validation-analysis)
before running. Check the environment, validated version-2 contract, class
support, acquisition counts, GPU availability and disk capacity first. Legacy
datasets require explicit acknowledged migration; candidate-review datasets
are never training/evaluation ground truth. Each experiment needs a new output
directory and fresh stock `yolov8[nslmx]-seg.pt` initialization. Budget the total
number of runs before launching; report the exact command and artifact paths.

```bash
mamba activate yeast_fusion_segmenter
# Replace the JSON path with the intended version-2 dataset.
CUDA_VISIBLE_DEVICES=0 python train_yolo.py \
  --dataset data/dataset_info/all-images-v2.json --cross-validate \
  --cv-runs 10 --cv-val-fraction 0.2 --seed 42 --device 0 \
  --model yolov8s-seg.pt --batch-size 4 \
  --cv-output data/derived/cv-all-images-v1

# Separate analysis: fixed splits, 5 rates × 3 matched-seed repeats.
CUDA_VISIBLE_DEVICES=0 python train_yolo.py \
  --dataset data/dataset_info/all-images-v2.json --dropout-sweep \
  --dropout-rates 0 0.1 0.2 0.3 0.5 --dropout-runs 3 \
  --seed 42 --device 0 --model yolov8s-seg.pt --batch-size 4 \
  --sweep-output data/derived/dropout-all-images-v1
```

- CV means repeated grouped holdout, not 10-fold CV. Default 10 runs use
  seeds 42–51 for splits and training. Only original annotated training
  acquisitions may be resplit. All sibling frames stay together, frozen
  original validation acquisitions are excluded, and test/pool roles stay
  frozen. No raw conversion or source mutation is needed. At least two
  annotated training acquisitions and a labelled test set are required.
- Dropout analysis is separate from CV: never combine the flags. Default
  seeds 42–44 are reused for every rate, with fixed source splits. Require
  nonempty labelled train/val/test sets. `Dropout2d` is placed after the
  backbone SPPF output activation; Ultralytics' plain `dropout` parameter is
  classification-only and must not be used for this segmentation analysis.
  Dropout is off for evaluation/inference; no MC-dropout claims. Saved modules
  are standard PyTorch and load through existing annotation/evaluation CLIs.
- Both analyses write `plan.json`, fresh checkpoints, convergence histories,
  val/test protocol reports and top-level Markdown/JSON/CSV/PNG summaries.
  Dropout reports include paired metric changes versus rate 0. Error bars
  are sample SD, not confidence intervals. Repeats do not add independent
  biological samples. Missing-class metrics remain null, never fake zeros.
- Use validation only to choose dropout settings; test is not a tuning set.
  Report capped runs explicitly, missing phenotypes, small heldout support,
  seeds, software versions, fixed holdouts and checkpoint/dataset hashes.
  Keep compiled human-reviewed labels and teacher lineage intact.

Run `python tests/run_tests.py` after changes. Opt-in real CPU orchestration:
`YFS_RUN_TRAINING_SMOKE=1 python -m unittest tests.test_training_analysis_smoke.TestTrainingAnalysisSmoke`.
This uses synthetic images, checks software paths only and is not biological
approval or evidence of model performance. See
[tests](tests/README.md#training-analysis-checks). CUDA convergence experiments
are separate, potentially long jobs; never claim they ran based on this check.

```bash
CUDA_VISIBLE_DEVICES=0 python train_yolo.py \
  --dataset data/dataset_info/all_images.json --annotated-only \
  --model yolov8n-seg.pt --epochs 50 --batch-size 4 --img-size 1024 \
  --device 0 --workers 2 --output models/all_images_yolov8n_seg_7class_50e.pt
```

Training writes Ultralytics artifacts under
`runs/segment/yolo_training/models/` and copies the best checkpoint to
`--output`. Use a new output/run name for every run; the CLI intentionally
does not reuse an existing run directory.

For every materially changed dataset, train a fresh iteration from the
pretrained base model with a new output name. Do not continue from a prior
experiment checkpoint; document the dataset-info, overrides, exclusions, and
evaluation in [ITERATIVE_TRAINING_WORKFLOW.md](ITERATIVE_TRAINING_WORKFLOW.md).

To reproduce the final notebook model run, add `--notebook-protocol`. It uses
`yolov8s-seg.pt`, 1,000 epochs, batch 20, eight workers, `nbs=32`, and the
notebook's 180° rotation/flip settings with mosaic, mixup, and copy-paste
disabled. Explicit CLI values override those defaults for a short test.
This is now an architecture/augmentation preset: the current seeded AdamW and
loss-plateau convergence policy replaces the historical optimizer trajectory.

### Dataset-size limitation

Do not present augmentation as a substitute for biological data. Small
microscopy examples can demonstrate a pipeline (U-Net's original challenge
used 35 images with strong augmentation), but broad generalization benchmarks
use hundreds to thousands of independently acquired fields; for example,
[LIVECell](https://www.nature.com/articles/s41592-021-01249-6) contains 5,239
images and 1.69 million annotated cells. The current 26 annotated mixed-dataset
training PNGs are a smoke-test baseline only. Aim for hundreds of independent
fields overall, with substantial instances per phenotype and an acquisition- or
experiment-level held-out test set. Rotation, flips, HSV jitter, mosaic, and
crops do not add missing phenotypes, biological replicates, modalities, or
microscope conditions. Split before augmentation and never report augmented
derivatives as independent samples.

## Evaluation and inference

Evaluate only labelled data using the dataset object and `--annotated-only`:

```bash
CUDA_VISIBLE_DEVICES=0 python train_yolo.py \
  --dataset data/dataset_info/all_images.json --annotated-only --evaluate \
  --eval-split test --model models/all_images_yolov8n_seg_7class_50e.pt \
  --img-size 1024 --batch-size 4 --device 0 --workers 2
```

This produces a new run under `runs/segment/yolo_evaluation/`. Do not report
metrics that include unannotated inference-only images as if they were ground
truth.

For a single file or a raw directory, use the annotation CLI (CZI requires the
mamba/ImageJ environment):

```bash
python annotate_images.py --model models/all_images_yolov8n_seg_7class_50e.pt \
  --input path/to/image_or_directory --format auto --output predictions.csv \
  --imgsz 1024 --crop 1024
```

For a prepared dataset, prefer provenance-preserving batch inference. The
combined CSV includes dataset/split, sample ID, magnification, source paths,
and paired annotation path for every detected instance:

```bash
# All prepared images, including inference-only images
CUDA_VISIBLE_DEVICES=0 python batch_predict.py \
  --dataset data/dataset_info/all_images.json --split all \
  --model models/all_images_yolov8n_seg_7class_50e.pt \
  --output_csv predictions/all_images.csv

# Annotated held-out test images only
CUDA_VISIBLE_DEVICES=0 python batch_predict.py \
  --dataset data/dataset_info/all_images.json --split test --annotated-only \
  --model models/all_images_yolov8n_seg_7class_50e.pt \
  --output_csv predictions/all_images_test.csv
```

Do not provide both `--dataset` and `--input_dir` to `batch_predict.py`.
Use `--zoom` only when overlapping-crop inference is intended; its output
contains crop IDs and crop coordinates and should not be treated as unique
whole-image detections without downstream deduplication.
