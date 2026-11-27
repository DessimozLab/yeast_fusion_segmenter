# Full-field image resolution

[Documentation index](README.MD#documentation) ·
[Preparation](DATASET_PREPARATION.md) ·
[Builder](DATASET_BUILDER_CLI.md) ·
[Training](TRAINING_CLI.md#full-frame-training-and-explicit-downsampling)

## What the loading audit found

The 2026-11-27 audit found 46 canonical acquisitions before quarantine. Cached
PNG frames have the same spatial dimensions as the source acquisitions:

| Source | Native width × height | Fraction retained by the old 1024² crop |
| --- | --- | ---: |
| CZI | 2208 × 2120 | 22.4% |
| TIFF | 1376 × 1024 | 74.4% |
| TIFF | 1392 × 1040 | 72.4% |

`MicroscopyImageDataset` materializes complete RGB PNGs. Preparation previously
center-cropped CZI and upper-left-cropped TIFF to 1024². YOLO then performed a
separate resize to its configured `imgsz`. Increasing training `imgsz` on an
old cropped dataset cannot recover the discarded field of view.

A fresh ImageJ read of held-out CZI `p1-1e3-13` returned a
`(2120, 2208, 3)` uint16 array. After the existing channel normalization and
documented vertical conversion flip, its RGB conversion was pixel-identical
to the cached native PNG. PNG compression is lossless; the **conversion to
8-bit RGB is not**. Non-uint8 channels are percentile-normalized (1st–99th
percentiles) and quantized to uint8. This work preserves XY resolution, not
all original radiometric information, clipping extremes or extra channels.
Missing TIFF fluorescence channels still use the existing BF placeholder;
they are not measured fluorescence. Raw scientific files remain authoritative.

The rectangular-image regression also exposed a previously hidden export bug:
X was divided by height and Y by width. Square crops concealed it. Polygon
coordinates now use **X/width, Y/height**; never reuse the uncorrected rectangular
labels. The untrained initial native build was replaced after this correction.

## Current defaults

- Canonical `build_dataset.py` / `prepare_yolo_data.py --file-format raw` keep
  complete native-size frames and masks. No spatial crop or resize is applied.
  `--crop-size 1024` explicitly restores the old paired notebook geometry.
- `train_yolo.py` / evaluation automatically inspect prepared image headers and
  choose the largest side, rounded **up** to stride 32. The current mixed set
  therefore uses 2208. Smaller images may be upsampled and letterbox-padded by
  YOLO, but no input is reduced. Aspect ratio and the complete field are retained.
- `--downsample` is required before requesting a smaller `--img-size`.
  Without an explicit size, that opt-in selects 1024. Nothing silently retries
  at a lower resolution after an out-of-memory error: reduce batch size first.
- `--mask-ratio 1` avoids the extra ground-truth mask-rasterization reduction.
  A larger ratio requires `--downsample`. YOLOv8's mask-prototype head still has
  a lower internal resolution; full-size targets do not change its architecture
  or prove pixel-perfect boundaries.
- Native-size mask loss uses checkpointed chunks of eight matched anchors,
  including EMA validation loss. This preserves the stock objective/gradients
  without expanding all full-resolution instance masks simultaneously. The
  installed Ultralytics loss upsamples prototypes to the target-mask canvas;
  it does not secretly reduce targets. Loss helpers are excluded from saved
  checkpoints so existing inference code can load ordinary models.
- Only pixel-preserving flips and existing photometric jitter remain enabled
  by default. `--spatial-augmentation` restores the configured rotation, scale,
  translation and mosaic settings, which can crop or resample views.
  `--zoom-augmentation` is also an explicit spatial opt-in.
- Each dataset records `preprocessing` and an adjacent `preprocessing.json`.
  Resume refuses a changed policy or an old output with unverifiable geometry.
  Each run's `protocol_metrics.json` records the resolution policy and image sizes.

The legacy direct-format TIFF/CZI preparation commands retain their old crop
and offline-augmentation behavior. Use the canonical raw layout for full-field
training. TIFF frames retain exact `T<n>` annotation matching; unsupported CZI
volume/channel layouts must fail rather than silently drop planes.

## Build and train

For the maintained HDF5-derived mixed experiment, retain the quarantine and
the same **acquisition IDs** for validation and test:

```bash
mamba activate yeast_fusion_segmenter
python build_dataset.py --name all_images_native_20261127 \
  --raw-root data/raw --source-format all --magnification all \
  --exclude-samples p1-1g7-08,p1-3c12-15 \
  --val-samples p1-1g2-09 --test-samples p1-1e3-13 \
  --val-split 0 --test-split 0 --random-seed 42

CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
python train_yolo.py \
  --dataset data/dataset_info/all_images_native_20261127.json --annotated-only \
  --model yolov8s-seg.pt --batch-size 1 --workers 2 --device 0 --seed 42 \
  --run-dir data/derived/native_20261127/training \
  --output models/all_images_native_2208_20261127.pt
```

Omit `--img-size` for automatic native resolution. Use a new name/output for
every experiment. To compare an explicitly downsampled fresh iteration:

```bash
CUDA_VISIBLE_DEVICES=0 python train_yolo.py \
  --dataset data/dataset_info/all_images_native_20261127.json --annotated-only \
  --downsample --img-size 1024 --model yolov8s-seg.pt --batch-size 1 \
  --device 0 --seed 42 --output models/all_images_native_downsample1024_v1.pt
```

For legacy crop/augmentation reproduction, build with `--crop-size 1024`, then
explicitly use `--img-size 1024 --spatial-augmentation --notebook-protocol`.
If reproducing the old extra target-mask reduction, also pass
`--downsample --mask-ratio 4`. These are different protocols: document each.

Render full-frame contour overlays and inspect the newly exposed field edges:

```bash
python create_label_overlays.py \
  --dataset data/dataset_info/all_images_native_20261127.json \
  --output-dir validation/all_images_native_20261127
```

Full-field evaluation uses the same training CLI with `--evaluate`; automatic
resolution applies. Prepared-dataset batch inference currently needs an explicit
`--crop 2208` to set its prediction input size (do not enable `--zoom`):

```bash
CUDA_VISIBLE_DEVICES=0 python batch_predict.py \
  --dataset data/dataset_info/all_images_native_20261127.json --split test --annotated-only \
  --model models/all_images_native_2208_20261127.pt --crop 2208 \
  --output_csv predictions/native_2208_test.csv
```

## Scientific and operational limits

### Current experiment status

The first native probe ran out of VRAM in the stock dense mask loss (a single
7.27 GiB temporary allocation). The eight-anchor checkpointed implementation
then completed a full training epoch and validation at 2208 px, batch 1,
mask ratio 1, with about 7.8 GiB reserved memory shown in the training log.
The checkpoint loads with the fixed seven classes and no serialized custom
criterion. This one-epoch capacity probe is **not converged**; its validation
mask AP is zero and it is not an accuracy result.

The fresh convergence-controlled experiment is launched as the user service
`yeast-native-2208-20261127.service`, with the exact Python training arguments
shown above and an explicit `--epochs 1000` safety cap. It starts again from
`yolov8s-seg.pt`, **not the probe checkpoint**. Inspect current state rather
than assuming completion from this document:

```bash
systemctl --user status yeast-native-2208-20261127.service
tail -f data/derived/native_20261127/training.log
```

Artifacts are under `data/derived/native_20261127/`: `build.log`, `qc.json`,
`label_overlays/`, `probe_oom.log`, `probe_chunked.log`, `probe_chunked/`, and
`training/`. The final copied checkpoint will be
`models/all_images_native_2208_20261127.pt` **only after successful completion**.
Check `training/all_images_native_2208_20261127/convergence.json` and
`protocol_metrics.json` before claiming convergence or reporting final metrics.
Unit/HTTP tests pass, including exact-value/gradient loss regressions; full
biological review remains outstanding.

### Interpretation

The new native holdouts are **not byte-identical** to old cropped holdouts:
their field of view and available labelled objects change. Do not claim a
matched test-set improvement by comparing these AP values to old crop results.
Existing frozen datasets and their annotations are not changed.

The native dataset has 110 PNGs: 94 training-folder frames (28 nonempty), one
validation frame, and 15 test-folder frames (one labelled test, 14 pool).
Training contains 1,691 contours across all seven classes, including only five
`dip` instances. Validation has 289 contours and test 193; neither contains
`dip`. QC reports no malformed labels or acquisition leakage, but warns about
tiny/subpixel source contours. These were retained for human review, not
silently filtered or declared biologically valid.

This rebuild uses original HDF5 labels, not compiled browser corrections.
Never rebuild a manually corrected version from raw masks and assume its
corrections survived. New peripheral regions require whole-field annotation QC;
legacy HDF5 labels are not evidence that all visible cells were annotated.
No automated test provides biological approval.

On this workstation, CUDA devices are hidden inside the workspace sandbox.
Use an authorized host execution context and the supported mamba environment;
its PyTorch 2.8.0+cu128 was verified with a real `sm_120` CUDA 0 kernel. GPU 0
is a 24 GB RTX PRO 4000 Blackwell and is shared with other workloads. Do not
change environments or silently reduce resolution to work around sandbox access.
