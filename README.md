# HydroTrashVision

Modular computer vision and AI pipeline for restoring underwater imagery,
detecting submerged debris, and developing physically calibrated mass
estimation capabilities.

## Problem & Motivation

Plastic pollution in rivers and coastal waters is difficult to monitor at
scale using manual methods. This project explores a low-cost, camera-based
pipeline that could support environmental monitoring efforts aligned with
UN Sustainable Development Goals (clean water, life below water).

HydroTrashVision is a deliberate spin-off from a larger autonomous
underwater robot project. Rather than waiting on the physical robot, the
computer vision and AI component is isolated here as a self-contained,
demonstrable system. Restoration and detection are developed with public
datasets; mass estimation also needs our own measurements.

### Current scope

The project now aims to validate the method and its measurements in a
controlled tank, where the real mass, distance, and turbidity can be
measured. Rivers and open water are future work: no result in this
repository shows how the system performs there.

## Pipeline Overview

The target pipeline processes underwater imagery through three
coordinated stages:

1. **Image restoration (Block A)** — optional enhancement of underwater
   imagery to address color degradation, contrast loss, and turbidity.
2. **Object detection (Block B)** — identification of objects using the
   project's unified nine-class scheme, returning bounding boxes and
   confidence scores.
3. **Mass estimation (Block C)** — per-object mass estimation based on
   physically justified calibration, with explicit status reporting
   when an estimate cannot be produced.

The shared data contracts and modular pipeline coordinator are already
implemented. However, the complete inference workflow using trained
detection models and calibrated mass estimation is not yet operational.

Mass estimation currently supports three explicit result states:
`unavailable`, `uncalibrated`, and `estimated`. A numerical mass
estimate requires valid physical calibration; the pipeline must not
report unsupported mass values.

The `rov` class represents the underwater vehicle and is not treated
as waste for mass estimation.

```mermaid
graph LR
    Raw[Raw Turbid Frame] --> A[Block A: Restoration]
    A --> B[Block B: Detection]
    B --> C[Block C: Mass/Volume Est.]
```

**Current status (2026-12-25):**

- **Block A** was closed with the first CNN and is open again. On UIEB
  that CNN only ties with our version of a published method, so a second
  network, `ColorUNet`, was added. Its training for turbid water is in
  progress.
- **Block B** has a first detector, YOLOv8s, and its inference adapter.
  Its dataset was rebuilt so that no video group is in more than one
  split. There are no results on the new dataset yet.
- **Block C** (mass) and **Block D** (full-pipeline benchmarking) are
  pending.

The repository has 667 automated tests. They validate interfaces, data
preparation, and deterministic behavior, not the end-to-end performance
of the trained models.

## Architecture

### Modular Inference Architecture

HydroTrashVision uses a modular, dependency-injected inference
architecture to separate data validation, execution coordination,
and model-specific processing.

The current implementation consists of three main components:

- `vision/src/core/contracts.py` — defines validated data contracts
  (`FramePacket`, `Detection`, `MassEstimate`, and `FrameResult`).
- `vision/src/pipeline.py` — coordinates restoration, detection, and
  per-object mass estimation through lightweight `Protocol` interfaces.
- `vision/src/restoration/inference.py` — implements classical and CNN
  restoration adapters compatible with the coordinator.

The coordinator defines three component interfaces:

- `Restorer.restore(image)` — optionally restores an image.
- `Detector.detect(image)` — returns validated object detections.
- `MassEstimator.estimate(detection, frame)` — returns a mass estimate
  or an explicit reason why estimation is unavailable.

Restoration is optional. Passing `restorer=None` activates identity
restoration, preserving the original image without applying an
enhancement algorithm.

All external pipeline images use BGR channel order, `uint8` data type,
and `(height, width, 3)` dimensions. Restored images must preserve
the original frame dimensions, and detections use original-frame
coordinates.

The coordinator records restoration, detection, mass estimation,
and total processing times in milliseconds.

#### Restoration Inference Adapters

Two concrete restoration adapters are currently available:

- `ClassicalRestorer` — reuses the existing classical restoration
  pipeline without duplicating its algorithms.
- `CNNRestorer` — loads a restoration network (the first CNN by
  default, or `ColorUNet`), converts BGR images into normalized RGB
  tensors, performs gradient-free inference, and converts outputs
  back into BGR `uint8` images.

The CNN adapter preserves image geometry by applying edge padding
to the next multiple of eight and cropping the restored output back
to its original dimensions.

The networks were trained with 256 x 256 images. Run directly on larger
photos of turbid water, `ColorUNet` restores less.
`vision/src/restoration/full_size.py` runs the network at 256 x 256 and
transfers its change to the full photo, which keeps the improvement up to
1920 x 1080 (see Results). It is not connected to the coordinator yet.

#### Integration Status

The coordinator and restoration adapters have been validated using
deterministic test doubles, including simulated detection and mass
estimation components.

The YOLOv8s adapter (`vision/src/detection/inference.py`) has also run
in the coordinator with its real checkpoint, as a functional check.
There is no calibrated mass estimator yet, so the current implementation
should not be considered a fully validated end-to-end inference system.

### Block A — Image Restoration

**Classical baseline** (complete, formally measured):
1. `gray_world_white_balance` — corrects color cast from selective light absorption in water
2. `clahe_per_channel` — local contrast enhancement in LAB space
3. `underwater_dark_channel_prior` — haze/turbidity removal, with a guided filter refining the transmission map

**Deep learning:**
1. Simple CNN encoder-decoder — trained (50 epochs) and evaluated. It
   improves on the classical baseline on sea photos, but not in turbid
   water.
2. `ColorUNet` (`color_unet.py`) — predicts what to change instead of
   drawing the whole photo again: one color change for all of it, plus a
   correction for each pixel. It has 0.9 M parameters, half of the CNN.
   Final training in progress.
3. UWCNN, WaterNet, and FUnIE-GAN are not planned.

**Fair comparison between methods** (each one is a program that prints a
table):
- `paper_method.py` — the enhancement method of
  [Ajith et al. (2024)](https://doi.org/10.1145/3665026.3665034), rebuilt
  from its text because its code is not published.
- `compare_equal_change.py` — scores every method on UIEB, complete and
  weakened (`strength.py`) until all change the photo by the same amount.
- `compare_turbidity.py` — scores them on real tank photos as the water
  gets more turbid.
- `compare_photo_size.py` — compares two ways of restoring large photos.

The method and its limits are explained in
[`vision/docs/restoration_comparison.md`](vision/docs/restoration_comparison.md).

### Block B — Object Detection

**First experiment:** YOLOv8s and YOLO26s (small variants, 70 epochs) were
compared on a nine-class dataset built from TrashCan-Material, RiSID, and
WPBB, with weighted oversampling against class imbalance. YOLOv8s was
better and is the current baseline.

**Dataset v2:** an audit found that 127 of the 133 TrashCan video groups
used for validation were also used for training, so the first results do
not show how the detector performs on new videos. The new dataset uses
only TrashCan and never puts one group in two splits. RiSID is left out
because it shows river surfaces seen from above. See the
[audit](vision/docs/detection_training/dataset_v2_audit.md) and the
[design](vision/docs/detection_training/dataset_v2_design.md).

Next: train on the new dataset and test on our own tank photos. That
training will use a version labeled by object type instead of material,
whose code is not in the repository yet.

### Block C — Mass Estimation (planned)

The target is the clean, dry mass of each object. The plan is to measure
its real area by photographing it from two camera positions
(triangulation), and then to relate area and mass with objects weighed by
us. There is no estimator in the repository yet.

## Results

### Restoration methods on the same photos

Mean PSNR in dB against the clean reference; higher is better. These are
**validation** photos, used while developing. The final figures will come
from the test photos, which these programs do not read.

| Method | Sea, complete | Sea, equal change | Tank, 0–8 NTU | Tank, 8–18 NTU | Tank, 18–25 NTU |
|---|---:|---:|---:|---:|---:|
| Untouched photo | 17.84 | 17.84 | 24.3 | 21.3 | 19.3 |
| Classical | 13.84 | 18.33 | 23.8 | 21.8 | 19.3 |
| Ajith et al. (our version) | 19.61 | 19.14 | 24.8 | 21.4 | 19.1 |
| Simple CNN | 19.68 | 18.86 | 23.7 | 20.7 | 18.6 |
| ColorUNet, sea photos | **24.71** | **19.71** | 24.7 | 21.6 | 19.1 |
| ColorUNet, sea and tank photos (short trial) | 24.54 | 19.68 | **27.2** | **23.9** | **20.9** |

Sea: 89 photos of UIEB. Tank: 112 photos of TUB, after matching the
overall color of each one to its reference. NTU is the measured turbidity.

- On sea photos, `ColorUNet` is above every other method in both columns.
- In turbid water, training with sea photos alone helps little or
  nothing. Adding tank photos is what makes the difference.
- **The tank figures are preliminary.** Every TUB scene shares the same
  tank and framing, and the network partly learned to rely on them. It is
  being trained again with random crops to avoid it.

### Classical baseline — Full-reference metrics (PSNR / SSIM)

| Dataset | n | PSNR (mean ± std) | SSIM (mean ± std) |
|---|---|---|---|
| UIEB | 890 | 12.74 ± 2.90 | 0.6372 ± 0.1461 |
| EUVP-underwater_imagenet | 3700 | 15.35 ± 2.23 | 0.6110 ± 0.0795 |
| EUVP-underwater_scenes | 2185 | 14.45 ± 2.56 | 0.5905 ± 0.1031 |
| EUVP-underwater_dark | 5550 | 14.93 ± 2.12 | 0.6768 ± 0.1042 |
| **Overall (paired)** | 12325 | 14.81 ± 2.39 | 0.6389 ± 0.1073 |

### Deep learning (CNN encoder-decoder) — Full-reference metrics

Trained 50 epochs on Kaggle (Tesla T4), evaluated strictly on the held-out
test split (n=1233, never seen during training).

| Dataset | n | PSNR (mean ± std) | SSIM (mean ± std) |
|---|---|---|---|
| UIEB | 89 | 18.95 ± 3.41 | 0.8271 ± 0.1065 |
| EUVP-underwater_imagenet | 370 | 23.96 ± 2.31 | 0.8316 ± 0.0566 |
| EUVP-underwater_scenes | 219 | 26.82 ± 2.36 | 0.8746 ± 0.0497 |
| EUVP-underwater_dark | 555 | 22.57 ± 3.84 | 0.9004 ± 0.0724 |
| **Overall (test split)** | 1233 | 23.48 ± 3.74 | 0.8699 ± 0.0746 |

### Classical vs. simple CNN

| Method | n | PSNR (mean ± std) | SSIM (mean ± std) |
|---|---|---|---|
| Classical (UDCP) | 12325 | 14.81 ± 2.39 | 0.6389 ± 0.1073 |
| CNN simple (test split only) | 1233 | 23.48 ± 3.74 | 0.8699 ± 0.0746 |

The reported aggregate metrics favor the CNN across all four evaluated
datasets. The overall differences are +8.67 dB PSNR and +0.231 SSIM.
However, these values describe differences between aggregate results
computed on different image subsets, not strictly paired improvements.

The classical baseline was evaluated on all 12,325 paired images,
whereas the CNN was evaluated on its held-out test split of 1,233
images, which were not used during training. A rigorous paired
comparison would require evaluating both methods on the same images.

The table at the start of Results does compare every method on the same
photos.

### Classical baseline — No-reference metrics (UIQM / UCIQE)

| Dataset | n | UIQM (mean ± std) | UCIQE (mean ± std) |
|---|---|---|---|
| RUIE-A | 726 | 3.7043 ± 0.3683 | 65.19 ± 7.00 |
| RUIE-B | 726 | 3.7892 ± 0.4659 | 56.95 ± 6.35 |
| RUIE-C | 726 | 3.9786 ± 0.5844 | 54.30 ± 7.41 |
| RUIE-D | 726 | 4.5576 ± 0.7842 | 49.13 ± 7.61 |
| RUIE-E | 726 | 4.6304 ± 0.8704 | 50.55 ± 7.90 |

### Object Detection — Initial YOLO Architecture Comparison

YOLOv8s and YOLO26s were trained for 70 epochs on the unified nine-class detection dataset using Kaggle (NVIDIA Tesla T4).

| Model | Epochs | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| **YOLOv8s** | 70 | **0.4782** | **0.3363** |
| YOLO26s | 70 | 0.4106 | 0.2210 |

YOLOv8s outperformed YOLO26s on both reported metrics and was selected as the current detection baseline.

These figures come from the first dataset, where most validation videos were also in training. They compare the two models, but they do not show how either performs on new videos.

However, the initial evaluation revealed a significant limitation in the detection of `trash_plastic`, despite this class representing approximately 59% of all annotated instances.

The diagnostic investigation identified a high proportion of missed plastic detections, particularly associated with small objects and the elevated river-surface imagery in RiSID.

These findings, together with the audit, led to dataset v2. Detailed results and diagnostic findings are documented in `vision/docs/metrics_log.md`.

### Known limitations (documented with evidence, see `vision/docs/metrics_log.md`)

- The classical UDCP method shows block-pattern artifacts in images with
  strong color imbalance combined with low-amplitude source JPEG
  compression, amplified by white balance gain and the dehazing
  reconstruction's division step.
- Large, uniformly-textured bright regions (sand, open water) violate the
  Dark Channel Prior's core assumption, a known limitation of DCP-based
  methods in general.
- UIQM shows a monotonic order inversion across RUIE's A-E quality labels,
  consistent with documented sensitivity of its sub-metrics to color cast
  and noise (Li & Cavallaro, ICIP 2022, arXiv:2207.05470). UCIQE tracks
  the expected order but is not perfectly monotonic at the low-quality end.

Both restoration artifacts motivate the move to deep learning; the UIQM
finding is a metric-reliability caveat, not a restoration defect.

**Restoration networks (Block A):**

- All the turbid photos come from one tank, clouded with oat milk. River
  sediment scatters light differently, so the results must be repeated in
  our own tank.
- Better PSNR has not been shown to improve detection or mass estimation.
  That will be measured separately.

**Detection limitations (Block B):**

- `trash_plastic` exhibited low detection performance (AP = 0.2513) despite being the most represented class in the training datasets.
- Diagnostic analysis showed that approximately 71% of plastic instances were predicted as background, indicating a predominantly missed-detection problem.
- Plastic objects have substantially smaller median bounding-box areas than other classes, and a large proportion originate from RiSID's elevated river-surface imagery.
- The extent to which these limitations affect close-range underwater detection remains to be experimentally verified.

## Datasets Used

| Dataset | Role | Size | License / Attribution |
|---|---|---|---|
| [UIEB](https://li-chongyi.github.io/proj_benchmark.html) | Block A, PSNR/SSIM | 890 pairs | Academic use |
| [EUVP](http://irvlab.cs.umn.edu/resources/euvp-dataset) | Block A, PSNR/SSIM | 12,000+ pairs | Academic use |
| [TUB](https://huggingface.co/datasets/vapaau/TUB) | Block A, turbid water | 33 tank scenes, 4 cameras, 10 turbidity levels | CC BY 4.0 (Aalborg University) — requires attribution |
| [RUIE](https://github.com/dlut-dimt/Realworld-Underwater-Image-Enhancement-RUIE-Benchmark) | Block A, no-reference eval | ~3,930 images | Academic / non-commercial use |
| [RiSID](https://doi.org/10.5281/zenodo.15533743) | Block B, first experiment only | — | CC BY 4.0 (Kataoka, Yoshida & Yamamoto, 2025) — requires attribution |
| [TrashCan](https://conservancy.umn.edu/handle/11299/214865) | Block B, detection | 6,008 train / 1,204 val images (Material version) | Free for academic/research use; JAMSTEC permission required for commercial use (Hong, Fulton & Sattar, 2020) |
| [WPBB](https://github.com/fedezocco/MoreEffEffDetsAndWPBB-TensorFlow/tree/main/WPBB_dataset) | Block B, first experiment only | 900 images (720 train / 180 val) | No explicit license published; released publicly by Van (2022) alongside the associated paper |

Datasets are not included in this repository due to size and licensing;
see `vision/data/public_datasets/` structure below for how to place them
locally.

## How to Reproduce

Requires **Python 3.10** (pinned, not 3.10+) — required for NVIDIA Jetson
JetPack 6.x / PyTorch `cp310` wheel compatibility, needed for future
deployment to embedded hardware.

```bash
git clone https://github.com/NoeMonsivais/hydro-trash-vision.git
cd hydro-trash-vision
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the datasets under `vision/data/public_datasets/` following this structure:

```
UIEB/raw-890/, UIEB/reference-890/
EUVP/Paired/<scene>/trainA/, trainB/   (scenes: underwater_imagenet, underwater_scenes, underwater_dark)
RUIE/UIQS/<A-E>/
TUB/images/, TUB/av_turbidity.csv
```

Run the classical baseline evaluation:

```bash
python vision/src/restoration/evaluate_restoration.py
```

Writes `vision/docs/metrics_log.md` with PSNR/SSIM and UIQM/UCIQE results.
It replaces the whole file, including the CNN and detection sections that
were added by hand, so restore those from Git afterwards.

Generate the train/val/test split and train the CNN baseline:

```bash
python vision/src/restoration/dataset.py
python vision/src/restoration/train_restoration.py
```

Evaluate the trained CNN on the held-out test split:

```bash
python vision/src/restoration/evaluate_deep_model.py
```

Compare the restoration methods on the same photos:

```bash
python -m vision.src.restoration.compare_equal_change
python -m vision.src.restoration.compare_turbidity
python -m vision.src.restoration.compare_photo_size
```

They need the weights of the CNN in `vision/checkpoints/restoration_cnn/`
and those of `ColorUNet` in `vision/checkpoints/color_unet/`. Weights are
not included, and the training program of `ColorUNet` will be added once
its recipe is final. The download command for TUB and the expected output
are in `vision/docs/restoration_comparison.md`.

For the first Block B experiment (detection), place TrashCan, RiSID, and
WPBB under `vision/data/public_datasets/`, then convert annotations to a
unified YOLO-format dataset:

```bash
python vision/src/detection/convert_annotations.py
```

Run a quick local smoke test of the detection training script (CPU, small
fraction of data, 2 epochs):

```bash
python vision/src/detection/train_yolo.py
```

Build dataset v2 from TrashCan (without `--write` it only prints the
report):

```bash
python -m vision.src.detection.dataset_v2.build --write
```

The initial full training experiment was performed on Kaggle with GPU acceleration, using both small (`s`) model variants for 70 epochs.

The repository keeps `SMOKE_TEST=True` as the safe default. Reproducing the full training experiment requires explicitly disabling smoke-test mode in the training environment and configuring the dataset paths and GPU resources.

The experiment configuration is defined in `vision/src/detection/train_yolo.py`. Dataset class definitions and reproducible splits are stored under `vision/configs/`.

Full experiment results and known limitations are documented in `vision/docs/metrics_log.md`.

### Testing and Validation

The code is validated through automated tests using `pytest`. Run all of
them from the repository root; they need no dataset or trained weights:

```bash
python -m pytest -q vision/tests
```

| Area | Tests |
|---|---:|
| Data contracts | 76 |
| Pipeline coordinator | 20 |
| Restoration: adapters, networks, and comparisons | 59 |
| Detection adapter | 46 |
| Dataset v2 | 466 |
| **Total** | **667** |

Validation environment:

- Python 3.10
- CPU only

These tests validate data integrity, interface compatibility,
restoration preprocessing, image geometry, checkpoint loading,
error handling, and pipeline coordination.

Restoration adapter tests use simulated CNN behavior and temporary
model weights where appropriate. They do not establish restoration
quality for the trained CNN checkpoint.

Full end-to-end inference with trained detection models, physical
mass calibration, and deployment performance remains to be
experimentally validated.

#### AI-Assisted Development

AI assistance was used to support the design of test cases,
test doubles, and implementation review, and to draft code and
documentation, including `ColorUNet` and the restoration comparisons.

Reported test outcomes were obtained through local execution
using `pytest`. AI-generated suggestions and test designs
were reviewed as development artifacts and are not treated
as substitutes for experimental evidence.

## Project Status

- [x] Classical restoration baseline implemented and formally measured
- [x] Deep learning restoration (simple CNN encoder-decoder) trained and evaluated
- [x] Restoration methods compared on the same photos, including a published one
- [x] Second restoration network (`ColorUNet`) implemented
  - [ ] Final training with sea and tank photos, three seeds
  - [ ] Training program and recipe added to the repository
  - [ ] Final figures on the test photos
  - [ ] Effect of restoration on detection and mass estimation
- [x] Restoration of photos larger than 256 x 256
- [x] Shared inference data contracts implemented and validated
- [x] Modular pipeline coordinator implemented through dependency injection
- [x] Classical and CNN restoration inference adapters implemented
- [x] Automated validation: 667 test cases passed
- [ ] Detection
  - [x] Unified 9-class scheme defined and verified
  - [x] Annotation conversion to YOLO format (COCO + PASCAL VOC sources)
  - [x] Training script with weighted oversampling, verified via smoke test
  - [x] Initial full training run completed (70 epochs, YOLOv8s and YOLO26s)
  - [x] Initial architecture comparison completed; YOLOv8s selected as current baseline
  - [x] YOLOv8s inference adapter for the modular pipeline
  - [x] Initial `trash_plastic` detection limitation diagnosed and documented
  - [x] Dataset v2 built from TrashCan, with no video group in two splits
  - [ ] Train and evaluate the detector on dataset v2
  - [ ] Evaluate the detector on our own tank photos
- [ ] Validate end-to-end inference using trained restoration and detection checkpoints
- [ ] Mass estimation
  - [ ] Real area of an object from two camera positions
  - [ ] Relation between area and clean, dry mass, with weighed objects
  - [ ] Validation in the tank
- [ ] Full-pipeline latency and resource benchmarking
- [x] Modular repository structure, frozen `requirements.txt`

## Author

Noe Monsivais
