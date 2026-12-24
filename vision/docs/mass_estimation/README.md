# Block C: mass estimation

Status: code skeleton tested on synthetic data. There is no real
calibration yet, so the estimator reports `uncalibrated` by default.

## Measurement chain

```
mask -> angular area a -> projected area A = a * (Z + Z0)^2 -> mass
```

- `a`: mask area on the normalized image plane, after undistortion.
- `Z`: distance from the camera port to the object's silhouette plane.
- `Z0`: port offset, about 1.333 times the pupil-to-port distance.
- `ln(m) = c[group] + b * ln(A)`, fitted on weighed objects.

First-order relative error:

```
s_A^2 = s_mask^2 + (2 s_Z / (Z + Z0))^2 + (2 s_Z0 / (Z + Z0))^2 + (2 s_f / f)^2
s_m^2 = s_model^2 + (b * s_A)^2
```

## Modules (`vision/src/mass_estimation`)

| Module | Role |
|---|---|
| `refraction.py` | Exact flat-port ray tracing, for simulation and checks |
| `camera.py`, `calibrate_camera.py` | Underwater calibration, angular area, port offset |
| `ranging.py` | Fixed distance, lasers, stereo, ultrasound: one shared record |
| `segmentation.py` | Box, GrabCut, and MobileSAM prompted with the detection box |
| `evaluate_masks.py` | Compares them with TrashCan reference masks |
| `area.py` | Projected area with separate error terms |
| `mass_models.py` | Global mean, group mean, areal, and power models |
| `shell.py` | Expected coefficients for thin-walled objects |
| `estimator.py` | Adapter for the pipeline coordinator |
| `evaluation.py`, `budget.py` | Metrics by object and error budget in grams |
| `records.py` | Weighing log, see `objects_template.csv` |
| `simulate.py` | Synthetic tank campaign, not experimental evidence |

## Commands

```bash
python -m vision.src.mass_estimation.simulate
python -m vision.src.mass_estimation.calibrate_camera --help
python -m pytest vision/tests/test_mass_optics.py \
  vision/tests/test_mass_models.py vision/tests/test_mass_estimator.py \
  vision/tests/test_mask_evaluation.py
```

## Choosing the segmentation method

`evaluate_masks` gives every method the same annotated box, on objects
from the validation split of dataset v2 (separated by dive). MobileSAM
needs no training, so its result decides whether training a
segmentation model is worth the GPU time.

```bash
python -m vision.src.mass_estimation.evaluate_masks --limit 20
python -m vision.src.mass_estimation.evaluate_masks --limit 300
```

It needs TrashCan under `vision/data/public_datasets/TrashCan`, runs on
a CPU, and writes `runs/masks/summary.json`. Do not run it on the test
split. Annotated boxes are better than detected ones, so these results
are an upper bound for the full system.

### Result on 300 validation objects (26 groups)

| Method | Mean IoU (95 % interval by group) | Median area ratio | Spread (log) | No mask |
|---|---|---|---|---|
| Box | 0.576 (0.498 to 0.643) | 1.59 | 0.22 | 0 |
| GrabCut | 0.376 (0.292 to 0.464) | 0.46 | 0.95 | 35 |
| MobileSAM | 0.718 (0.663 to 0.769) | 0.91 | 0.20 | 0 |

MobileSAM is the default choice for now. In a visual check of 12
objects, GrabCut often locked onto the text overlaid on the video, which
the project's own camera will not have, and several reference outlines
were looser than the object. The spread of 0.20 therefore mixes
annotation and segmentation error. It must be measured again on tank
photos with manual masks. Full numbers: `mask_comparison_val.json`.

These 300 objects come from the validation split of dataset v2. The
object-type dataset (`detection_types_split.json`) uses another split,
so some may fall in its test split. Exclude them from any final mask
test; `evaluate_masks --limit 300 --seed 0` lists them in `objects.csv`.

Images: TrashCan 1.0 (Hong, Fulton and Sattar, 2020), JAMSTEC.

## Assumptions to verify with real data

- The camera looks perpendicular to the port and to the tank floor.
- The housing glass is thin compared with the working distance.
- One silhouette plane represents the object: perspective across its
  height is ignored.
- Areas used to fit the mass model come from manual masks and ruler
  distances, taken through the same underwater calibration.
- Mass means clean, dry mass. Retained water and sediment are excluded.
