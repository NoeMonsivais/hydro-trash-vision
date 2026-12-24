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
| `segmentation.py` | Box and GrabCut baselines; a learned model plugs in here |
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
  vision/tests/test_mass_models.py vision/tests/test_mass_estimator.py
```

## Assumptions to verify with real data

- The camera looks perpendicular to the port and to the tank floor.
- The housing glass is thin compared with the working distance.
- One silhouette plane represents the object: perspective across its
  height is ignored.
- Areas used to fit the mass model come from manual masks and ruler
  distances, taken through the same underwater calibration.
- Mass means clean, dry mass. Retained water and sediment are excluded.
