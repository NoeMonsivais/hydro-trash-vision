# Comparison of restoration methods

Date: 2026-12-25

Status: Validation results. The final figures, on test photos, are pending.

## 1. Question

Which method brings an underwater photo closest to a clean one, on sea
photos and in turbid water? Until now each method had been measured on
different photos. Here all of them restore the same ones.

## 2. Methods

| Name in the tables | Method |
| --- | --- |
| `untouched` | The photo without restoration |
| `classical` | White balance, CLAHE, and dark channel prior (`classical.py`) |
| `paper` | Our version of Ajith et al. (2024) (`paper_method.py`) |
| `cnn` | First CNN of the project (`deep_model.py`) |
| `unet_sea` | `ColorUNet` trained with UIEB, one seed |
| `unet_tank` | `ColorUNet` trained with UIEB and TUB, short trial |

`ColorUNet` (`color_unet.py`) predicts what to change instead of drawing
the photo again. A color branch predicts one color change for the whole
photo, and a U-Net adds a correction to each pixel. It has 905,775
parameters; the first CNN has 1,809,859.

### The published method

[Ajith et al., "Revitalising Ocean Ecosystems" (2024)](https://doi.org/10.1145/3665026.3665034)
do not publish their code, and the text leaves some values open. We chose
those values in favor of the method: they were among the best of 129
combinations on 120 UIEB training photos.

Their table reports PSNR against the **unrestored** photo, so it says how
little a method changes the photo, not how clean the result is. On their
six TrashCan frames our version gives:

| Mean PSNR against the original photo | Published | Our version |
| --- | ---: | ---: |
| After stage 1 (noise) | 37.0 | 39.4 |
| After stage 3 (final) | 28.6 | 21.6 |

Stage 1 is close. The final result is not: the steps in the text change
the photo more than their figures say. For this reason our rows are named
"our version", and they are not the results of the authors.

## 3. Photos

- **Sea:** the 89 validation photos of UIEB. Their references were chosen
  by people among the results of several enhancement methods.
- **Tank:** 112 photos of TUB, scenes 9, 18, 20, and 24, up to 25 NTU. The
  reference is the same scene and camera in clear water.

TUB scenes 3, 5, 6, 21, 25, and 28 and the UIEB test split are kept for
the final figures. The programs described here do not read them.

## 4. Measures

- **Complete:** PSNR against the clean reference after the full restoration.
- **Equal change:** every method is first weakened until its PSNR against
  the original photo is 28.61 dB, the mean published by Ajith et al. Then
  it is scored against the clean reference. A method cannot win only
  because it changes the photo more. With strength `s`,
  `result = original + s * (restored - original)`, and `s` is computed
  directly from `PSNR(s) = PSNR(1) - 20 * log10(s)`.
- **By turbidity:** the clear water of the TUB tank looks yellowish. Before
  scoring, each photo gets the single color change that brings it closest
  to the reference, so that no method wins or loses because of that tint.

## 5. Results

### Sea photos

```
89 photos, 17.84 dB without restoration
method       full  equal   gain  improved
classical   13.84  18.33  +0.49       79%
paper       19.61  19.14  +1.31       92%
cnn         19.68  18.86  +1.03       91%
unet_sea    24.71  19.71  +1.87       94%
unet_tank   24.54  19.68  +1.84       94%
```

- The first CNN ties with the published method when both are complete, and
  is 0.3 dB below it at equal change.
- `ColorUNet` is 5.1 dB above our version of the published method when
  complete, and 0.6 dB above it at equal change.

### Turbid water

```
112 photos, PSNR in dB against clear water
NTU            0-8    8-18   18-25
untouched     24.3    21.3    19.3
classical     23.8    21.8    19.3
paper         24.8    21.4    19.1
cnn           23.7    20.7    18.6
unet_sea      24.7    21.6    19.1
unet_tank     27.2    23.9    20.9
```

- No method trained or tuned without tank photos moves more than 0.7 dB
  away from the untouched photo, up or down.
- With tank photos in the training, the same network gains between 1.6 and
  2.9 dB.

### Large photos

The network was trained at 256x256. `direct` runs it on the large photo.
`transferred` runs it at 256x256 and applies its change to the large photo
with the [fast guided filter of He and Sun (2015)](https://arxiv.org/abs/1505.00996)
(`full_size.py`). One of every eight tank photos, with `unet_tank`; the
seconds depend on the computer.

```
PSNR in dB against clear water, and seconds per photo
size             untouched          direct     transferred
480x270        22.6  0.00s     25.0  0.16s     24.9  0.09s
960x540        22.6  0.00s     23.9  0.70s     24.8  0.09s
1920x1080      22.5  0.00s     23.1  2.88s     24.8  0.12s
```

- `direct` loses most of its advantage as the photo grows.
- `transferred` keeps it. It looks softer, because the network only decides
  the change at 256x256.

## 6. Limits

- **These are validation photos.** `unet_sea` is the checkpoint that scored
  best on these same 89 photos, so its figure may be slightly optimistic.
- **`unet_tank` partly relies on the layout of the tank.** All TUB scenes
  share the tank, the board, and the framing. In a separate check, not
  included here yet, a longer training with the same kind of photos gained
  2.3 dB on a region seen within its photo, and only 0.3 dB when the
  network saw that region alone. The next training uses random crops.
- **The test photos have been looked at once.** The check above used the TUB
  test scenes, and it led to the random crops. That change was then tested
  on validation scenes only, and the test photos must not guide any other
  decision.
- **One tank, one kind of turbidity.** TUB is clouded with oat milk. River
  sediment scatters light differently, so this must be repeated with photos
  of our own tank.
- **PSNR is not the final goal.** Whether restoration helps detection and
  mass estimation has to be measured separately.

## 7. Run it

Place UIEB as described in the README. Download the TUB photos (21 MB) from
the repository root:

```bash
(
mkdir -p vision/data/public_datasets/TUB/images &&
cd vision/data/public_datasets/TUB/images &&
base=https://huggingface.co/datasets/vapaau/TUB/resolve/main &&
curl -sSfL -o ../av_turbidity.csv $base/av_turbidity.csv &&
curl -sSfL --parallel --remote-name-all \
  "$base/images/Exp{9,18,20,24}_Cam[1-4]_Stage[01-10].jpg"
)
```

Then:

```bash
python -m vision.src.restoration.compare_equal_change
python -m vision.src.restoration.compare_turbidity
python -m vision.src.restoration.compare_photo_size
```

The weights are not in the repository. The CNN goes in
`vision/checkpoints/restoration_cnn/best_model.pt`, and every `.pt` file of
`vision/checkpoints/color_unet/` becomes a row with the name of the file.

`paper_method.py` and `strength.py` also run on the six TrashCan frames of
the published table, given the folder that contains them:

```bash
python -m vision.src.restoration.paper_method <folder>
python -m vision.src.restoration.strength <folder>
```

## 8. Pending

1. Train `ColorUNet` with sea photos and random crops of tank photos, with
   three seeds.
2. Train the same recipe with other networks and without tank photos, to
   know what each part contributes.
3. Add the training program and its recipe to the repository.
4. Measure the final figures on the test photos.
5. Measure the effect on detection and mass estimation.
