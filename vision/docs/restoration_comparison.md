# Comparison of restoration methods

Date: 2026-12-29

Status: Final figures, on test photos, with the training closed.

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
| `unet_sea` | `ColorUNet` trained with UIEB, first training, one seed |
| `unet_tank0`, `1`, `2` | `ColorUNet` with its final training, three seeds |

`ColorUNet` (`color_unet.py`) predicts what to change instead of drawing
the photo again. A color branch predicts one color change for the whole
photo, and a U-Net adds a correction to each pixel. It has 905,775
parameters; the first CNN has 1,809,859.

### The final training

- On average, half of each batch comes from the 712 training photos of UIEB
  and half from 17 tank scenes of TUB, up to 25 NTU.
- Every tank photo is cut at random each time it is used, from 35 to 100%
  of each side. All TUB scenes share the tank and the framing, and without
  the cuts the network learned to rely on them.
- 6000 steps of 16 photos at 256x256, AdamW with a learning rate of 3e-4,
  and L1 loss plus 0.2 of SSIM loss.
- Seeds 0, 1, and 2. The one to use is seed 0, the best on validation. It
  was chosen before opening the test photos.

### The published method

[Ajith et al., "Revitalising Ocean Ecosystems" (2024)](https://doi.org/10.1145/3665026.3665034)
do not publish their code, and the text leaves some values open. We chose
those values in favor of the method: they were among the best of 129
combinations on 120 UIEB training photos.

Their table reports PSNR against the **unrestored** photo, so it says how
little a method changes the photo, not how clean the result is. With a
second group of values, fitted to one image of their Figure 2, our version
gives this on their six TrashCan frames:

| Mean PSNR against the original photo | Published | Our version |
| --- | ---: | ---: |
| After stage 1 (noise) | 37.0 | 36.6 |
| After stage 3 (final), computed with 8-bit integers | 28.6 | 28.4 |
| After stage 3 (final), usual PSNR | 28.6 | 20.3 |

We only get close to their final figure when PSNR is computed with 8-bit
integers, which start again from 0 after 255. The authors have not
confirmed how they computed it.

The comparisons below use the first group, because it scores better against
clean photos: 19.6 dB against 15.4 on the sea validation photos. The rows
are named "our version" because they are not the results of the authors.

## 3. Photos

- **Sea:** photos of UIEB. Their references were chosen by people among the
  results of several enhancement methods.
- **Tank:** photos of TUB up to 25 NTU. The reference is the same scene and
  camera in clear water.

| Use | Sea | Tank |
| --- | --- | --- |
| Validation, for every decision | 89 photos | 112 photos, scenes 9, 18, 20, and 24 |
| Test, for the final figures | 89 photos | 200 photos, scenes 3, 5, 6, 21, 25, and 28 |

The programs of section 7 only read the validation photos.

## 4. Measures

- **Complete:** PSNR against the clean reference after the full restoration.
- **Equal change:** on each photo, every method is weakened until it changes
  it as little as the mildest of them. Then it is scored against the clean
  reference. A method cannot win only because it changes the photo more.
  With strength `s`, `result = original + s * (restored - original)`, and
  `s` is computed directly from `PSNR(s) = PSNR(1) - 20 * log10(s)`.
- **By turbidity:** the clear water of the TUB tank looks yellowish. Before
  scoring, each photo gets the single color change that brings it closest
  to the reference, so that no method wins or loses because of that tint.
- **Intervals:** 95%, by bootstrap over the sea photos and the tank scenes.

## 5. Results

### Test photos

Mean PSNR in dB. Networks trained with several seeds show their mean.

| Method | Sea, complete | Sea, equal change | Tank, 0-8 NTU | Tank, 8-18 NTU | Tank, 18-25 NTU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched photo | 16.7 | 16.7 | 26.3 | 21.6 | 19.6 |
| Classical | 14.4 | 18.4 | 24.8 | 21.2 | 19.1 |
| Ajith et al. (our version) | 19.3 | 19.9 | 26.3 | 21.5 | 19.5 |
| First CNN, original training | 18.9 | 19.3 | 25.4 | 20.6 | 18.7 |
| First CNN, final training | 20.0 | 20.0 | 28.9 | 23.3 | 20.4 |
| `ColorUNet`, sea photos only | 24.1 | 22.1 | 26.4 | 21.5 | 19.3 |
| **`ColorUNet`, final training** | **24.1** | **22.1** | **30.1** | **24.3** | **21.2** |

Advantage of `ColorUNet` over our version of the published method:

| Photos | Gain in dB | 95% interval |
| --- | ---: | ---: |
| Tank | 2.8 | 2.3 to 3.4 |
| Sea, complete | 4.8 | 4.0 to 5.7 |
| Sea, equal change | 2.2 | 1.7 to 2.6 |

### What each part adds

Each control changes one thing of the final training and has three seeds.
The figures are the dB gained by adding the part.

| Part | Tank, validation | Sea, validation | Tank, test | Sea, test |
| --- | ---: | ---: | ---: | ---: |
| `ColorUNet` instead of the first CNN | +1.27 | +3.94 | +1.03 | +4.11 |
| Tank photos in the training | +3.00 | -0.35 | +2.79 | +0.05 |
| Global color branch | -0.01 | +0.32 | +0.01 | +0.24 |
| Extra loss term for the edges | -0.05 | -0.05 | -0.02 | -0.15 |

The rules were written before training the controls, and they only used
validation. The edge term had to gain 0.2 dB to stay, so it was left out.
The color branch stays, because without it the sea photos lose more than
0.1 dB.

### Validation photos

This is the output of the programs of section 7.

```
89 photos, 17.84 dB without restoration
method       full  equal   gain  improved
classical   13.84  18.55  +0.72       66%
paper       19.61  20.73  +2.89       88%
cnn         19.68  20.07  +2.24       83%
unet_sea    24.71  22.85  +5.01       92%
unet_tank0  24.62  22.83  +5.00       91%
unet_tank1  24.42  22.74  +4.90       90%
unet_tank2  24.32  22.72  +4.89       89%
```

```
112 photos, PSNR in dB against clear water
NTU            0-8    8-18   18-25
untouched     24.3    21.3    19.3
classical     23.8    21.8    19.3
paper         24.8    21.4    19.1
cnn           23.7    20.7    18.6
unet_sea      24.7    21.6    19.1
unet_tank0    28.4    25.5    21.7
unet_tank1    28.3    25.4    21.5
unet_tank2    28.4    25.2    21.5
```

### Large photos

The network was trained at 256x256. `direct` runs it on the large photo.
`transferred` runs it at 256x256 and applies its change to the large photo
with the [fast guided filter of He and Sun (2015)](https://arxiv.org/abs/1505.00996)
(`full_size.py`). One of every eight tank validation photos, with
`unet_tank0`; the seconds depend on the computer.

```
PSNR in dB against clear water, and seconds per photo
size             untouched          direct     transferred
480x270        22.6  0.00s     26.0  0.13s     26.1  0.07s
960x540        22.6  0.00s     25.0  0.52s     25.9  0.08s
1920x1080      22.5  0.00s     23.9  2.35s     25.8  0.12s
```

- `direct` loses most of its advantage as the photo grows.
- `transferred` keeps it. It looks softer, because the network only decides
  the change at 256x256.

## 6. Limits

- **`ColorUNet` still relies partly on seeing the whole tank.** On a region
  of the test photos it gains 2.0 dB when the network sees the whole photo,
  and 1.1 dB when it sees that region alone. Without the random cuts it was
  2.3 and 0.3 dB. The cuts cost 0.6 dB on the whole tank photo.
- **The test photos were opened twice.** The first time, with a training
  without cuts, showed the problem above and led to the cuts. That change
  was then decided on validation photos. The figures of this document come
  from the second time, and no other decision may use them.
- **One tank, one kind of turbidity.** TUB is clouded with oat milk. River
  sediment scatters light differently, so this must be repeated with photos
  of our own tank.
- **PSNR is not the final goal.** In a first check, restoring the photos
  before a detector trained on unrestored ones made it worse. A detector
  trained with both, and the effect on mass estimation, are pending.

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
`compare_photo_size` uses `unet_tank0.pt` unless it receives another name.

`paper_method.py` and `strength.py` also run on the six TrashCan frames of
the published table, given the folder that contains them:

```bash
python -m vision.src.restoration.paper_method <folder>
python -m vision.src.restoration.strength <folder>
```

## 8. Pending

1. Add the training program to the repository, and the one that measures
   the test photos.
2. Repeat the measurement with photos of our own tank.
3. Measure the effect on detection and mass estimation.
