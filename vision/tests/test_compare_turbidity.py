"""Tests for the comparison by turbidity."""

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration import compare_turbidity

RNG = np.random.default_rng(0)
CLEAR = RNG.integers(40, 200, (32, 48, 3), dtype=np.uint8)


def test_a_color_tint_is_not_penalized():
    tinted = (CLEAR * [0.7, 0.9, 1.0] + 20).astype(np.uint8)
    matched = compare_turbidity.match_color(tinted, CLEAR)
    assert peak_signal_noise_ratio(CLEAR, matched) > 45


def test_lost_detail_is_still_penalized():
    blurred = cv2.blur(CLEAR, (9, 9))
    matched = compare_turbidity.match_color(blurred, CLEAR)
    assert peak_signal_noise_ratio(CLEAR, matched) < 20


def test_photos_are_paired_with_clear_water(tmp_path, monkeypatch):
    # Stage 1 is clear water and turbidity grows 4 NTU per stage, so stages
    # 2 to 6 are below the limit of 25 NTU.
    (tmp_path / "images").mkdir()
    rows = ["Exp_id,stage,avg,std"]
    for stage in range(1, 11):
        rows.append(f"Exp9,{stage},{4 * stage},0")
        photo = np.full((8, 8, 3), 10 * stage, dtype=np.uint8)
        name = f"Exp9_Cam1_Stage{stage:02d}.jpg"
        cv2.imwrite(str(tmp_path / "images" / name), photo)
    (tmp_path / "av_turbidity.csv").write_text("\n".join(rows))

    monkeypatch.setattr(compare_turbidity, "TUB", tmp_path)
    monkeypatch.setattr(compare_turbidity, "SCENES", (9,))
    monkeypatch.setattr(compare_turbidity, "CAMERAS", (1,))
    photos = compare_turbidity.load_photos()

    assert [turbidity for turbidity, _, _ in photos] == [8, 12, 16, 20, 24]
    assert all(clear.mean() == 10 for _, _, clear in photos)
    assert [turbid.mean() for _, turbid, _ in photos] == [20, 30, 40, 50, 60]
