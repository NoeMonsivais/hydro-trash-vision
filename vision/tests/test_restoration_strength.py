"""Tests for the adjustable restoration strength."""

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.strength import (
    apply_strength,
    strength_for_psnr,
)

RNG = np.random.default_rng(0)
ORIGINAL = RNG.integers(60, 120, (32, 48, 3), dtype=np.uint8)
RESTORED = RNG.integers(90, 200, (32, 48, 3), dtype=np.uint8)


def test_zero_keeps_the_original_and_one_applies_everything():
    assert np.array_equal(apply_strength(ORIGINAL, RESTORED, 0.0), ORIGINAL)
    assert np.array_equal(apply_strength(ORIGINAL, RESTORED, 1.0), RESTORED)


@pytest.mark.parametrize("target_db", [20.0, 28.61, 35.0])
def test_strength_reaches_the_target_psnr(target_db):
    strength = strength_for_psnr(ORIGINAL, RESTORED, target_db)
    blended = apply_strength(ORIGINAL, RESTORED, strength)

    assert peak_signal_noise_ratio(ORIGINAL, blended) == pytest.approx(
        target_db, abs=0.1
    )


def test_strength_never_exceeds_the_full_restoration():
    assert strength_for_psnr(ORIGINAL, RESTORED, 5.0) == 1.0
