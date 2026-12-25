"""Tests for the comparison at equal change."""

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.compare_equal_change import (
    TARGET_DB,
    limit_change,
)

RNG = np.random.default_rng(0)
PHOTO = RNG.integers(60, 120, (32, 48, 3), dtype=np.uint8)


@pytest.mark.parametrize("change", [20, 60])
def test_mild_and_strong_methods_end_with_the_same_change(change):
    restored = PHOTO + RNG.integers(0, change, PHOTO.shape, dtype=np.uint8)
    limited = limit_change(PHOTO, restored)
    assert peak_signal_noise_ratio(PHOTO, limited) == pytest.approx(
        TARGET_DB, abs=0.1
    )


def test_only_a_method_that_approaches_the_reference_gains():
    reference = PHOTO + 40
    closer = limit_change(PHOTO, PHOTO + 30)
    farther = limit_change(PHOTO, PHOTO - 30)

    before = peak_signal_noise_ratio(reference, PHOTO)
    assert peak_signal_noise_ratio(reference, closer) > before
    assert peak_signal_noise_ratio(reference, farther) < before
