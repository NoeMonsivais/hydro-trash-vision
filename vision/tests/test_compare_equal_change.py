"""Tests for the comparison at equal change."""

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.compare_equal_change import equal_change

RNG = np.random.default_rng(0)
PHOTO = RNG.integers(60, 120, (32, 48, 3), dtype=np.uint8)


def test_every_method_ends_with_the_change_of_the_mildest():
    versions = [
        PHOTO + RNG.integers(0, change, PHOTO.shape, dtype=np.uint8)
        for change in (20, 60, 100)
    ]
    mildest = peak_signal_noise_ratio(PHOTO, versions[0])
    for image in equal_change(PHOTO, versions):
        assert peak_signal_noise_ratio(PHOTO, image) == pytest.approx(
            mildest, abs=0.1
        )


def test_only_a_method_that_approaches_the_reference_gains():
    reference = PHOTO + 40
    closer, farther = equal_change(PHOTO, [PHOTO + 30, PHOTO - 50])

    before = peak_signal_noise_ratio(reference, PHOTO)
    assert peak_signal_noise_ratio(reference, closer) > before
    assert peak_signal_noise_ratio(reference, farther) < before
