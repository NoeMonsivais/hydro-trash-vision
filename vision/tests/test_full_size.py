"""Tests for the restoration of large photos."""

import cv2
import numpy as np

from vision.src.restoration.full_size import restore_full_size

RNG = np.random.default_rng(0)
SMOOTH = cv2.resize(RNG.integers(60, 200, (6, 8, 3), np.uint8), (800, 600))
NOISE = RNG.integers(-20, 21, SMOOTH.shape)
PHOTO = (SMOOTH + NOISE).astype(np.uint8)


def test_a_network_that_changes_nothing_returns_the_same_photo():
    restored = restore_full_size(PHOTO, lambda small: small)
    # Contrast drops a little where the photo is flat.
    assert np.abs(restored.astype(int) - PHOTO).mean() < 3


def test_the_network_always_sees_256_pixels():
    seen = []
    restore_full_size(PHOTO, lambda small: seen.append(small.shape) or small)
    assert seen == [(256, 256, 3)]


def test_the_change_reaches_the_large_photo_with_its_detail():
    def brighten(photo):
        return np.clip(photo * [1.2, 1.0, 0.9] + 10, 0, 255).astype(np.uint8)

    restored = restore_full_size(PHOTO, brighten).astype(int)
    assert np.abs(restored - brighten(PHOTO)).mean() < 4

    # Enlarging the small result instead loses the fine detail.
    small = brighten(cv2.resize(PHOTO, (256, 256)))
    enlarged = cv2.resize(small, (800, 600)).astype(int)
    assert np.abs(enlarged - brighten(PHOTO)).mean() > 8
