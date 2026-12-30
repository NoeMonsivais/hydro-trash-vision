"""Tests for the method of the reference paper."""

import numpy as np

from vision.src.restoration.paper_method import (
    PUBLISHED,
    balance_color,
    psnr_8_bits,
    rayleigh_stretch,
    remove_noise,
    restore_paper_method,
)

RNG = np.random.default_rng(0)


def test_stage_1_reduces_noise():
    noisy = RNG.normal(120, 10, (64, 64, 3)).astype(np.uint8)
    assert remove_noise(noisy).std() < noisy.std()


def test_stage_2_uses_the_full_range():
    hazy = RNG.integers(100, 140, (64, 64, 3), dtype=np.uint8)
    stretched = rayleigh_stretch(hazy)
    assert stretched.min() == 0
    assert stretched.max() == 255


def test_stage_3_limits_the_red_gain():
    bluish = np.full((8, 8, 3), (120, 120, 20), dtype=np.uint8)
    assert balance_color(bluish)[0, 0, 2] == 30  # 20 x 1.5


def test_output_keeps_size_and_type():
    image = RNG.integers(0, 256, (45, 70, 3), dtype=np.uint8)
    restored = restore_paper_method(image)
    assert restored.shape == image.shape
    assert restored.dtype == np.uint8


def test_published_settings_do_not_stretch_the_range():
    hazy = RNG.integers(100, 140, (64, 64, 3), dtype=np.uint8)
    assert np.ptp(rayleigh_stretch(hazy, PUBLISHED)) < 40


def test_8_bit_psnr_gives_noise_a_good_score():
    photo, noise = RNG.integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    assert 27 < psnr_8_bits(photo, noise) < 29
