"""Metrics and resampling that treat the object as the sampling unit."""

from collections.abc import Callable, Sequence

import numpy as np


def mass_metrics(
    true_g: Sequence[float],
    predicted_g: Sequence[float],
) -> dict[str, float]:
    """Error summary in grams and relative terms.

    ``within_factor_2`` is the q metric of image2mass (Standley et al.,
    2017). A missed object is passed as a prediction of 0 g.
    """
    true = np.asarray(true_g, dtype=float)
    predicted = np.asarray(predicted_g, dtype=float)
    if true.shape != predicted.shape or true.ndim != 1 or true.size == 0:
        raise ValueError("paired one-dimensional values are required")
    if np.any(true <= 0) or np.any(predicted < 0):
        raise ValueError("true mass must be > 0 and predictions >= 0")

    error = predicted - true
    ratio = predicted / true
    return {
        "mae_g": float(np.abs(error).mean()),
        "bias_g": float(error.mean()),
        "median_ape": float(np.median(np.abs(error) / true)),
        "total_rel_error": float(predicted.sum() / true.sum() - 1.0),
        "within_factor_2": float(((ratio >= 0.5) & (ratio <= 2)).mean()),
    }


def bootstrap_by_object(
    object_ids: Sequence[str],
    statistic: Callable[[np.ndarray], np.ndarray],
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval from resampling whole objects.

    ``statistic`` receives row indices and returns a scalar or an array.
    """
    ids = np.asarray(object_ids, dtype=str)
    rows = [np.flatnonzero(ids == name) for name in np.unique(ids)]
    if len(rows) < 2:
        raise ValueError("at least two objects are required")
    rng = np.random.default_rng(seed)
    draws = [
        statistic(
            np.concatenate(
                [rows[i] for i in rng.integers(len(rows), size=len(rows))]
            )
        )
        for _ in range(samples)
    ]
    tail = (1.0 - confidence) / 2
    low, high = np.quantile(np.asarray(draws), [tail, 1 - tail], axis=0)
    return low, high
