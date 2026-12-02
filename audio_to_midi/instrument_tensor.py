"""All-observation spectral kernel regression without a quadratic covariance matrix."""

from __future__ import annotations

import numpy as np

LENGTH_SCALES = np.array([6., 4., .025])  # Loudness dB, semitones, seconds.
BLOCK = 128


def fit_tensor(
    coordinates: np.ndarray, logs: np.ndarray, valid: np.ndarray,
    weights: np.ndarray, *, categorical_pitch: bool = False,
) -> dict:
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3 or logs.ndim != 2
            or logs.shape != valid.shape or len(coordinates) != len(logs)
            or weights.shape != (len(logs),) or not len(logs)
            or not np.isfinite(coordinates).all() or not np.isfinite(weights).all()
            or np.any(weights <= 0)):
        raise ValueError("Instrument tensor requires finite coordinates and positive observation weights.")
    for start in range(0, len(logs), BLOCK):
        if not np.isfinite(logs[start:start + BLOCK][valid[start:start + BLOCK]]).all():
            raise ValueError("Instrument tensor contains invalid measured spectral values.")
    if not valid.any():
        raise ValueError("Instrument tensor has no supported spectral observations.")
    return {
        "coordinates": coordinates, "logs": logs, "valid": valid, "weights": weights,
        "bins": logs.shape[1], "categorical_pitch": categorical_pitch,
    }


def _log_kernel(model: dict, queries: np.ndarray, start: int, end: int) -> np.ndarray:
    coordinates = model["coordinates"][start:end]
    difference = (queries[:, None, :] - coordinates[None, :, :]) / LENGTH_SCALES
    result = -.5 * np.sum(difference ** 2, axis=2) + np.log(model["weights"][start:end])
    if model["categorical_pitch"]:
        result[queries[:, None, 1] != coordinates[None, :, 1]] = -np.inf
    return result


def predict_tensor(model: dict, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.isfinite(coordinates).all():
        raise ValueError("Instrument tensor queries require finite loudness, pitch and time.")
    means = np.empty((len(coordinates), model["bins"]))
    uncertainty = np.empty_like(means)
    for first in range(0, len(coordinates), 16):
        queries = coordinates[first:first + 16]
        maximum = np.full(len(queries), -np.inf)
        for start in range(0, len(model["logs"]), BLOCK):
            maximum = np.maximum(maximum, _log_kernel(model, queries, start, start + BLOCK).max(axis=1))
        if not np.isfinite(maximum).all():
            raise ValueError("No recorded observations exist for a requested drum voice.")
        numerator = np.zeros((len(queries), model["bins"]))
        denominator = np.zeros_like(numerator)
        for start in range(0, len(model["logs"]), BLOCK):
            end = start + BLOCK
            log_kernel = _log_kernel(model, queries, start, end)
            # The finite floor keeps supported bands stable during distant extrapolation.
            kernel = np.where(np.isfinite(log_kernel),
                              np.exp(np.maximum(log_kernel - maximum[:, None], -700)), 0)
            valid = model["valid"][start:end]
            numerator += kernel @ np.where(valid, model["logs"][start:end], 0.)
            denominator += kernel @ valid.astype(float)
        result = np.full_like(numerator, np.nan)
        np.divide(numerator, denominator, out=result, where=denominator > 0)
        means[first:first + len(queries)] = result
        uncertainty[first:first + len(queries)] = 1 / (1 + denominator)
    return means, uncertainty
