"""Read-only contextual diagnostics; never publishes or edits musical notes."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

CORE_FEATURES = (
    "pitch_height", "duration", "listed", "confidence", "onset_difference",
    "nearby_confidence", "lower_harmonic_confidence", "log_duration",
    "confidence_logit", "bias",
)


def _note_rows(values: np.ndarray) -> np.ndarray:
    notes = np.asarray(values, dtype=float)
    if (notes.ndim != 2 or notes.shape[1] != 4 or not np.isfinite(notes).all()
            or np.any(notes[:, 0] < 0) or np.any(notes[:, 1] <= notes[:, 0])
            or np.any((notes[:, 2] < 0) | (notes[:, 2] > 127))
            or np.any(notes[:, 2] != np.floor(notes[:, 2]))
            or np.any((notes[:, 3] < 0) | (notes[:, 3] > 1))):
        raise ValueError("Invalid song-feedback note features")
    return notes


def features(notes: np.ndarray, proposals: np.ndarray) -> np.ndarray:
    notes, proposals = _note_rows(notes), _note_rows(proposals)
    nearby = np.zeros((len(notes), 5))
    proposals = proposals[np.argsort(proposals[:, 0])]
    for i, note in enumerate(notes):
        a = np.searchsorted(proposals[:, 0], note[0] - .1)
        b = np.searchsorted(proposals[:, 0], note[0] + .1, side="right")
        rows = proposals[a:b]
        if not len(rows):
            continue
        same = rows[rows[:, 2] == note[2]]
        if len(same):
            best = same[np.argmin(abs(same[:, 0] - note[0]))]
            nearby[i, :3] = 1, best[3], (best[0] - note[0]) / .1
        nearby[i, 3] = rows[:, 3].max()
        lower = rows[np.isin(note[2] - rows[:, 2], [12, 19, 24])]
        nearby[i, 4] = lower[:, 3].max() if len(lower) else 0
    duration = notes[:, 1] - notes[:, 0]
    return np.column_stack([
        np.clip((notes[:, 2] - 60) / 24, -3, 3), np.minimum(duration, 2) / 2,
        nearby, np.clip(np.log2(np.maximum(duration, .01)), -6, 2) / 4,
        logit(np.clip(notes[:, 3], 1e-5, 1 - 1e-5)), np.ones(len(notes)),
    ])


def _design(X: np.ndarray, notes: np.ndarray) -> np.ndarray:
    pitch = notes[:, 2].astype(int)
    if np.any((pitch < 0) | (pitch > 127)) or np.any(pitch != notes[:, 2]):
        raise ValueError("Invalid feedback pitch")
    duration = np.maximum(notes[:, 1] - notes[:, 0], .01)
    return np.column_stack([
        X[:, -2], np.ones(len(X)), X[:, :-2], np.eye(128)[pitch], np.eye(12)[pitch % 12],
        np.exp(-.5 * ((pitch[:, None] - np.arange(24, 109, 8)) / 6) ** 2),
        np.exp(-.5 * np.log2(duration[:, None] / [.04, .08, .16, .32, .64, 1.28]) ** 2),
    ])


def diagnose(notes: np.ndarray, examples: list[dict], threshold: float) -> dict:
    """Fit an anchored song residual against raw confidence, not an imported prior."""
    if not 0 < threshold < 1:
        raise ValueError("Choose an AI-notes threshold strictly between None and All")
    notes = _note_rows(notes)
    X = features(notes, notes)
    design = _design(X, notes)
    design[:, 0] -= logit(threshold)
    anchor = np.zeros(design.shape[1])
    anchor[0] = 1.
    parameters = anchor
    if examples:
        sample_X = np.asarray([e["features"] for e in examples], dtype=float)
        sample_notes = _note_rows(np.asarray([
            [e["start_seconds"], e["end_seconds"], e["pitch"], e["confidence"]]
            for e in examples], dtype=float))
        labels = np.asarray([e["label"] for e in examples], dtype=float)
        if (sample_X.shape != (len(examples), len(CORE_FEATURES))
                or labels.shape != (len(examples),)
                or not np.isfinite(sample_X).all() or not np.isin(labels, [0, 1]).all()):
            raise ValueError("Invalid captured feedback examples")
    if len(examples) >= 5:
        training = _design(sample_X, sample_notes)
        training[:, 0] -= logit(threshold)

        def objective(w):
            z = training @ w
            delta = w - anchor
            return (float(np.sum(np.logaddexp(0, z) - labels * z) + 2 * (delta @ delta)),
                    training.T @ (expit(z) - labels) + 4 * delta)

        result = minimize(objective, anchor, jac=True, method="L-BFGS-B",
                          bounds=((.25, 4.),) + ((-2., 2.),) * (len(anchor) - 1),
                          options={"maxiter": 500, "ftol": 1e-10})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Song feedback diagnostic failed: {result.message}")
        parameters = result.x
    before, after = design @ anchor >= 0, design @ parameters >= 0
    return {
        "eligible_reviews": len(examples), "positive_reviews": sum(e["label"] for e in examples),
        "negative_reviews": sum(1 - e["label"] for e in examples), "parameters": len(anchor),
        "baseline_kept": int(before.sum()), "shadow_kept": int(after.sum()),
        "different_suggestions": int(np.sum(before != after)),
        "updated": len(examples) >= 5, "published": False,
    }
