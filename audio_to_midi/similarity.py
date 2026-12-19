"""Beat-aligned spectral features shared by repeat prediction and SSM reports."""

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import librosa
import numpy as np

from .timebase import Grid

RATE = 22050
HOP = 256
SILENCE_DB = -60.0


def slice_edges(grid: Grid, duration: float) -> tuple[np.ndarray, int]:
    """Return complete sixteenths from the first nonnegative bar downbeat."""
    slices_per_bar = grid.bar_beats * 4
    if slices_per_bar.denominator != 1:
        raise ValueError("The meter must contain a whole number of sixteenth notes.")
    first_bar = max(0, int(np.ceil(float(grid.seconds_to_beat(0) / grid.bar_beats))))
    start = first_bar * grid.bar_beats
    count = int(np.floor(float((grid.seconds_to_beat(duration) - start) * 4)))
    if count < int(slices_per_bar) * 4:
        raise ValueError("At least four complete bars of audio are required.")
    edges = np.array([grid.beat_to_seconds(start + Fraction(i, 4)) for i in range(count + 1)])
    return edges, first_bar + 1


def pool_slices(values: np.ndarray, frame_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Average only the short-time frames inside each sixteenth-note interval."""
    indices = np.searchsorted(frame_times, edges, side="left")
    counts = np.diff(indices)
    if np.any(counts == 0):
        raise ValueError("Analysis hop is too large for this sixteenth-note grid.")
    sums = np.pad(np.cumsum(values, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    return ((sums[:, indices[1:]] - sums[:, indices[:-1]]) / counts).T.astype(np.float32)


def normalize_slices(features: np.ndarray, rms: np.ndarray) -> np.ndarray:
    """Cosine-normalize each slice; silent slices supply no similarity evidence."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = np.divide(features, norms, out=np.zeros_like(features), where=norms > 0)
    peak = float(np.max(rms))
    active = rms > peak * 10 ** (SILENCE_DB / 20) if peak > 0 else np.zeros(len(rms), dtype=bool)
    normalized[~active] = 0
    return normalized


def block_similarity(normalized: np.ndarray, block_size: int, *, stride: int | None = None) -> np.ndarray:
    """Mean aligned-slice cosine, not cosine of a pooled bar spectrum."""
    if block_size < 1:
        raise ValueError("Block size must be positive.")
    if stride is None:
        stride = block_size
    if stride < 1:
        raise ValueError("Stride must be positive.")
    starts = np.arange(0, len(normalized) - block_size + 1, stride)
    if not len(starts):
        raise ValueError("No complete blocks.")
    blocks = normalized[starts[:, None] + np.arange(block_size)].reshape(len(starts), -1)
    return np.clip((blocks @ blocks.T) / block_size, 0, 1)


def extract_features(
    path: Path, edges: np.ndarray, check: Callable[[], None] = lambda: None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    check()
    audio, _ = librosa.load(path, sr=RATE, mono=True)
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Nonfinite audio samples: {path}")
    check()
    mel = librosa.feature.melspectrogram(
        y=audio, sr=RATE, n_fft=2048, hop_length=HOP, n_mels=128, fmin=30, fmax=RATE / 2,
    )
    check()
    cqt = np.abs(librosa.cqt(
        audio, sr=RATE, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_bins=96,
        bins_per_octave=12, tuning=0.0,
    )) ** 2
    check()
    rms_frames = librosa.feature.rms(y=audio, frame_length=2048, hop_length=HOP)
    rms_times = librosa.frames_to_time(np.arange(rms_frames.shape[1]), sr=RATE, hop_length=HOP)
    rms = np.sqrt(pool_slices(rms_frames ** 2, rms_times, edges)[:, 0])
    features = {}
    for kind, power in (("mel", mel), ("cqt", cqt)):
        times = librosa.frames_to_time(np.arange(power.shape[1]), sr=RATE, hop_length=HOP)
        pooled = pool_slices(power, times, edges)
        peak = float(np.max(pooled))
        # A shared per-stem reference retains relative energy before normalization.
        features[kind] = (
            np.log1p(1000 * pooled / peak).astype(np.float32) if peak > 0 else np.zeros_like(pooled)
        )
    return features, rms
