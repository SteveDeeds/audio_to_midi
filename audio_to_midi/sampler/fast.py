"""Bounded-block transforms and compiled all-bin sustain recurrence."""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.fft import irfft, rfft
from scipy.signal import get_window


@lru_cache(maxsize=16)
def hann(fft: int) -> np.ndarray:
    window = get_window("hann", fft, fftbins=True)
    window.setflags(write=False)
    return window


def stft(audio: np.ndarray, fft: int, hop: int, *, out: np.ndarray | None = None) -> np.ndarray:
    padded = np.pad(audio, fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft)[::hop]
    shape = (fft // 2 + 1, len(frames))
    if out is None:
        out = np.empty(shape, dtype=np.complex128, order="F")
    elif out.shape != shape or out.dtype != np.complex128:
        raise ValueError("Fast STFT output must be a full-sized complex128 buffer.")
    block = max(1, min(128, 1048576 // fft))
    window = hann(fft)
    for first in range(0, len(frames), block):
        last = min(first + block, len(frames))
        out[:, first:last] = rfft(frames[first:last] * window, axis=1).T
    return out


@njit(cache=True, nogil=True)
def overlap_add(frames, window, hop, offset, audio, weight):
    for frame in range(len(frames)):
        for point in range(len(window)):
            index = (offset + frame) * hop + point
            audio[index] += frames[frame, point] * window[point]
            weight[index] += window[point] * window[point]


def istft(spectrum: np.ndarray, samples: int, fft: int, hop: int) -> np.ndarray:
    length = (spectrum.shape[1] - 1) * hop + fft
    audio, weight = np.zeros(length), np.zeros(length)
    block = max(1, min(128, 1048576 // fft))
    window = hann(fft)
    for first in range(0, spectrum.shape[1], block):
        last = min(first + block, spectrum.shape[1])
        frames = irfft(spectrum[:, first:last].T, n=fft, axis=1)
        overlap_add(frames, window, hop, first, audio, weight)
    start = fft // 2
    result, normalization = audio[start:start + samples], weight[start:start + samples]
    np.divide(result, normalization, out=result, where=normalization > np.finfo(np.float64).tiny)
    return result


@njit(cache=True, nogil=True)
def texture_recurrence(spectrum, curve, center, rho, innovations, phase_noise,
                       steps, low, high, initial_state, initial_phase, choices, anchor):
    bins, frames = spectrum.shape
    for b in range(bins):
        state, phase = initial_state[b], initial_phase[b]
        for frame in range(anchor + 1, frames):
            picked = choices[frame - anchor - 1]
            previous = center[b] if frame == anchor + 1 else curve[b, frame - 1]
            state = curve[b, frame] + rho[b] * (state - previous) + innovations[b, picked]
            offset = curve[b, frame] - center[b]
            state = min(max(state, low[b] + offset), high[b] + offset)
            phase += steps[b] + phase_noise[b, picked]
            magnitude = np.exp(state)
            cosine, sine = np.cos(phase), np.sin(phase)
            if b == 0 or b == bins - 1:
                spectrum[b, frame] = magnitude if cosine >= 0 else -magnitude
            else:
                spectrum[b, frame] = magnitude * complex(cosine, sine)
            phase = np.arctan2(sine, cosine)
    return spectrum


def extend_texture(model: dict, samples: int, seed: int, curve: np.ndarray | None) -> tuple[np.ndarray, dict]:
    anchor = int(model["selected"][-1])
    frames = samples // model["hop"] + 1
    bins = model["fft"] // 2 + 1
    if curve is None:
        curve = np.broadcast_to(model["center"][:, None], (bins, frames))
    curve = np.ascontiguousarray(curve)
    spectrum = np.empty((bins, frames), dtype=np.complex128)
    spectrum[:, :anchor + 1] = model["spectrum"][:, :anchor + 1]
    choices = np.random.default_rng(seed).integers(model["innovations"].shape[1], size=frames - anchor - 1)
    bank = model["bank"]
    texture_recurrence(spectrum, curve, model["center"], model["rho"], model["innovations"],
                       model["phase_innovations"], model["mean_steps"], model["log_min"], model["log_max"],
                       np.log(np.maximum(np.abs(bank[:, -1]), 1e-12)), np.angle(bank[:, -1]), choices, anchor)
    return spectrum, {"mode": "texture", "seed": seed, "source_frame_selections": choices.tolist(),
                      "anchor_frame": anchor, "anchor_seconds": anchor * model["hop"] / model["rate"]}
