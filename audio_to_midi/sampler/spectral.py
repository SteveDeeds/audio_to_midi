"""Full-bin sustain analysis and magnitude-preserving reconstruction."""
from __future__ import annotations
import librosa
import numpy as np
from scipy.signal import find_peaks

FFT = 4096
HOP = 128
PROJECTION_ITERATIONS = 64


def wrap_phase(phase: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * phase))


def analyze_bins(audio: np.ndarray, rate: int, clean_end: float, *,
                 fft: int = FFT, hop: int = HOP, clean_start: float = .15,
                 accelerated: bool = False) -> dict:
    if rate <= 0 or audio.ndim != 1 or not np.all(np.isfinite(audio)):
        raise ValueError("STFT analysis requires finite mono audio and a positive rate.")
    if (fft < 32 or fft % 2 or not 0 < hop <= fft // 4
            or not 0 <= clean_start < clean_end <= len(audio) / rate
            or np.mean(audio ** 2) < 1e-10):
        raise ValueError("STFT analysis requires a non-silent measured sustain.")
    if accelerated:
        from audio_to_midi.sampler.fast import stft
        spectrum = stft(audio.astype(np.float64), fft, hop)
    else:
        spectrum = librosa.stft(audio.astype(np.float64), n_fft=fft, hop_length=hop)
    times = np.arange(spectrum.shape[1]) * hop / rate
    radius = fft / (2 * rate)
    selected = np.flatnonzero((times - radius >= clean_start) & (times + radius <= clean_end))
    if len(selected) < 12:
        raise ValueError("Fewer than twelve complete STFT windows fit inside clean sustain.")
    bank = spectrum[:, selected]
    magnitude = np.abs(bank)
    log_magnitude = np.log(np.maximum(magnitude, 1e-12))
    center = log_magnitude.mean(axis=1)
    deviation = log_magnitude - center[:, None]
    denominator = np.sum(deviation[:, :-1] ** 2, axis=1)
    rho = np.divide(np.sum(deviation[:, :-1] * deviation[:, 1:], axis=1), denominator,
                    out=np.zeros(len(center)), where=denominator > 1e-16)
    rho = np.clip(rho, -.95, .995)
    innovations = deviation[:, 1:] - rho[:, None] * deviation[:, :-1]
    innovations -= innovations.mean(axis=1, keepdims=True)
    expected = 2 * np.pi * hop * np.arange(len(center)) / fft
    measured_steps = np.angle(bank[:, 1:] * np.conj(bank[:, :-1]))
    residual_steps = wrap_phase(measured_steps - expected[:, None])
    circular_mean = np.mean(np.exp(1j * residual_steps), axis=1)
    residual_mean = np.angle(circular_mean)
    phase_innovations = wrap_phase(residual_steps - residual_mean[:, None])
    peaks = np.unique(np.r_[0, find_peaks(magnitude.mean(axis=1), distance=2)[0], len(center) - 1])
    bins = np.arange(len(center))
    right = np.clip(np.searchsorted(peaks, bins), 0, len(peaks) - 1)
    left = np.maximum(right - 1, 0)
    leaders = np.where(bins - peaks[left] <= peaks[right] - bins, peaks[left], peaks[right])
    return {
        "spectrum": spectrum, "bank": bank, "selected": selected, "times": times[selected],
        "center": center, "rho": rho, "innovations": innovations,
        "mean_steps": expected + residual_mean, "phase_innovations": phase_innovations,
        "coherence": np.abs(circular_mean), "leaders": leaders,
        "log_min": log_magnitude.min(axis=1) - np.log(10) * 3 / 20,
        "log_max": log_magnitude.max(axis=1) + np.log(10) * 3 / 20,
        "rate": rate, "fft": fft, "hop": hop, "clean_start": clean_start,
    }


def reconstruct_bins(spectrum: np.ndarray, samples: int, anchor: int,
                     iterations: int = PROJECTION_ITERATIONS, *,
                     fft: int = FFT, hop: int = HOP, accelerated: bool = False) -> tuple[np.ndarray, dict]:
    if (fft < 32 or fft % 2 or not 0 < hop <= fft // 4
            or spectrum.shape != (fft // 2 + 1, samples // hop + 1) or samples <= 0
            or not np.isfinite(spectrum).all() or not 0 <= anchor < spectrum.shape[1]
            or iterations < 0):
        raise ValueError("Invalid full-bin spectrum, duration, anchor or projection count.")
    target = np.abs(spectrum)
    original = spectrum[:, :anchor + 1].copy()
    working = spectrum.copy()
    if accelerated:
        from audio_to_midi.sampler.fast import istft, stft
    for _ in range(iterations):
        if accelerated:
            waveform = istft(working, samples, fft, hop)
            consistent = stft(waveform, fft, hop, out=working)
        else:
            waveform = librosa.istft(working, hop_length=hop, length=samples)
            consistent = librosa.stft(waveform, n_fft=fft, hop_length=hop)
        if accelerated:
            magnitude = np.abs(consistent)
            np.divide(consistent, magnitude, out=working, where=magnitude > 0)
            working[magnitude == 0] = 1
            working *= target
            del magnitude
        else:
            working = target * np.exp(1j * np.angle(consistent))
        working[:, :anchor + 1] = original
    if accelerated:
        waveform = istft(working, samples, fft, hop)
        consistent = stft(waveform, fft, hop, out=working)
    else:
        waveform = librosa.istft(working, hop_length=hop, length=samples)
        consistent = librosa.stft(waveform, n_fft=fft, hop_length=hop)
    first, last = anchor + fft // (2 * hop), spectrum.shape[1] - fft // (2 * hop)
    if last <= first or np.linalg.norm(target[:, first:last]) < 1e-9:
        raise ValueError("No fully supported extension frames for reconstruction diagnostics.")
    error = float(np.linalg.norm(np.abs(consistent[:, first:last]) - target[:, first:last])
                  / np.linalg.norm(target[:, first:last]))
    if not np.isfinite(waveform).all():
        raise ValueError("Inverse STFT produced non-finite audio.")
    return waveform, {"iterations": iterations, "target_magnitude_relative_error": error}
