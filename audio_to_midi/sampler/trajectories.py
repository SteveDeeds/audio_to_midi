"""Pitch-relative observations and attack-separated sustain extensions."""
from __future__ import annotations
import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from audio_to_midi.sampler.audio import RATE, blend_attack
from audio_to_midi.sampler.fast import extend_texture
from audio_to_midi.sampler.spectral import reconstruct_bins

FFT = 1024
HOP = 32
REFERENCE_FREQUENCY = 440.
TIME_AXIS = np.arange(.05, .401, .01)
SYNTHETIC_BUDGET = .2


def texture_wave(source: dict, *, seconds: float, curve: np.ndarray | None = None,
                 iterations: int = 64, accelerated: bool = True) -> tuple[np.ndarray, dict]:
    model = source["model"]
    count = round(seconds * RATE)
    frames = count // model["hop"] + 1
    if count <= 0 or frames <= int(model["selected"][-1]) + 1:
        raise ValueError("Extension duration must exceed the observed STFT frames.")
    if curve is not None and (curve.shape != (model["fft"] // 2 + 1, frames)
                              or not np.isfinite(curve).all()):
        raise ValueError("A finite full-size center curve is required for modeled texture.")
    target, settings = extend_texture(model, count, source["candidate"].pitch, curve)
    wave, diagnostics = reconstruct_bins(
        target, count, settings["anchor_frame"], fft=model["fft"], hop=model["hop"],
        iterations=iterations, accelerated=accelerated,
    )
    hybrid = blend_attack(
        source["wave"], wave, RATE, start_seconds=source["boundary"],
        end_seconds=min(source["boundary"] + source.get("blend_seconds", .035), source["clean_end"]),
    )
    return hybrid, {**settings, **diagnostics, "texture_block_frames": 1, "phase_lock": False}


def pitch_onset(audio: np.ndarray, rate: int, pitch: int, expected: float,
                lower: float, upper: float, *, accelerated: bool = False) -> dict:
    if (audio.ndim != 1 or not np.isfinite(audio).all() or rate <= 0 or not 0 <= pitch <= 127
            or not 0 <= lower <= expected <= upper <= len(audio) / rate or upper <= lower):
        raise ValueError("Pitch onset requires finite mono audio, a MIDI pitch and an ordered search interval.")
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    if frequency >= rate / 2:
        raise ValueError("The onset pitch is above the source Nyquist frequency.")
    first, last = max(0, round((lower - .03) * rate)), min(len(audio), round((upper + .06) * rate))
    fft, hop = 512, max(1, round(.001 * rate))
    if accelerated:
        from audio_to_midi.sampler.fast import stft
        spectrum = np.abs(stft(audio[first:last].astype(float), fft, hop)) ** 2
    else:
        spectrum = np.abs(librosa.stft(audio[first:last].astype(float), n_fft=fft, hop_length=hop)) ** 2
    frequencies = np.fft.rfftfreq(fft, 1 / rate)
    contrast, target_power, background = np.zeros(spectrum.shape[1]), np.zeros(spectrum.shape[1]), np.zeros(spectrum.shape[1])
    for number in range(1, min(24, int((rate / 2 - 3 * rate / fft) / frequency)) + 1):
        center = int(round(number * frequency * fft / rate))
        band = spectrum[max(0, center - 1):center + 2].mean(axis=0)
        side = spectrum[np.r_[max(0, center - 4):max(0, center - 2), center + 3:min(len(frequencies), center + 5)]].mean(axis=0)
        weight = 1 / np.sqrt(number)
        contrast += np.maximum(band - side, 0) * weight
        target_power += band * weight
        background += side * weight
    if not np.any(target_power > 1e-12):
        raise ValueError("No measurable pitch-band audio in the onset search.")
    envelope = gaussian_filter1d(contrast, .002 * rate / hop)
    times = first / rate + np.arange(len(envelope)) * hop / rate
    derivative = np.gradient(envelope, hop / rate)
    indexes = np.flatnonzero((times >= lower) & (times <= upper))
    peak = int(indexes[np.argmax(derivative[indexes])])
    strength = float(max(0., derivative[peak]) / max(float(envelope.max()), 1e-12))
    edge = peak
    while edge > indexes[0] and derivative[edge - 1] > .2 * derivative[peak]:
        edge -= 1
    post = (times >= times[peak]) & (times <= min(upper + .04, times[peak] + .04))
    ratio = float(np.mean(target_power[post]) / max(float(np.mean(background[post])), 1e-12))
    supported = strength >= 2 and ratio >= 1.5
    onset = float(times[edge]) if supported else expected
    broad = np.sqrt(spectrum.sum(axis=0))
    pitched = np.sqrt(np.maximum(envelope, 0))
    status = "pitch-band rise" if supported else "Weak pitch contrast; retained saved onset"
    if supported and onset <= hop / rate and lower == 0:
        status += " at source boundary; earlier attack is unobserved"
    return {"onset": onset, "status": status,
            "confidence": float(np.clip((ratio - 1) / 4, .1, 1)) if supported else .1,
            "pitch_contrast_ratio": ratio, "rise_strength": strength, "expected": expected,
            "times": times.tolist(), "pitch_envelope": (pitched / max(float(pitched.max()), 1e-12)).tolist(),
            "broadband_envelope": (broad / max(float(broad.max()), 1e-12)).tolist()}


def spectral_power(magnitude: np.ndarray, rate: int = RATE, fft: int = FFT) -> np.ndarray:
    frequencies = np.fft.rfftfreq(fft, 1 / rate)
    weights = 10 ** (librosa.A_weighting(np.maximum(frequencies, 1e-6), min_db=-80) / 10)
    weights[1:-1] *= 2
    from scipy.signal import get_window
    normalization = fft * np.sum(get_window("hann", fft, fftbins=True) ** 2)
    return np.sum(magnitude ** 2 * weights[:, None], axis=0) / normalization


def warp_magnitude(magnitude: np.ndarray, frequency: float, canonical: np.ndarray, *,
                   fft: int = FFT) -> tuple[np.ndarray, np.ndarray]:
    native = np.fft.rfftfreq(fft, 1 / RATE)
    query = canonical * frequency / REFERENCE_FREQUENCY
    valid = query <= native[-1] + 1e-8
    warped = np.stack([np.interp(query, native, column) for column in magnitude.T])
    warped[:, ~valid] = np.nan
    return warped, np.broadcast_to(valid, warped.shape).copy()


def observations(sources: list[dict], canonical: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coordinates, logs, masks, weights, ids = [], [], [], [], []
    for source in sources:
        model, c = source["model"], source["candidate"]
        selected = np.unique(np.linspace(0, model["bank"].shape[1] - 1, min(16, model["bank"].shape[1])).astype(int))
        magnitude, valid = warp_magnitude(np.abs(model["bank"][:, selected]), source["frequency"], canonical,
                                          fft=model["fft"])
        coordinates.extend([[source["loudness_db"], c.pitch, float(t)] for t in model["times"][selected]])
        logs.append(np.log(np.maximum(magnitude, 1e-12)) - .5 * np.log(source["power"]))
        masks.append(valid)
        weights.extend([source["weight"] * 16 / len(selected)] * len(selected))
        ids.extend([c.id] * len(selected))
    return np.array(coordinates), np.vstack(logs), np.vstack(masks), np.array(weights), np.array(ids)


def conditional_curve(model: dict, normalized: np.ndarray, canonical: np.ndarray,
                      target_frequency: float, loudness_db: float, count: int, *,
                      time_axis: np.ndarray = TIME_AXIS, reference_until: float = .08,
                      future_horizon: float = .05, preserve_unsupported: bool = False) -> np.ndarray:
    fft, hop = model["fft"], model["hop"]
    native = np.fft.rfftfreq(fft, 1 / RATE) * REFERENCE_FREQUENCY / target_frequency
    supported = native <= canonical[-1] + 1e-8
    if not supported.all() and not preserve_unsupported:
        raise ValueError("Target spectrum exceeds the tensor's measured frequency support.")
    centers = np.stack([np.interp(native, canonical, row) for row in normalized])
    if not supported.all():
        donor_power = float(np.median(spectral_power(np.abs(model["bank"]), fft=fft)))
        if donor_power < 1e-30:
            raise ValueError("Unsupported tensor bands have no usable donor spectrum.")
        centers[:, ~supported] = model["center"][~supported] - .5 * np.log(donor_power)
    powers = spectral_power(np.exp(centers).T, fft=fft)
    reference = time_axis <= reference_until
    if not reference.any() or not np.isfinite(future_horizon) or future_horizon <= 0:
        raise ValueError("Tensor trajectory needs a measured loudness reference and positive future horizon.")
    reference_power = float(np.median(powers[reference]))
    if reference_power < 1e-30:
        raise ValueError("Tensor spectrum has no usable loudness reference.")
    # One gain per trajectory preserves its learned attack/decay; normalizing
    # each time slice would flatten the tensor's temporal envelope.
    centers += .5 * (loudness_db * np.log(10) / 10 - np.log(reference_power))
    times = np.arange(count // hop + 1) * hop / RATE
    anchor_time = float(model["times"][-1])
    future = np.maximum(times - anchor_time, 0.)
    effective_time = anchor_time + future_horizon * -np.expm1(-future / future_horizon)
    curve = np.stack([np.interp(effective_time, time_axis, centers[:, b]) for b in range(len(native))])
    blend = -np.expm1(-future / .05)
    return model["center"][:, None] * (1 - blend) + curve * blend


def expanded_observations(sources: list[dict], canonical: np.ndarray) -> tuple:
    coords, logs, masks, weights, ids = observations(sources, canonical)
    tail_coords, tail_logs, tail_masks, tail_weights, tail_ids = [], [], [], [], []
    for source in sources:
        fft, hop = source["model"]["fft"], source["model"]["hop"]
        spectrum = librosa.stft(source["extended_wave"], n_fft=fft, hop_length=hop)
        times = np.arange(spectrum.shape[1]) * hop / RATE
        first = source["clean_end"] + fft / (2 * RATE) + hop / RATE
        pool = np.flatnonzero((times >= first) & (times <= first + .25)
                             & (times + fft / (2 * RATE) <= len(source["extended_wave"]) / RATE))
        if len(pool) < 16:
            raise ValueError("Expanded sustain has fewer than sixteen wholly synthetic analysis windows.")
        selected = pool[np.linspace(0, len(pool) - 1, 16).astype(int)]
        magnitude, valid = warp_magnitude(np.abs(spectrum[:, selected]), source["frequency"], canonical, fft=fft)
        c = source["candidate"]
        tail_coords.extend([[source["loudness_db"], c.pitch, float(t)] for t in times[selected]])
        tail_logs.append(np.log(np.maximum(magnitude, 1e-12)) - .5 * np.log(source["power"]))
        tail_masks.append(valid)
        tail_weights.extend([source["weight"] * 16 * SYNTHETIC_BUDGET / len(selected)] * len(selected))
        tail_ids.extend([c.id] * len(selected))
    return (np.vstack([coords, tail_coords]), np.vstack([logs, *tail_logs]),
            np.vstack([masks, *tail_masks]), np.r_[weights * (1 - SYNTHETIC_BUDGET), tail_weights],
            np.r_[ids, tail_ids], np.r_[np.zeros(len(coords), dtype=bool), np.ones(len(tail_coords), dtype=bool)])
