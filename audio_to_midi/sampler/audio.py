"""Measured note bodies, attack/release handling and looped sampler WAVs."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import struct
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
import soundfile as sf

RATE = 24000


@dataclass
class Candidate:
    id: str
    pitch: int
    source: str
    start: float
    end: float
    attack: float
    stop: float
    harmonic_ratio: float
    rms: float
    attack_strength: float
    reason: str = ""
    selected: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.attack


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refine_attack(audio: np.ndarray, rate: int, expected: float,
                  lower: float, upper: float) -> tuple[float, float]:
    """Find the leading edge of a local RMS rise, not a bass waveform peak."""
    first = max(0, round((lower - .06) * rate))
    last = min(len(audio), round((upper + .06) * rate))
    if last <= first or upper <= lower:
        raise ValueError("Attack search has no audio.")
    energy = gaussian_filter1d(np.square(audio[first:last].astype(float)), .012 * rate)
    envelope = np.sqrt(np.maximum(energy, 0))
    stride = max(1, round(.002 * rate))
    envelope = envelope[::stride]
    energy = energy[::stride]
    times = first / rate + np.arange(len(envelope)) * stride / rate
    difference = np.gradient(energy, stride / rate)
    valid = (times >= lower) & (times <= upper)
    indexes = np.flatnonzero(valid)
    if not len(indexes) or envelope.max() < 1e-6:
        return expected, 0.0
    peak = indexes[np.argmax(difference[indexes])]
    strength = float(max(0, difference[peak]) / max(float(energy.max()), 1e-9))
    if strength < 1:
        return expected, strength
    # Backtrack the steepest rise to 20% of its slope; smoothing spreads it earlier.
    edge = peak
    while edge > indexes[0] and difference[edge - 1] > .2 * difference[peak]:
        edge -= 1
    return float(times[edge]), strength


def endpoint_fade(audio: np.ndarray, *, seconds: float = .005) -> np.ndarray:
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Endpoint fade duration must be finite and positive.")
    result = audio.copy()
    count = min(round(seconds * RATE), len(result) // 2)
    if count:
        ramp = np.linspace(0, 1, count)
        result[:count] *= ramp
        result[-count:] *= ramp[::-1]
    return result


def fundamental(audio: np.ndarray, rate: int, pitch: int, left: float, right: float, *,
                minimum_seconds: float = .15) -> float:
    if audio.ndim != 1 or rate <= 0 or not np.all(np.isfinite(audio)) or not 0 <= pitch <= 127:
        raise ValueError("Frequency analysis requires finite mono audio and a MIDI pitch.")
    if (not np.isfinite(minimum_seconds) or minimum_seconds <= 0
            or not 0 <= left < right <= len(audio) / rate or right - left < minimum_seconds):
        raise ValueError(f"Frequency analysis needs at least {1000 * minimum_seconds:g} ms of source sustain.")
    expected = 440 * 2 ** ((pitch - 69) / 12)
    stride = max(1, rate // max(4000, int(np.ceil(18 * expected))))
    indexes = np.arange(round(left * rate), round(right * rate), stride)
    samples, times = audio[indexes], indexes / rate
    if np.mean(samples ** 2) < 1e-10:
        raise ValueError("Frequency analysis sustain is silent.")

    def error(frequency):
        phase = 2 * np.pi * times[:, None] * frequency * np.arange(1, 9)[None, :]
        basis = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
        fit = np.linalg.lstsq(basis, samples, rcond=None)[0]
        return float(np.mean((samples - basis @ fit) ** 2))

    result = minimize_scalar(error, bounds=(expected * .98, expected * 1.02), method="bounded")
    if not result.success:
        raise ValueError(f"Fundamental fit failed: {result.message}")
    return float(result.x)


def blend_attack(source: np.ndarray, extension: np.ndarray, rate: int, *,
                 start_seconds: float = .15, end_seconds: float = .25) -> np.ndarray:
    if rate <= 0 or not 0 <= start_seconds < end_seconds:
        raise ValueError("Invalid attack hybrid timing.")
    start, end = round(start_seconds * rate), round(end_seconds * rate)
    if min(len(source), len(extension)) < end or end <= start:
        raise ValueError("Attack hybrid exceeds the available real source or extension audio.")
    result = extension.copy()
    result[:start] = source[:start]
    ramp = np.linspace(0, 1, end - start)
    result[start:end] = source[start:end] * (1 - ramp) + extension[start:end] * ramp
    return result


@dataclass(frozen=True)
class SustainLoop:
    start: int
    end: int  # Exclusive internally; WAV, SFZ and Decent Sampler use inclusive ends.
    crossfade: int
    match_error: float


def find_loop(audio: np.ndarray, rate: int, left: float, right: float,
              *, minimum_seconds: float = .12, crossfade_seconds: float = .03,
              max_candidates: int | None = None) -> SustainLoop:
    if audio.ndim != 1 or not np.all(np.isfinite(audio)) or rate <= 0:
        raise ValueError("Loop search requires finite mono audio and a positive rate.")
    if not np.isfinite(minimum_seconds) or minimum_seconds < .12:
        raise ValueError("Minimum loop length must be at least 120 ms.")
    if not np.isfinite(crossfade_seconds) or crossfade_seconds <= 0:
        raise ValueError("Loop crossfade must be finite and positive.")
    if max_candidates is not None and (not isinstance(max_candidates, int) or max_candidates < 2):
        raise ValueError("Loop search requires at least two candidate crossings.")
    fade = round(crossfade_seconds * rate)
    if fade < 2:
        raise ValueError("Loop crossfade needs at least two audio frames.")
    first, last = round(left * rate), min(len(audio), round(right * rate))
    if first < fade or last - first < round(.15 * rate):
        raise ValueError("Insufficient clean sustain for a loop.")
    crossings = np.flatnonzero((audio[:-1] <= 0) & (audio[1:] > 0)) + 1
    crossings = crossings[(crossings >= first + fade) & (crossings <= last)]
    if max_candidates is not None and len(crossings) > max_candidates:
        crossings = crossings[np.linspace(0, len(crossings) - 1, max_candidates).astype(int)]
    minimum = round(minimum_seconds * rate)
    if len(crossings) < 2 or crossings[-1] - crossings[0] < minimum:
        raise ValueError("No sufficiently matching loop boundaries in the clean sustain.")
    windows = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(audio.astype(float), fade)[crossings - fade])
    energy = np.einsum("ij,ij->i", windows, windows)
    starts = np.flatnonzero(crossings + minimum <= crossings[-1])
    best = None
    for first in range(0, len(starts), 128):
        rows = starts[first:first + 128]
        offset = int(np.searchsorted(crossings, crossings[rows[0]] + minimum))
        dots = windows[rows] @ windows[offset:].T
        power = energy[rows, None] + energy[None, offset:]
        errors = np.full_like(dots, np.inf)
        np.divide(2 * dots, power, out=errors, where=power >= fade * 1e-10)
        errors = 1 - errors
        errors[(power < fade * 1e-10)
               | (crossings[None, offset:] - crossings[rows, None] < minimum)] = np.inf
        i, j = np.unravel_index(np.argmin(errors), errors.shape)
        if not np.isfinite(errors[i, j]):
            continue
        start, end = int(crossings[rows[i]]), int(crossings[offset + j])
        before, after = audio[start - fade:start].astype(float), audio[end - fade:end].astype(float)
        error = float(np.mean((before - after) ** 2) / (np.mean(before ** 2) + np.mean(after ** 2)))
        if best is None or error < best.match_error:
            best = SustainLoop(start, end, fade, error)
    if best is None or best.match_error > .25:
        raise ValueError("No sufficiently matching loop boundaries in the clean sustain.")
    return best


def bake_loop(audio: np.ndarray, loop: SustainLoop) -> np.ndarray:
    if not 0 < loop.crossfade <= loop.start < loop.end <= len(audio):
        raise ValueError("Loop boundaries or crossfade are invalid.")
    if loop.end - loop.start <= loop.crossfade:
        raise ValueError("Crossfade must be shorter than the loop.")
    result = audio[:loop.end].copy()
    ramp = np.linspace(0, 1, loop.crossfade)
    result[loop.end - loop.crossfade:loop.end] = (
        result[loop.end - loop.crossfade:loop.end] * (1 - ramp)
        + audio[loop.start - loop.crossfade:loop.start] * ramp
    )
    return result


def measure_release(audio: np.ndarray, rate: int, end: float, stop: float) -> dict:
    """Fit the observed -5 to -22 dB decay, avoiding the background-noise floor."""
    if rate <= 0 or audio.ndim != 1 or not np.all(np.isfinite(audio)):
        raise ValueError("Release measurement requires finite mono audio.")
    if end < .15 or stop - end < .15 or stop > len(audio) / rate:
        raise ValueError("Release needs at least 150 ms before and after note-off.")
    first, last = round((end - .15) * rate), round(stop * rate)
    envelope = np.sqrt(gaussian_filter1d(audio[first:last].astype(float) ** 2, .01 * rate))
    times = first / rate + np.arange(len(envelope)) / rate - end
    baseline = float(np.median(envelope[(times >= -.10) & (times <= -.03)]))
    if baseline < 1e-6:
        raise ValueError("Release baseline is silent.")
    db = 20 * np.log10(np.maximum(envelope, 1e-12) / baseline)
    search = np.flatnonzero((times >= -.04) & (times <= .20) & (db <= -5))
    if not len(search):
        raise ValueError("No release decay near MIDI note-off.")
    start = int(search[0])
    finish = np.flatnonzero((np.arange(len(db)) > start) & (db <= -22))
    if not len(finish):
        raise ValueError("Release is truncated or does not reach -22 dB.")
    finish = int(finish[0])
    x, y = times[start:finish + 1], db[start:finish + 1]
    if x[-1] - x[0] < .025:
        raise ValueError("Too little observed decay to fit a release.")
    slope, intercept = np.polyfit(x, y, 1)
    residual = float(np.sum((y - (slope * x + intercept)) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - residual / max(total, 1e-12)
    if slope >= 0 or r_squared < .90:
        raise ValueError("Release is not a reliable exponential decay.")
    release = float(-60 / slope)
    if not .03 <= release <= 1:
        raise ValueError("Estimated release is outside the supported 30 ms to 1 s range.")
    indexes = np.arange(0, len(db), max(1, round(.005 * rate)))
    return {
        "seconds_to_minus_60_db": release, "slope_db_per_second": float(slope),
        "estimated_decay_start": end + float(-intercept / slope),
        "r_squared": r_squared, "observed_drop_db": float(y[0] - y[-1]),
        "times_from_midi_off": times[indexes].tolist(), "envelope_db": db[indexes].tolist(),
    }


def render_note(audio: np.ndarray, loop: SustainLoop, rate: int,
                hold: float, release: float) -> np.ndarray:
    if rate <= 0 or not np.isfinite([hold, release]).all() or min(hold, release) <= 0:
        raise ValueError("Note timing must be finite and positive.")
    if not 0 <= loop.start < loop.end <= len(audio):
        raise ValueError("Playback loop lies outside the sample.")
    count, off = round((hold + release) * rate), round(hold * rate)
    if off < 1 or count - off < 2:
        raise ValueError("Note hold and release must contain enough audio frames.")
    indexes = np.arange(count)
    indexes[loop.end:] = loop.start + (indexes[loop.end:] - loop.end) % (loop.end - loop.start)
    result = audio[indexes].copy()
    return apply_release(result, rate, hold, release)


def apply_release(audio: np.ndarray, rate: int, hold: float, release: float) -> np.ndarray:
    if rate <= 0 or not np.isfinite([hold, release]).all() or min(hold, release) <= 0:
        raise ValueError("Note timing must be finite and positive.")
    count, off = round((hold + release) * rate), round(hold * rate)
    if audio.ndim != 1 or len(audio) != count or not np.all(np.isfinite(audio)) or count - off < 2:
        raise ValueError("Release requires finite mono audio of the exact note duration.")
    result = audio.copy()
    result[off:] *= np.exp(-np.log(1000) * np.arange(count - off) / (release * rate))
    fade = min(round(.002 * rate), count - off)
    result[-fade:] *= np.linspace(1, 0, fade)
    return result


def sampler_wav(audio: np.ndarray, rate: int, pitch: int, loop: SustainLoop) -> bytes:
    if not 0 <= pitch <= 127 or rate <= 0 or not 0 <= loop.start < loop.end <= len(audio):
        raise ValueError("Invalid sampler WAV metadata.")
    if audio.ndim != 1 or not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) >= 1:
        raise ValueError("Sampler WAV must be finite mono audio without clipping.")
    stream = io.BytesIO()
    sf.write(stream, audio, rate, format="WAV", subtype="PCM_24")
    data = stream.getvalue()
    # RIFF smpl: root MIDI pitch, one forward loop, zero play count = infinite.
    header = struct.pack("<9I", 0, 0, round(1e9 / rate), pitch, 0, 0, 0, 1, 0)
    markers = struct.pack("<6I", 0, 0, loop.start, loop.end - 1, 0, 0)
    chunk = b"smpl" + struct.pack("<I", len(header + markers)) + header + markers
    return data[:4] + struct.pack("<I", len(data) + len(chunk) - 8) + data[8:] + chunk
