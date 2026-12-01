"""CPU acoustic descriptors used by the positive-only drum fingerprint head."""

from collections.abc import Callable

import librosa
import numpy as np
from scipy import signal

SAMPLE_RATE = 32000
HOP = 256
FFT_SIZE = 2048
EPS = 1e-12
NAMES = (
    "tom_early_f0", "tom_median_f0", "tom_drop", "low_mid_ratio",
    "cym_short_ratio", "cym_long_ratio", "bloom_seconds", "attack_bloom_ratio",
    "flatness", "spectral_kurtosis", "spectral_crest", "mid_air_ratio",
    "body_noise_ratio", "micro_spread", "envelope_kurtosis", "crest_factor",
    "stick_decay_ratio", "woody_ratio", "low_fraction", "body_fraction",
    "high_fraction", "air_fraction",
) + tuple(f"mfcc_{i}" for i in range(1, 14)) + tuple(f"delta_mfcc_{i}" for i in range(1, 14))
CONTEXT_NAMES = ("high_background_log_energy", "high_attack_contrast",
                 "high_background_present", "background_observed")


def _ratio(a, b):
    return float(np.log((a + EPS) / (b + EPS)))


def _kurtosis(values):
    centered = values - np.mean(values)
    variance = np.mean(centered ** 2)
    return float(np.mean(centered ** 4) / (variance ** 2 + EPS))


class DrumFeatures:
    def __init__(self, audio: np.ndarray, sr: int):
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Drum fingerprints require finite, nonempty mono audio")
        self.audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        self.highpass = signal.butter(4, 2000, btype="highpass", fs=SAMPLE_RATE, output="sos")
        high = signal.sosfilt(self.highpass, self.audio)
        self.high_power = np.r_[0.0, np.cumsum(high ** 2)]

    def onsets(self, check: Callable[[], None]) -> np.ndarray:
        candidates = []
        for low, high in ((30, 200), (200, 2000), (2000, SAMPLE_RATE / 2 - 100)):
            check()
            sos = signal.butter(3, (low, high), btype="bandpass", fs=SAMPLE_RATE, output="sos")
            frames = librosa.onset.onset_detect(
                y=signal.sosfilt(sos, self.audio), sr=SAMPLE_RATE,
                hop_length=HOP, backtrack=True, delta=.07)
            candidates.extend(librosa.frames_to_time(frames, sr=SAMPLE_RATE, hop_length=HOP))
        block = int(.01 * SAMPLE_RATE)
        rms = np.sqrt(np.mean(np.pad(self.audio, (0, (-len(self.audio)) % block))
                              .reshape(-1, block) ** 2, axis=1))
        if rms.max() > EPS:
            active = np.flatnonzero(rms[:5] > rms.max() * .1)
            if len(active):
                candidates.append(float(active[0] * block / SAMPLE_RATE))
        kept = []
        for time in sorted(candidates):
            if not kept or time - kept[-1] >= .045:
                kept.append(float(time))
        return np.asarray(kept)

    def extract(self, times, check: Callable[[], None]) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(times >= len(self.audio) / SAMPLE_RATE)):
            raise ValueError("Drum fingerprint time is outside the audio")
        vectors = []
        frequencies = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=FFT_SIZE)
        pitch_bins = np.flatnonzero((frequencies >= 50) & (frequencies <= 300))
        for time in times:
            check()
            start = int(round(float(time) * SAMPLE_RATE))
            clip = np.zeros(int(.4 * SAMPLE_RATE))
            available = self.audio[start:start + len(clip)]
            clip[:len(available)] = available
            high = signal.sosfilt(self.highpass, clip)

            def segment(data, window):
                return data[int(window[0] * SAMPLE_RATE):
                            max(int(window[0] * SAMPLE_RATE) + 1, int(window[1] * SAMPLE_RATE))]

            def energy(data, window):
                return float(np.mean(segment(data, window) ** 2))

            spectrum = np.abs(librosa.stft(clip, n_fft=FFT_SIZE, hop_length=HOP)) ** 2

            def band(low, upper):
                return float(spectrum[(frequencies >= low) & (frequencies < upper)].sum())

            total = float(spectrum.sum()) + EPS
            pitch_times = np.arange(.015, .120, HOP / SAMPLE_RATE)
            pitches = []
            for offset in pitch_times:
                left = int(offset * SAMPLE_RATE) - FFT_SIZE // 2
                frame = np.zeros(FFT_SIZE)
                a, b = max(int(.015 * SAMPLE_RATE), left), min(int(.120 * SAMPLE_RATE), left + FFT_SIZE)
                frame[a - left:b - left] = clip[a:b]
                magnitude = np.abs(np.fft.rfft(frame * np.hanning(FFT_SIZE)))
                peak = int(pitch_bins[np.argmax(magnitude[pitch_bins])])
                if magnitude[peak] <= EPS:
                    pitches.append(0.0)
                    continue
                logs = np.log(magnitude[peak - 1:peak + 2] + EPS)
                denominator = logs[0] - 2 * logs[1] + logs[2]
                shift = .5 * (logs[0] - logs[2]) / denominator if abs(denominator) > EPS else 0
                pitches.append(float(np.clip((peak + np.clip(shift, -.5, .5)) * SAMPLE_RATE / FFT_SIZE, 50, 300)))
            pitches = np.asarray(pitches)
            early = float(np.median(pitches[pitch_times < .060]))
            late = float(np.median(pitches[pitch_times >= .060]))
            high_spectrum = spectrum[(frequencies >= 2000) & (frequencies <= 12000)].mean(axis=1)
            flatness = float(np.exp(np.mean(np.log(high_spectrum + EPS))) / (high_spectrum.mean() + EPS))
            hop = int(.0025 * SAMPLE_RATE)
            attack = segment(clip, (0, .035))
            envelope = np.array([np.sqrt(np.mean(attack[i:i + hop] ** 2)) for i in range(0, len(attack), hop)])
            peaks, _ = signal.find_peaks(envelope, prominence=max(EPS, float(envelope.max()) * .15))
            spread = float((peaks[-1] - peaks[0]) * hop / SAMPLE_RATE) if len(peaks) > 1 else 0.0
            high_envelope = np.convolve(high ** 2, np.ones(hop) / hop, mode="same")
            bloom = float(np.argmax(segment(high_envelope, (0, .120))) / SAMPLE_RATE)
            mfcc = librosa.feature.mfcc(
                S=librosa.power_to_db(librosa.feature.melspectrogram(
                    S=spectrum, sr=SAMPLE_RATE, n_fft=FFT_SIZE, n_mels=40), ref=1.0), n_mfcc=14)[1:14]
            delta = librosa.feature.delta(mfcc, width=3, mode="nearest")
            before = max(0, start - int(.12 * SAMPLE_RATE))
            stop = min(len(self.audio), start + int(.025 * SAMPLE_RATE))
            background = float((self.high_power[start] - self.high_power[before]) / max(1, start - before))
            transient = float((self.high_power[stop] - self.high_power[start]) / max(1, stop - start))
            vectors.append([
                early, float(np.median(pitches)), early - late, _ratio(band(50, 250), band(250, 2000)),
                _ratio(energy(high, (.010, .045)), energy(high, (.045, .150))),
                _ratio(energy(high, (.045, .150)), energy(high, (.150, .400))),
                bloom, _ratio(energy(high, (0, .025)), energy(high, (.025, .120))),
                flatness, _kurtosis(high_spectrum), float(high_spectrum.max() / (high_spectrum.mean() + EPS)),
                _ratio(band(2000, 6000), band(6000, 14000)), _ratio(band(120, 300), band(1500, 8000)),
                spread, _kurtosis(envelope),
                float(np.max(np.abs(attack)) / (np.sqrt(np.mean(attack ** 2)) + EPS)),
                _ratio(energy(clip, (0, .015)), energy(clip, (.015, .080))),
                _ratio(band(400, 1500), band(1500, 8000)),
                band(30, 200) / total, band(200, 2000) / total,
                band(2000, 14000) / total, band(4000, 14000) / total,
                *mfcc.mean(axis=1), *delta.mean(axis=1),
                float(np.log(background + EPS)), _ratio(transient, background),
                float(background > 1e-6), float(start > before),
            ])
        result = np.asarray(vectors, dtype=float).reshape(-1, len(NAMES) + len(CONTEXT_NAMES))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite drum fingerprint features")
        return result
