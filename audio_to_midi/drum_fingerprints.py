"""Multi-label positive fingerprints; unreviewed classes never become negatives."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from core.adtof_drums import DrumHit, FPS, drum_class, peak_novelty
from .drum_features import CONTEXT_NAMES, NAMES, DrumFeatures
from .timebase import Grid

ACTIVATION_NAMES = tuple(f"adtof_{i}" for i in range(5))
FEATURE_NAMES = (*NAMES, *CONTEXT_NAMES, *ACTIVATION_NAMES)
MFCC_NAMES = tuple(f"mfcc_{i}" for i in range(1, 14))
FAMILY_NAMES = {
    0: ("low_mid_ratio", "body_noise_ratio", "low_fraction"),
    1: ("body_noise_ratio", "micro_spread", "envelope_kurtosis", "crest_factor",
        "stick_decay_ratio", "woody_ratio"),
    2: ("tom_early_f0", "tom_median_f0", "tom_drop", "low_mid_ratio"),
    3: ("cym_short_ratio", "cym_long_ratio", "bloom_seconds", "attack_bloom_ratio",
        "flatness", "spectral_kurtosis", "spectral_crest", "mid_air_ratio"),
}
FAMILY_NAMES[4] = FAMILY_NAMES[3]
FAMILY_NAMES[None] = ()


@dataclass
class Family:
    columns: list[int]
    scaler: StandardScaler
    clusterer: KMeans
    values: np.ndarray
    assignments: np.ndarray
    eligible: np.ndarray


class DrumFingerprints:
    def __init__(self, audio: np.ndarray, sr: int, activations: np.ndarray, grid: Grid,
                 check: Callable[[], None]):
        self.grid = grid
        self.activations = np.asarray(activations)
        if (self.activations.ndim != 2 or self.activations.shape[1] != 5
                or not len(self.activations) or not np.isfinite(self.activations).all()
                or np.any((self.activations < 0) | (self.activations > 1))):
            raise ValueError("Invalid cached ADTOF activations for fingerprints")
        self.lookup = {}
        self.samples = {}
        self.families = {}
        self._signature = None
        self._suggestions = ()
        with threadpool_limits(limits=1):
            check()
            self.features = DrumFeatures(audio, sr)
            novelty = peak_novelty(self.activations).max(axis=1)
            selected = {}

            def consider(time, strength):
                if not 0 <= time < len(audio) / sr:
                    return
                beat = self.beat(time)
                if beat not in selected or strength > selected[beat][1]:
                    selected[beat] = (float(time), float(strength))

            for frame in np.flatnonzero(novelty >= .05):
                consider(frame / FPS, novelty[frame])
            for time in self.features.onsets(check):
                consider(time, 0)
            self.beats = sorted(selected)
            self.times = np.array([selected[beat][0] for beat in self.beats])
            self.lookup = {beat: index for index, beat in enumerate(self.beats)}
            values = self._extract(self.times, check)
            for cls, names in FAMILY_NAMES.items():
                check()
                if not len(values):
                    break
                columns = sorted({FEATURE_NAMES.index(name) for name in
                                  (*names, *MFCC_NAMES, *CONTEXT_NAMES, *ACTIVATION_NAMES)})
                band = "low_fraction" if cls in (0, 2) else "body_fraction" if cls == 1 else "high_fraction"
                eligible = (np.ones(len(values), dtype=bool) if cls is None else
                            (values[:, FEATURE_NAMES.index(band)] >= .12) |
                            (values[:, FEATURE_NAMES.index(f"adtof_{cls}")] >= .05))
                fit = values[eligible][:, columns]
                if not len(fit):
                    continue
                scaler = StandardScaler().fit(fit)
                transformed = scaler.transform(values[:, columns])
                count = min(10, len(np.unique(fit, axis=0)), max(1, len(fit) // 3))
                clusterer = KMeans(n_clusters=count, n_init=5, random_state=2026).fit(
                    scaler.transform(fit))
                self.families[cls] = Family(columns, scaler, clusterer, transformed,
                                             clusterer.predict(transformed), eligible)
            check()
        self.values = values

    def beat(self, time: float) -> Fraction:
        return max(Fraction(0), self.grid.snap(self.grid.seconds_to_beat(float(time))))

    def _extract(self, times, check):
        acoustic = self.features.extract(times, check)
        activations = []
        for time in times:
            frame = min(len(self.activations) - 1, int(round(float(time) * FPS)))
            activations.append(self.activations[max(0, frame - 2):min(len(self.activations), frame + 3)].max(axis=0))
        return np.c_[acoustic, np.asarray(activations).reshape(-1, 5)]

    def suggest(self, positives: set[tuple[Fraction, int]], check: Callable[[], None],
                families: dict[int, int | None] | None = None) -> tuple[DrumHit, ...]:
        families = {} if families is None else families
        signature = (tuple(sorted(positives)), tuple(sorted(families.items())))
        check()
        if signature == self._signature:
            return self._suggestions
        proposals = {}
        with threadpool_limits(limits=1):
            for beat, pitch in signature[0]:
                check()
                if not isinstance(beat, Fraction) or type(pitch) is not int or not 0 <= pitch <= 127:
                    raise ValueError("Invalid positive drum fingerprint label")
                row = self.lookup.get(beat)
                if row is not None:
                    sample = self.values[row]
                else:
                    if beat not in self.samples:
                        self.samples[beat] = self._extract([self.grid.beat_to_seconds(beat)], check)[0]
                    sample = self.samples[beat]
                family = self.families.get(families[pitch] if pitch in families else drum_class(pitch))
                if family is None:
                    continue
                transformed = family.scaler.transform(sample[None, family.columns])
                cluster = family.clusterer.predict(transformed)[0]
                distances = np.linalg.norm(family.values - transformed, axis=1) / np.sqrt(len(family.columns))
                accepted = family.eligible & (family.assignments == cluster) & (distances <= 1.5)
                for index in np.flatnonzero(accepted):
                    key = (self.beats[index], pitch)
                    strength = float(1 / (1 + distances[index]))
                    if key not in proposals or strength > proposals[key].strength:
                        proposals[key] = DrumHit(float(self.times[index]), pitch, strength)
            check()
        self._suggestions = tuple(proposals[key] for key in sorted(proposals))
        self._signature = signature
        return self._suggestions
