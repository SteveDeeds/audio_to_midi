"""Strict-candidate spectral support promoted from the precision-first study."""

from collections.abc import Callable

import librosa
import numpy as np
from threadpoolctl import threadpool_limits

from core.instrument_dictionary import InstrumentDictionary

SAMPLE_RATE = 22050
HOP = 256
MIDIS = np.arange(21, 109)
SUPPORT_THRESHOLDS = {
    "piano": 0.23776862025260925,
    "bass": 0.24872394278645515,
    "guitar": 0.1970754787325859,
}


def generic_dictionary() -> np.ndarray:
    bins = np.arange(288)[:, None]
    center = (MIDIS[None, :] - 21) * 3
    basis = sum(
        np.exp(-.5 * ((bins - center - 36 * np.log2(h)) / .85) ** 2) / h ** 1.1
        for h in range(1, 13)
    )
    return (basis / np.linalg.norm(basis, axis=0)).astype(np.float32)


@threadpool_limits.wrap(limits=2, user_api="blas")
def fit_activations(basis: np.ndarray, spectrum: np.ndarray, check: Callable[[], None]) -> np.ndarray:
    gram = basis.T @ basis
    projection = basis.T @ spectrum
    activations = np.empty_like(projection)
    previous = np.full((basis.shape[1], 1), .01, dtype=np.float32)
    for start in range(0, spectrum.shape[1], 128):
        check()
        target = projection[:, start:start + 128]
        values = np.maximum(target, previous * .1)
        for _ in range(60):
            values *= target / np.maximum(gram @ values + .005, 1e-9)
        activations[:, start:start + 128] = values
        previous = values[:, -1:]
    return activations


@threadpool_limits.wrap(limits=2, user_api="blas")
def learned_dictionary(spectrum: np.ndarray, times: np.ndarray, notes: tuple,
                       generic: np.ndarray, check: Callable[[], None]) -> tuple[np.ndarray, list[int]]:
    labels = sorted({pitch for _, _, pitch in notes})
    activity = np.zeros((len(labels), len(times)), dtype=np.float32)
    for index, pitch in enumerate(labels):
        for onset, offset, note_pitch in notes:
            if note_pitch == pitch:
                activity[index, (times >= onset) & (times < offset)] = 1
    keep = activity.sum(axis=1) >= 3
    labels = [pitch for pitch, valid in zip(labels, keep) if valid]
    activity = activity[keep]
    if not labels:
        raise ValueError("Reviewed notes have insufficient spectral frames for dictionary calibration.")
    basis = generic[:, np.array(labels) - 21].copy()
    mask = (basis > basis.max(axis=0) * .002).astype(np.float32)
    active = activity > 0
    weights = activity * np.maximum(np.linalg.norm(spectrum, axis=0), 1e-6)
    for _ in range(80):
        check()
        weights *= (basis.T @ spectrum) / np.maximum((basis.T @ basis) @ weights, 1e-9)
        weights *= active
        basis *= (spectrum @ weights.T) / np.maximum(basis @ (weights @ weights.T), 1e-9)
        basis *= mask
        norm = np.maximum(np.linalg.norm(basis, axis=0), 1e-9)
        basis /= norm
        weights *= norm[:, None]
    dictionary = InstrumentDictionary(max_prototypes_per_midi=1)
    for index, pitch in enumerate(labels):
        if not dictionary.add_atom(pitch, basis[:, index], source="calibration"):
            raise ValueError(f"Reviewed MIDI {pitch} has no usable calibrated template.")
    return dictionary.build_augmented_dictionary(generic, MIDIS.tolist())


class SpectralSupport:
    def __init__(self, audio: np.ndarray, sample_rate: int):
        self.audio = audio
        self.sample_rate = sample_rate
        self.calibration: tuple = ()
        self._base = None
        self._roll = None

    def set_calibration(self, notes: tuple) -> bool:
        if notes == self.calibration:
            return False
        self.calibration = notes
        self._roll = None
        return True

    def prepare(self, check: Callable[[], None], report: Callable[[str], None]) -> None:
        if self._roll is not None:
            return
        check()
        if self._base is None:
            report("Preparing spectral dictionary support...")
            audio = librosa.resample(self.audio, orig_sr=self.sample_rate, target_sr=SAMPLE_RATE)
            magnitude = np.abs(librosa.cqt(
                audio, sr=SAMPLE_RATE, hop_length=HOP, fmin=librosa.midi_to_hz(21),
                n_bins=288, bins_per_octave=36)).astype(np.float32)
            check()
            times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=SAMPLE_RATE, hop_length=HOP)
            if not np.any(magnitude):
                report("Stem is silent; there is no spectral support for generated notes.")
                self._roll = np.zeros((88, len(times)), dtype=np.float32)
                self._base = times, magnitude, generic_dictionary()
                return
            whitening = 1 / np.maximum(magnitude.mean(axis=1), float(magnitude.max()) * .0001) ** .35
            magnitude *= whitening[:, None]
            basis = generic_dictionary() * whitening[:, None]
            basis /= np.linalg.norm(basis, axis=0)
            self._base = times, magnitude, basis
        times, magnitude, generic = self._base
        notes = tuple(
            note for note in self.calibration
            if 21 <= note[2] <= 108 and note[1] - note[0] >= 3 * HOP / SAMPLE_RATE
        )
        if len(notes) != len(self.calibration):
            report("Dictionary calibration skips reviewed notes outside MIDI 21-108 or shorter than three frames.")
        if notes:
            report(f"Fitting dictionary from {len(notes)} reviewed notes; MIDI pitches are unchanged.")
            mask = np.zeros(len(times), dtype=bool)
            for onset, offset, _ in notes:
                mask |= (times >= onset) & (times < offset)
            basis, labels = learned_dictionary(magnitude[:, mask], times[mask], notes, generic, check)
        else:
            report("No eligible reviewed notes yet; using the generic dictionary control.")
            basis, labels = generic, MIDIS.tolist()
        activations = fit_activations(basis, magnitude, check)
        grouped = np.zeros((88, len(times)), dtype=np.float32)
        for index, pitch in enumerate(labels):
            grouped[pitch - 21] += activations[index]
        peaks = grouped.max(axis=0)
        positive = peaks[peaks > float(peaks.max()) * .0001]
        if not len(positive):
            raise ValueError("Audio has no positive spectral activation for dictionary support.")
        self._roll = np.clip(grouped / np.percentile(positive, 90), 0, 1).astype(np.float32)

    def score(self, onset: float, pitch: int) -> float:
        if self._roll is None or self._base is None:
            raise RuntimeError("Spectral support has not been prepared.")
        if not 21 <= pitch <= 108:
            raise ValueError("Dictionary candidates must be within MIDI 21-108.")
        times = self._base[0]
        first, last = np.searchsorted(times, [onset, onset + .2])
        first = min(first, len(times) - 1)
        last = min(max(last, first + 1), len(times))
        return float(self._roll[pitch - 21, first:last].max())
