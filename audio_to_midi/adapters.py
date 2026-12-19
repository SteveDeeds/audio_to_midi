"""Project adapters for the shared transcription providers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from audio_to_midi.domain import Note, NoteStore, Project, Track
from audio_to_midi import velocity
from core.models import CorrectionModel
from core import onset_features
from core.mono_pitch import pitch_agreement
from audio_to_midi.vocal_settings import VOCAL_MODELS, VocalParameters
from audio_to_midi.model_choices import MODELS, MADMOM_COMBINATIONS, input_source


def normalize_key(value: str) -> str:
    if not value.strip():
        return ""
    parts = value.strip().split()
    token = parts[0]
    minor = token.endswith("m")
    tonic = token[:-1] if minor else token
    if tonic not in {"C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"}:
        raise ValueError("Key must be a note name with optional major/minor, e.g. Bb major or Am.")
    if len(parts) > 1:
        if len(parts) == 2 and parts[1].lower() in ("major", "minor"):
            minor = parts[1].lower() == "minor"
        elif not (parts[1].startswith("(") and parts[-1].endswith(")")):
            raise ValueError("Unrecognized key mode.")
    return tonic + ("m" if minor else "")


class Cancelled(Exception):
    """A request was cancelled without publishing a result."""


@dataclass(frozen=True)
class Prediction:
    start: Fraction
    end: Fraction
    notes: tuple[Note, ...]
    onsets: tuple[Fraction, ...]


class TrackBackend:
    """One worker-owned audio/provider cache per track and settings identity."""

    VOCAL_KEEP_THRESHOLD = 0.25

    def __init__(self, track: Track, project: Project):
        self.audio, self.sr = sf.read(track.audio_path, dtype="float32", always_2d=True)
        if not np.all(np.isfinite(self.audio)):
            raise ValueError("Stem contains non-finite audio samples.")
        self.audio = self.audio.mean(axis=1)
        self.audio = librosa.resample(self.audio, orig_sr=self.sr, target_sr=44100)
        self.sr = 44100
        peak = float(np.max(np.abs(self.audio)))
        if peak > 1e-6:
            self.audio /= peak
        self.grid = project.grid
        self.role = track.role
        self.model = track.model
        self.track_id = track.id
        self.duration = len(self.audio) / self.sr
        self.project_key = project.key
        self.provider = None
        self._feature_windows: dict[int, tuple] = {}
        self._legacy_features = bool(track.settings.get("onset_profile"))
        self._cqt_data = None
        self._drum_levels = None
        self._drum_fingerprints = None
        self._path = track.audio_path
        self._source = input_source(track)
        self._inference_path = project.mix_path if self._source == "mix" else track.audio_path
        if not self._inference_path:
            raise ValueError("Mix-derived YourMT3+ requires a full mix in this project.")
        self._decoder_parameters = track.settings.get("decoder_parameters", {})
        if not isinstance(self._decoder_parameters, dict):
            raise ValueError("Decoder parameters must be an object.")
        from audio_to_midi.model_evidence import validate_parameters
        validate_parameters(self.model, self._decoder_parameters)
        self.monophonic = self.role == "vocals" or self.model in MADMOM_COMBINATIONS
        license_key = "madmom_license_acknowledged" if track.model in (*VOCAL_MODELS, *MADMOM_COMBINATIONS) else "license_acknowledged"
        self._license_acknowledged = track.settings.get(license_key, False) is True
        self.features: dict[Fraction, tuple[float, float, float, float]] = {}
        self.attacks: np.ndarray | None = None
        self._harmony_paths = (
            [project.mix_path] if project.mix_path else [
                t.audio_path for t in project.tracks if t.role != "drums"
            ]
        )
        self._other_paths = [t.audio_path for t in project.tracks if t.role == "other"]

    def _check_provider(self) -> None:
        if self.model not in MODELS[self.role]:
            raise ValueError(f"Unsupported {self.role} model: {self.model}")
        if self.provider is not None:
            return
        if (self.model in ("adtof", "piano_hr", *VOCAL_MODELS, *MADMOM_COMBINATIONS)) and not self._license_acknowledged:
            raise ValueError(
                "Acknowledge this backend's checkpoint license and possible first-use download "
                "before transcription (ADTOF/MADMoM onset weights are non-commercial; review piano-HR terms)."
            )
        if self.role == "vocals" and self.model in VOCAL_MODELS:
            from audio_to_midi.vocals import VocalTranscriber

            self.provider = VocalTranscriber(self.audio, self.sr, self.model, normalize_key(self.project_key))
            return
        if self.model == "yourmt3":
            return
        if self.model in MADMOM_COMBINATIONS:
            from audio_to_midi.evidence_providers import InstrumentOnsetTranscriber
            self.provider = InstrumentOnsetTranscriber(self.audio, self.sr, self._path, self._decoder_parameters)
        elif self.role == "vocals":
            from core.mono_pitch import MonoTranscriber
            from core.chord_analysis import key_to_scale_pcs

            provider = MonoTranscriber(self.audio, self.sr, self.track_id)
            provider.decoder_parameters = self._decoder_parameters
            # Supply explicit project harmony rather than filename-based siblings.
            key = normalize_key(self.project_key or self._detect_project_key())
            scale = key_to_scale_pcs(key)
            if key.endswith("m"):
                tonic = librosa.note_to_midi(key.split()[0].rstrip("m") + "4") % 12
                scale.add((tonic + 11) % 12)
            harmony_times, harmony = np.array([]), np.zeros((12, 0))
            if self._other_paths:
                from scipy import ndimage
                from audio_to_midi.application import _load_sum

                other = _load_sum(self._other_paths, lambda: False)
                harmony = librosa.feature.chroma_cqt(y=other, sr=22050, hop_length=2048, norm=None)
                harmony = ndimage.uniform_filter1d(harmony, size=max(1, int(.8 * 22050 / 2048)), axis=1)
                level = harmony.sum(axis=0)
                harmony /= harmony.max(axis=0, keepdims=True) + 1e-9
                harmony[:, level < .05 * np.percentile(level, 95)] = 0
                harmony_times = librosa.times_like(harmony, sr=22050, hop_length=2048)
            provider._context = scale, harmony_times, harmony
            provider._context_window = None
            self.provider = provider
        elif self.role in ("bass", "piano", "guitar", "other", "mix"):
            from audio_to_midi.evidence_providers import EvidencePolyTranscriber
            self.provider = EvidencePolyTranscriber(self.audio, self.sr, self._path, self._decoder_parameters)
        else:
            from core.adtof_drums import AdtofDrumTranscriber

            self.provider = AdtofDrumTranscriber(self._path)

    @classmethod
    def create(cls, track: Track, project: Project) -> TrackBackend:
        return cls(track, project)

    def _detect_project_key(self) -> str:
        from core.analysis import detect_key_from_chroma

        if self.role == "bass" and self._harmony_paths == [self._path]:
            raise ValueError("Bass alone is unreliable for key detection. Set a key or import the full mix/other pitched stems.")
        parts = []
        for path in self._harmony_paths:
            audio, _ = librosa.load(path, sr=22050, duration=60)
            if np.any(audio):
                parts.append(librosa.feature.chroma_stft(y=audio, sr=22050).mean(axis=1))
        if not parts:
            raise ValueError("No pitched harmony is audible. Set the project key explicitly.")
        return detect_key_from_chroma(np.mean(parts, axis=0))

    def _candidate_features(self, beat: Fraction) -> tuple[float, float, float, float]:
        cached = self.features.get(beat)
        if cached is not None:
            return cached
        time = self.grid.beat_to_seconds(beat)
        half = (self.grid.beat_to_seconds(beat + self.grid.subdivision) - time) / 2
        # Imported profiles retain the exact whole-stem feature normalization.
        window = -1 if self._legacy_features else int(
            max(0.0, min(time, self.duration - 1 / self.sr)) // 4)
        data = self._feature_windows.get(window)
        if data is None:
            first = 0 if window < 0 else max(0, int((window * 4 - 2) * self.sr) // 512 * 512)
            last = len(self.audio) if window < 0 else min(len(self.audio), int((window * 4 + 6) * self.sr))
            audio = self.audio[first:last]
            offset = first / self.sr
            smooth = max(16, int(0.028 * self.sr))
            envelope = np.convolve(np.abs(audio).astype(float), np.ones(smooth) / smooth, mode="same")
            samples = np.arange(0, len(envelope), 512)
            chroma = librosa.feature.chroma_cqt(
                y=audio, sr=self.sr, hop_length=512, bins_per_octave=36,
            )
            cqt_times, magnitude = self._cqt()
            times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=self.sr, hop_length=512) + offset
            data = samples / self.sr + offset, envelope[samples], times, chroma, cqt_times, magnitude
            self._feature_windows[window] = data
        env_times, envelope, times, chroma, cqt_times, magnitude = data
        a, b = max(0.0, time - half), min(self.duration, time + half)
        transient = onset_features.transient_intensity(env_times, envelope, a, b)
        delta = onset_features.chroma_delta(times, chroma, time, half * 2)
        energy_db = onset_features.rms_db(self.audio, self.sr, a, b)
        spike = onset_features.percussive_spike(cqt_times, magnitude, time, half * 2)
        result = transient, delta, energy_db, spike
        self.features[beat] = result
        return result

    CQT_LOW_MIDI = 12

    def _cqt(self) -> tuple[np.ndarray, np.ndarray]:
        """Whole-stem semitone CQT magnitude (MIDI 12..94), computed once per backend."""
        if self._cqt_data is None:
            magnitude = np.abs(librosa.cqt(
                self.audio, sr=self.sr, hop_length=512,
                fmin=librosa.midi_to_hz(self.CQT_LOW_MIDI), n_bins=83,
            )).astype(np.float32)
            times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=self.sr, hop_length=512)
            self._cqt_data = times, magnitude, velocity.reference_power(magnitude)
        times, magnitude, _ = self._cqt_data
        return times, magnitude

    def _velocity(self, pitch: int, t0: float, t1: float) -> int:
        """Velocity from the CQT power of the note's first harmonics at its attack."""
        times, magnitude = self._cqt()
        power = velocity.harmonic_power(times, magnitude, self.CQT_LOW_MIDI, pitch, t0, t1)
        return velocity.velocity(power, self._cqt_data[2])

    def _onset_labels(self, track: Track) -> dict[Fraction, bool]:
        labels = {
            Fraction(str(row["beat"])): bool(row["keep"])
            for row in track.training if row.get("domain") == "onset"
        }
        if self.role != "vocals":
            return labels
        # A corrected held note is evidence against re-attacks, even when
        # its old markers and positive onset labels have not been cleaned up.
        for note in track.notes.authored:
            for beat in labels:
                if note.start < beat < note.end:
                    labels[beat] = False
            beat = self.grid.snap(note.start)
            if beat <= note.start:
                beat += self.grid.subdivision
            while beat < note.end:
                labels[beat] = False
                beat += self.grid.subdivision
        for note in track.notes.authored:
            labels[note.start] = True
        return labels

    def predict(
        self, track: Track, start: Fraction, end: Fraction,
        cancelled: Callable[[], bool],
        report: Callable[[str], None] = lambda text: None,
    ) -> Prediction:
        if cancelled():
            raise Cancelled()
        self._check_provider()
        provider = self.provider
        grid = self.grid
        t0 = max(0.0, grid.beat_to_seconds(start))
        t1 = min(self.duration, grid.beat_to_seconds(end))
        if t1 <= t0:
            raise ValueError("Requested interval has no audio.")
        if self.model == "yourmt3":
            from audio_to_midi.drum_lanes import lanes_for, output_pitch
            from audio_to_midi.model_evidence import file_evidence
            from audio_to_midi.yourmt3 import select_notes
            source = "mix" if self._source == "mix" else f"stem:{self.role}"
            arrays = file_evidence(self._inference_path, source, "yourmt3", cancelled, report)
            rows = select_notes(arrays, self.role, self._source, self._decoder_parameters)
            lanes = lanes_for(track) if self.role == "drums" else None
            notes = []
            for a, b, pitch, level, program, drum in rows:
                beat = max(Fraction(0), grid.snap(grid.seconds_to_beat(float(a))))
                if start <= beat < end:
                    stop = min(end, max(beat + grid.subdivision, grid.snap_end(grid.seconds_to_beat(float(b)))))
                    midi = output_pitch(lanes, int(pitch)) if lanes is not None else int(pitch)
                    notes.append(self._note(beat, stop, midi, int(level)))
            if cancelled():
                raise Cancelled()
            return Prediction(start, end, tuple(notes), tuple(sorted({n.start for n in notes})))
        if self.role == "vocals" and self.model in VOCAL_MODELS:
            parameters = VocalParameters.from_dict(track.settings.get("vocal_parameters", {}))
            notes, _ = provider.transcribe(track.id, grid, start, end, parameters,
                                          self._onset_labels(track), cancelled)
            # This provider is monophonic: authored vocal notes exclude generated
            # alternatives of any pitch, not only the same-pitch overlay.
            blockers = [(max(start, n.start), min(end, n.end), None)
                        for n in track.notes.authored if n.start < end and start < n.end]
            if blockers:
                notes = NoteStore(generated=notes, rejections=blockers).resolved()
            if cancelled():
                raise Cancelled()
            return Prediction(start, end, tuple(notes), tuple(sorted({n.start for n in notes})))
        audio_start = min(end, max(start, grid.snap(grid.seconds_to_beat(t0))))
        if self.role == "drums":
            from audio_to_midi.drum_lanes import lanes_for, output_pitch
            from core.adtof_drums import CLASS_MIDI

            lanes = lanes_for(track)
            families = {lane.pitch: lane.family for lane in lanes}
            from audio_to_midi.model_evidence import file_evidence, threshold
            if not provider.ready:
                arrays = file_evidence(self._path, f"stem:{self.role}", "adtof", cancelled, report)
                provider.set_activations(arrays["activation"])
            # Replay only the current snapshot so undo also undoes adaptation.
            from core.adtof_drums import AdtofDrumTranscriber
            defaults = (
                [threshold(self._decoder_parameters, "onset_threshold", 0)] * 5
                if "onset_threshold" in self._decoder_parameters else provider._defaults
            )
            fresh = AdtofDrumTranscriber(self._path, defaults)
            fresh.set_activations(provider._act)
            self.provider = provider = fresh
            for label in track.training:
                if label.get("domain") == "drum":
                    family = families[int(label["pitch"])]
                    if family is None:
                        continue
                    provider.record_feedback(
                        float(label["start"]), float(label["end"]),
                        CLASS_MIDI[family], bool(label["keep"]),
                    )
            from core.adtof_drums import drum_class

            if self._drum_levels is None:
                self._drum_levels = velocity.DrumLevels(self.audio, self.sr)
            hits = [replace(hit, midi=output_pitch(lanes, hit.midi)) for hit in provider.hits()]
            authored = {(note.start, note.pitch) for note in track.notes.authored}
            positives = {
                (max(Fraction(0), grid.snap(grid.seconds_to_beat(float(label["start"])))), int(label["pitch"]))
                for label in track.training if label.get("domain") == "drum" and label["keep"]
            } & authored
            if positives:
                from audio_to_midi.drum_fingerprints import DrumFingerprints

                def check():
                    if cancelled():
                        raise Cancelled()

                if self._drum_fingerprints is None:
                    report("Preparing CPU drum fingerprints from cached evidence...")
                    self._drum_fingerprints = DrumFingerprints(
                        self.audio, self.sr, provider._act, grid, check)
                report("Applying positive drum fingerprints...")
                existing = {(max(Fraction(0), grid.snap(grid.seconds_to_beat(hit.time))), hit.midi)
                            for hit in hits}
                for hit in self._drum_fingerprints.suggest(positives, check, families):
                    key = (self._drum_fingerprints.beat(hit.time), hit.midi)
                    if key not in existing:
                        hits.append(hit)
                        existing.add(key)
            levels = self._drum_levels.velocities([
                (hit.time, families[hit.midi] if hit.midi in families else drum_class(hit.midi)) for hit in hits
            ])
            notes = []
            for hit, level in zip(hits, levels):
                beat = max(Fraction(0), grid.snap(grid.seconds_to_beat(hit.time)))
                if start <= beat < end:
                    notes.append(replace(
                        self._note(beat, min(end, beat + grid.subdivision), hit.midi, level),
                        confidence=float(hit.strength),
                    ))
            if cancelled():
                raise Cancelled()
            return Prediction(start, end, tuple(notes), tuple(sorted({n.start for n in notes})))

        from audio_to_midi.evidence_providers import EvidencePolyTranscriber, InstrumentOnsetTranscriber
        if isinstance(provider, (EvidencePolyTranscriber, InstrumentOnsetTranscriber)):
            provider.report = report
        if self.model == "precision_pitch":
            provider.set_calibration(tuple(sorted(
                (grid.beat_to_seconds(note.start), grid.beat_to_seconds(note.end), note.pitch)
                for note in track.notes.authored
            )))
        if not provider.prepare(t0, t1, self.role, self.model, should_cancel=cancelled):
            raise Cancelled()
        if cancelled():
            raise Cancelled()
        self.attacks = provider.onset_times(self.role, self.model)
        report("Applying learned edits and measuring note dynamics...")
        legacy_features = bool(track.settings.get("onset_profile"))
        if legacy_features != self._legacy_features:
            self.features.clear()
            self._legacy_features = legacy_features
        baseline = {
            max(Fraction(0), grid.snap(grid.seconds_to_beat(float(t))))
            for t in self.attacks
        }
        model = CorrectionModel()
        profile = track.settings.get("onset_profile")
        if profile:
            model.load_dict(profile, merge=False)
        labels = self._onset_labels(track)
        examples = []
        for beat, keep in labels.items():
            if cancelled():
                raise Cancelled()
            examples.append((
                *self._candidate_features(beat), keep,
                int(beat * 1000000), "user",
            ))
        if examples:
            model.record_candidate_batch(examples)
        # Held-note negatives are plentiful; retain sensitivity to quieter
        # syllables while the note interiors still veto false boundaries.
        threshold = self.VOCAL_KEEP_THRESHOLD if (
            self.role == "vocals" and track.notes.authored and False in labels.values()
        ) else 0.5
        active = set()
        cursor = audio_start
        while cursor < end:
            probability = model.candidate_keep_prob(*self._candidate_features(cursor)) if examples or profile else None
            if (probability is not None and probability >= threshold) or (
                probability is None and cursor in baseline
            ):
                active.add(cursor)
            cursor += grid.subdivision
        for beat, keep in labels.items():
            if keep:
                active.add(beat)
            else:
                active.discard(beat)
        active.update(n.start for n in track.notes.authored if start <= n.start < end)
        # Held changes are an explicit backend policy, not raw f0 boundaries.
        if self.monophonic and track.settings.get("stable_pitch_changes", True):
            active.update(
                grid.snap(grid.seconds_to_beat(t))
                for t in provider.pitch_changes(t0, t1, self.role, self.model)
            )
        for beat, keep in labels.items():
            if not keep:
                active.discard(beat)
        bounds = sorted({audio_start, end} | {b for b in active if audio_start <= b < end})
        notes: list[Note] = []
        for a, b in zip(bounds, bounds[1:]):
            if cancelled():
                raise Cancelled()
            ta, tb = max(t0, grid.beat_to_seconds(a)), min(t1, grid.beat_to_seconds(b))
            if self.monophonic:
                answer = provider.block_pitch(ta, tb, self.role, self.model)
                if answer is None:
                    continue
                pitches, release = answer
                stop = min(b, max(a + grid.subdivision, grid.snap(grid.seconds_to_beat(release))))
                candidate = self._note(a, stop, pitches[0], self._velocity(pitches[0], ta, release))
                _, contour = provider.contour(ta, release, self.role, self.model)
                candidate = replace(candidate, confidence=pitch_agreement(contour, pitches[0]))
                if a == start and a not in active:
                    previous = next((
                        n for n in track.notes.generated
                        if n.pitch == candidate.pitch and n.end == a
                    ), None)
                    if previous:
                        candidate = replace(candidate, id=previous.id, velocity=previous.velocity)
                notes.append(candidate)
            else:
                for answer in provider.block_notes(
                    ta, tb, self.role, self.model,
                    (grid.beat_to_seconds(a + grid.subdivision) - grid.beat_to_seconds(a)) / 2 + 1e-6,
                )[:int(track.settings.get("polyphony", 1 if self.role == "bass" else 8))]:
                    stop = min(b, max(a + grid.subdivision, grid.snap(grid.seconds_to_beat(answer.release))))
                    previous = next((
                        n for n in reversed(notes) if n.pitch == answer.midi and n.end == a
                    ), None)
                    if answer.continues and previous:
                        notes.remove(previous)
                        confidence = (
                            min(previous.confidence, answer.confidence)
                            if previous.confidence is not None and answer.confidence is not None else None
                        )
                        notes.append(replace(previous, end=stop, confidence=confidence))
                    else:
                        # piano_hr predicts real key velocities; Basic Pitch's amplitude is closer to confidence.
                        level = (
                            max(1, round(answer.velocity * 127)) if self.model == "piano_hr"
                            else self._velocity(answer.midi, ta, answer.release)
                        )
                        candidate = replace(self._note(a, stop, answer.midi, level),
                                            confidence=answer.confidence)
                        if answer.continues and a == start:
                            previous = next((
                                n for n in track.notes.generated
                                if n.pitch == answer.midi and n.end == a
                            ), None)
                            if previous:
                                candidate = replace(candidate, id=previous.id, velocity=previous.velocity)
                        notes.append(candidate)
        return Prediction(start, end, tuple(notes), tuple(sorted({n.start for n in notes})))

    def _note(self, start: Fraction, end: Fraction, pitch: int, velocity: int) -> Note:
        return Note(
            f"{self.track_id}:{start}:{pitch}", start, end, pitch, velocity, "generated",
        )
