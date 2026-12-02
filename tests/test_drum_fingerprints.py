from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audio_to_midi import application as app
from audio_to_midi.adapters import Cancelled, TrackBackend
from audio_to_midi.domain import Project
from audio_to_midi.drum_features import DrumFeatures, NAMES, CONTEXT_NAMES
from audio_to_midi.drum_fingerprints import DrumFingerprints
from audio_to_midi.storage import load_project, save_project
from audio_to_midi.timebase import Grid
from core.adtof_drums import AdtofDrumTranscriber


def mixture():
    sr = 32000
    audio = np.zeros(4 * sr, dtype=np.float32)
    time = np.arange(int(.15 * sr)) / sr
    pulse = (np.sin(2 * np.pi * 110 * time) +
             .15 * np.random.default_rng(42).standard_normal(len(time))) * np.exp(-time * 30)
    times = np.array([.25, 1.25, 2.25, 3.25])
    for onset in times:
        start = int(onset * sr)
        audio[start:start + len(pulse)] = pulse
    frames = np.zeros((400, 5), dtype=np.float32)
    frames[(times * 100).astype(int), 1] = .8
    return audio, sr, times, frames


class DrumFingerprintTests(unittest.TestCase):
    def test_simultaneous_labels_remain_independent_and_feedback_can_be_removed(self):
        audio, sr, times, frames = mixture()
        with patch.object(DrumFeatures, "onsets", return_value=times):
            bank = DrumFingerprints(audio, sr, frames, Grid(), lambda: None)
        positive = {(F(1, 2), 43), (F(1, 2), 38), (F(1, 2), 62)}
        learned = bank.suggest(positive, lambda: None)
        actual = {(bank.beat(hit.time), hit.midi) for hit in learned}
        self.assertEqual(actual, {(F(1, 2) + 2 * index, pitch)
                                  for index in range(4) for pitch in (43, 38, 62)})
        with patch.object(bank.features, "extract", side_effect=AssertionError("Unnecessary feature recomputation")):
            self.assertEqual(bank.suggest(positive, lambda: None), learned)
            with patch.object(bank.families[2].scaler, "transform",
                              wraps=bank.families[2].scaler.transform) as transform:
                remapped = bank.suggest({(F(1, 2), 80)}, lambda: None, {80: 2})
            self.assertTrue(transform.called, "Remapped MIDI 80 must still use the tom acoustic family")
            self.assertEqual({(bank.beat(hit.time), hit.midi) for hit in remapped},
                             {(F(1, 2) + 2 * index, 80) for index in range(4)})
        self.assertFalse(bank.suggest(set(), lambda: None))
        self.assertEqual(bank.suggest(positive, lambda: None), learned)

    def test_cymbal_wash_is_context_not_a_forced_onset_label(self):
        sr = 32000
        time = np.arange(sr) / sr
        tail = np.sin(2 * np.pi * 7000 * time) * np.exp(-time / .8)
        fresh = tail.copy()
        fresh[time < .4] = 0
        old_context = DrumFeatures(tail, sr).extract([.4], lambda: None)[0, len(NAMES):]
        new_context = DrumFeatures(fresh, sr).extract([.4], lambda: None)[0, len(NAMES):]
        contrast = CONTEXT_NAMES.index("high_attack_contrast")
        self.assertGreater(new_context[contrast], old_context[contrast] + 5)

    def test_cached_backend_preserves_deletions_simultaneous_hits_and_saved_feedback(self):
        audio, sr, times, frames = mixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "drums.wav"
            sf.write(path, audio, sr)
            project = Project.create("Drums", Grid())
            track = app.add_stem(project, path, "drums")
            track.model = "adtof"
            track.settings["license_acknowledged"] = True
            backend = TrackBackend.create(track, project)
            backend.provider = AdtofDrumTranscriber(str(path))
            backend.provider.set_activations(frames)
            with patch("core.adtof_drums.compute_activations",
                       side_effect=AssertionError("Must reuse cached neural evidence")):
                initial = backend.predict(track, F(0), F(8), lambda: False)
                self.assertEqual({note.pitch for note in initial.notes}, {38})
                self.assertIsNone(backend._drum_fingerprints)
                for pitch in (43, 62):
                    track.notes.author(F(1, 2), F(3, 4), pitch)
                    app.record_drum(track, project, F(1, 2), F(3, 4), pitch, True)
                with patch.object(DrumFeatures, "onsets", return_value=times):
                    learned = backend.predict(track, F(0), F(8), lambda: False)
                learned_cells = {(note.start, note.pitch) for note in learned.notes}
                self.assertTrue({(F(1, 2) + 2 * index, 38) for index in range(4)} <= learned_cells)
                self.assertTrue(any(note.start > F(1, 2) and note.pitch == 43 for note in learned.notes))
                self.assertTrue(any(note.start > F(1, 2) and note.pitch == 62 for note in learned.notes))
                head = backend._drum_fingerprints
                positive_state = deepcopy((track.notes.authored, track.training))
                track.notes.reject(F(5, 2), F(11, 4), 43)
                app.record_drum(track, project, F(5, 2), F(11, 4), 43, False)
                rejected = backend.predict(track, F(0), F(8), lambda: False)
                self.assertTrue(app.publish(project, app.token(project, track), rejected))
                visible = {(note.start, note.pitch) for note in track.notes.resolved()}
                self.assertNotIn((F(5, 2), 43), visible)
                self.assertIn((F(5, 2), 38), visible)
                self.assertTrue(any(not keep for _, _, keep in backend.provider._feedback.values()))
                self.assertIs(backend._drum_fingerprints, head)

                project_path = root / "project.json"
                save_project(project, project_path)
                restored = load_project(project_path)
                saved_track = restored.track(track.id)
                fresh = TrackBackend.create(saved_track, restored)
                fresh.provider = AdtofDrumTranscriber(str(path))
                fresh.provider.set_activations(frames)
                with patch.object(DrumFeatures, "onsets", return_value=times):
                    replayed = fresh.predict(saved_track, F(0), F(8), lambda: False)
                self.assertEqual({(note.start, note.pitch) for note in replayed.notes},
                                 {(note.start, note.pitch) for note in rejected.notes})

                track.notes.authored, track.training = [], []
                undone = backend.predict(track, F(0), F(8), lambda: False)
                self.assertEqual({note.pitch for note in undone.notes}, {38})
                track.notes.authored, track.training = positive_state
                redone = backend.predict(track, F(0), F(8), lambda: False)
                self.assertEqual({(note.start, note.pitch) for note in redone.notes}, learned_cells)

    def test_cancellation_and_invalid_evidence_are_explicit(self):
        audio, sr, _, frames = mixture()
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise Cancelled()

        with self.assertRaises(Cancelled):
            DrumFingerprints(audio, sr, frames, Grid(), cancel)
        with self.assertRaisesRegex(ValueError, "activations"):
            DrumFingerprints(audio, sr, np.full((10, 5), np.nan), Grid(), lambda: None)
