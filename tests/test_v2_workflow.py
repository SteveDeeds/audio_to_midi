import contextlib
from copy import deepcopy
from fractions import Fraction as F
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

from audio_to_midi import application as app
from audio_to_midi.adapters import Cancelled, Prediction, TrackBackend
from audio_to_midi.domain import Note, NoteStore, Project
from audio_to_midi.midi import export_midi, import_notes
from audio_to_midi.storage import load_project, save_project
from audio_to_midi.timebase import Grid
from audio_to_midi.__main__ import main


class MonoEvidence:
    def contour(self, a, b, *args):
        answer = self.block_pitch(a, b, *args)
        pitch = answer[0][0] if answer is not None else np.nan
        return np.linspace(a, b, 10, endpoint=False), np.full(10, pitch)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wav = self.root / "stem.wav"
        sf.write(self.wav, np.zeros(16000, dtype=np.float32), 8000)
        self.project = Project.create("Test", Grid(120, 6, 8, F(1, 6)))
        self.project.key = "C"
        self.track = app.add_stem(self.project, self.wav, "bass")
        self.track.model = "madmom_cnn_full"
        self.track.settings["madmom_license_acknowledged"] = True

    def test_role_models_and_alignment(self):
        second = app.add_stem(self.project, self.wav, "bass", name="Bass DI")
        self.assertNotEqual(second.id, self.track.id)
        second.notes.author(F(0), F(1), 40)
        self.assertFalse(self.track.notes.resolved())
        other = app.add_stem(self.project, self.wav, "other")
        self.assertEqual(other.model, "basic_pitch")
        self.assertFalse(app.complete(self.project, other))
        backend = TrackBackend.create(other, self.project)
        backend._check_provider()
        from audio_to_midi.evidence_providers import EvidencePolyTranscriber
        self.assertIsInstance(backend.provider, EvidencePolyTranscriber)
        sf.write(self.root / "short.wav", np.zeros(8000), 8000)
        with self.assertRaisesRegex(ValueError, "duration differs"):
            app.add_stem(self.project, self.root / "short.wav", "vocals")

    def test_many_named_tracks_round_trip_and_cli_selection(self):
        from audio_to_midi.__main__ import _track_for_role

        for i in range(20):
            app.add_stem(self.project, self.wav, "bass", name=f"Bass {i}")
        for i in range(2):
            app.add_stem(self.project, self.wav, "other", name=f"Other {i}")
        mix_track = app.add_stem(self.project, self.wav, "mix", name="Alternate mix")
        mix_track.color = "#12ab34"
        mix_track.notes.author(F(0), F(1), 60)
        self.project.tracks.reverse()
        save_project(self.project, self.root / "project")
        loaded = load_project(self.root / "project")
        self.assertEqual(loaded, self.project)
        self.assertIs(_track_for_role(loaded, "Alternate mix"), loaded.tracks[0])
        self.assertIs(_track_for_role(loaded, mix_track.id), loaded.tracks[0])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            _track_for_role(loaded, "bass")
        with self.assertRaisesRegex(ValueError, "15 independent"):
            export_midi(loaded, self.root / "too-many.mid")
        self.assertFalse((self.root / "too-many.mid").exists())
        output = self.root / "selected.mid"
        export_midi(loaded, output, [loaded.tracks[0]], include_chords=False)
        self.assertEqual(mido.MidiFile(output).tracks[1][0].name, "Alternate mix")

    def test_schema_five_track_migration_preserves_ids_and_edits(self):
        self.track.notes.author(F(0), F(1), 60)
        folder = self.root / "legacy"
        save_project(self.project, folder)
        manifest = folder / "project.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["schema_version"] = 5
        for track in data["tracks"]:
            track.pop("name")
            track.pop("color")
        manifest.write_text(json.dumps(data), encoding="utf-8")
        loaded = load_project(folder)
        self.assertEqual(loaded, self.project)
        self.assertEqual(loaded.tracks[0].label, "Bass")

    def test_publication_preserves_manual_and_rejections(self):
        self.track.notes.author(F(0), F(1), 60)
        self.track.notes.reject(F(1), F(2), 62)
        snapshot = app.token(self.project, self.track)
        prediction = Prediction(F(0), F(4), (
            Note("generated", F(0), F(4), 60),
            Note("rejected", F(1), F(2), 62),
        ), (F(0), F(1)))
        self.assertTrue(app.publish(self.project, snapshot, prediction))
        self.assertEqual([(n.start, n.end, n.pitch) for n in self.track.notes.resolved()], [
            (F(0), F(1), 60), (F(1), F(4), 60),
        ])
        self.assertTrue(app.complete(self.project, self.track))

    def test_replacing_stem_validates_alignment_before_mutating(self):
        before = deepcopy(self.track)
        for duration, rate in ((1, 8000), (2, 16000)):
            with self.subTest(duration=duration, rate=rate):
                replacement = self.root / "replacement.wav"
                sf.write(replacement, np.zeros(duration * rate), rate)
                with self.assertRaisesRegex(ValueError, "duration differs"):
                    app.replace_stem(self.project, self.track, replacement)
                self.assertEqual(self.track, before)
        self.project.grid = Grid(offset_seconds=2)
        with self.assertRaisesRegex(ValueError, "downbeat"):
            app.replace_stem(self.project, self.track, self.wav)
        self.assertEqual(self.track, before)

    def test_stale_results_after_edit_settings_asset_or_project_change(self):
        prediction = Prediction(F(0), F(4), (), ())
        for change in (
            lambda: self.track.notes.author(F(0), F(1), 60),
            lambda: setattr(self.track, "model", "pyin"),
            lambda: self.track.training.append({"domain": "onset", "beat": "1", "keep": False}),
            lambda: setattr(self.project, "id", "different"),
        ):
            snapshot = app.token(self.project, self.track)
            change()
            self.assertFalse(app.publish(self.project, snapshot, prediction))

    def test_empty_coverage_is_not_unprocessed_and_survives_reopen(self):
        self.assertFalse(app.complete(self.project, self.track))
        result = Prediction(F(0), F(4), (), ())
        self.assertTrue(app.publish(self.project, app.token(self.project, self.track), result))
        self.assertTrue(app.complete(self.project, self.track))
        save_project(self.project, self.root / "project")
        loaded = load_project(self.root / "project")
        self.assertTrue(app.complete(loaded, loaded.tracks[0]))
        loaded.tracks[0].model = "pyin"
        self.assertFalse(app.complete(loaded, loaded.tracks[0]))

    def test_bounded_coverage_merges_without_false_full_completion(self):
        for a, b in [(F(2), F(3)), (F(0), F(2))]:
            app.publish(self.project, app.token(self.project, self.track), Prediction(a, b, (), ()))
        self.assertFalse(app.complete(self.project, self.track))
        app.publish(self.project, app.token(self.project, self.track), Prediction(F(3), F(4), (), ()))
        self.assertTrue(app.complete(self.project, self.track))

    def test_midi_triplets_meter_velocity_channels_and_restrikes(self):
        self.track.notes.author(F(0), F(1, 3), 60, 76)
        self.track.notes.author(F(1, 3), F(2, 3), 60, 111)
        drum = app.add_stem(self.project, self.wav, "drums")
        drum.notes.author(F(0), F(1, 6), 36, 100)
        other = app.add_stem(self.project, self.wav, "other")
        out = self.root / "song.mid"
        export_midi(self.project, out)
        midi = mido.MidiFile(out)
        meter = next(m for m in midi.tracks[0] if m.type == "time_signature")
        self.assertEqual((meter.numerator, meter.denominator), (6, 8))
        on = [m for track in midi.tracks for m in track if m.type == "note_on"]
        self.assertEqual([m.velocity for m in on], [76, 111, 100])
        self.assertEqual(on[-1].channel, 9)
        self.assertTrue(all(m.channel != 9 for m in on[:-1]), "only drums use GM channel 10")
        drums_only = self.root / "drums.mid"
        export_midi(self.project, drums_only, tracks=[drum], include_chords=False)
        self.assertEqual({m.channel for t in mido.MidiFile(drums_only).tracks for m in t if m.type == "note_on"}, {9})
        self.assertEqual(len(midi.tracks), 4)
        events = [(m.type, m.time) for m in midi.tracks[1] if m.type in ("note_on", "note_off")]
        self.assertEqual(events, [("note_on", 0), ("note_off", 320), ("note_on", 0), ("note_off", 320)])
        self.assertFalse(any(m.type == "pitchwheel" for track in midi.tracks for m in track))
        self.assertFalse(app.complete(self.project, other))

    def test_other_midi_import_export_and_legacy_empty_model_migration(self):
        other = app.add_stem(self.project, self.wav, "other")
        other.notes.author(F(0), F(1), 72, 81)
        path = self.root / "other.mid"
        export_midi(self.project, path, [other], include_chords=False)
        notes = [message for lane in mido.MidiFile(path).tracks for message in lane
                 if message.type == "note_on"]
        self.assertEqual([(n.note, n.velocity, n.channel) for n in notes], [(72, 81, 0)])
        other.notes = NoteStore()
        self.assertEqual(import_notes(path, self.project, other), 1)
        self.assertEqual(other.notes.resolved()[0].pitch, 72)
        folder = self.root / "project"
        save_project(self.project, folder)
        manifest = folder / "project.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        next(t for t in data["tracks"] if t["role"] == "other")["model"] = ""
        manifest.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(load_project(folder).track(other.id).model, "basic_pitch")

    def test_midi_tempo_map_follows_pinned_anchors(self):
        self.project.grid = Grid(anchors=((0.5, F(0)), (2.5, F(4)), (3.5, F(8))))
        out = self.root / "map.mid"
        export_midi(self.project, out)
        midi = mido.MidiFile(out)
        tempos, tick = [], 0
        for m in midi.tracks[0]:
            tick += m.time
            if m.type == "set_tempo":
                tempos.append((tick, round(mido.tempo2bpm(m.tempo), 3)))
        self.assertEqual(tempos, [(0, 120), (4 * midi.ticks_per_beat, 240)])

    def test_starting_midi_is_authoritative_and_honors_tempo_events(self):
        midi = mido.MidiFile()
        lane = mido.MidiTrack()
        lane.extend([
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.Message("note_on", note=60, velocity=91),
            mido.MetaMessage("set_tempo", tempo=1000000, time=480),
            mido.Message("note_off", note=60, time=480),
        ])
        midi.tracks.append(lane)
        path = self.root / "start.mid"
        midi.save(path)
        self.assertEqual(import_notes(path, self.project, self.track), 1)
        self.assertEqual(self.track.notes.resolved()[0].end, F(3))
        positives = {row["beat"] for row in self.track.training if row["keep"]}
        negatives = {row["beat"] for row in self.track.training if not row["keep"]}
        self.assertEqual(positives, {"0", "3"})
        self.assertIn("7/2", negatives)
        self.assertNotIn("1", negatives)
        self.assertTrue(app.complete(self.project, self.track))
        result = Prediction(F(0), F(4), (Note("g", F(0), F(3), 60),), ())
        app.publish(self.project, app.token(self.project, self.track), result)
        self.assertEqual(len(self.track.notes.resolved()), 1)

    def test_delete_different_pitch_onset_extends_preceding_note_bounded(self):
        notes = NoteStore(generated=[
            Note("a", F(0), F(1), 60), Note("b", F(1), F(2), 64),
            Note("c", F(3), F(4), 67),
        ], onsets=[F(0), F(1), F(3)])
        notes.delete_onset(F(1), F(2))
        self.assertEqual([(n.start, n.end, n.pitch) for n in notes.resolved()], [
            (F(0), F(2), 60), (F(3), F(4), 67),
        ])
        self.assertTrue(notes.undo())
        self.assertEqual(len(notes.resolved()), 3)

    def test_transcriber_checks_cancel_before_loading_models(self):
        backend = TrackBackend.create(self.track, self.project)
        with self.assertRaises(Cancelled):
            backend.predict(self.track, F(0), F(4), lambda: True)
        self.assertIsNone(backend.provider)

    def test_mono_adapter_uses_onset_blocks_not_model_note_boundaries(self):
        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0, .5, 1])
            def pitch_changes(self, *args):
                return []
            def block_pitch(self, a, b, *args):
                return [60], b
        backend = TrackBackend.create(self.track, self.project)
        backend.provider = Mono()
        prediction = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertEqual([n.start for n in prediction.notes], [F(0), F(1), F(2)])
        self.assertEqual([n.end for n in prediction.notes], [F(1), F(2), F(4)])

    def test_silent_onset_candidates_are_not_published_as_onsets(self):
        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0, .5, 1])
            def pitch_changes(self, *args):
                return []
            def block_pitch(self, a, b, *args):
                return None if a == .5 else ([60], b)

        backend = TrackBackend.create(self.track, self.project)
        backend.provider = Mono()
        prediction = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertEqual(prediction.onsets, (F(0), F(2)))
        self.track.notes.reject(F(2), F(4), 60)
        prediction = Prediction(prediction.start, prediction.end, prediction.notes,
                                (F(0), F(1), F(2), F(3)))
        self.assertTrue(app.publish(self.project, app.token(self.project, self.track), prediction))
        self.assertEqual(self.track.notes.onsets, [F(0)])

    def test_publication_does_not_add_onset_for_continuing_note_at_window_edge(self):
        self.track.notes.generated = [Note("held", F(0), F(2), 60)]
        self.track.notes.onsets = [F(0)]
        prediction = Prediction(F(2), F(4), (Note("held", F(2), F(4), 60),), (F(2),))
        self.assertTrue(app.publish(self.project, app.token(self.project, self.track), prediction))
        self.assertEqual(self.track.notes.resolved(), [Note("held", F(0), F(4), 60)])
        self.assertEqual(self.track.notes.onsets, [F(0)])

    def test_stable_mono_changes_split_bass_but_deleted_onsets_stay_deleted(self):
        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0])
            def pitch_changes(self, *args):
                return [.5]
            def block_pitch(self, a, b, *args):
                return [60 if a < .5 else 62], b
        backend = TrackBackend.create(self.track, self.project)
        backend.provider = Mono()
        result = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertEqual([n.pitch for n in result.notes], [60, 62])
        app.record_onset(self.track, F(1), False)
        with patch.object(backend, "_candidate_features", return_value=(.1, .1, -10., .5)):
            result = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertNotIn(F(1), result.onsets)

    def test_vocal_held_note_teaches_no_restrikes_without_marker_cleanup(self):
        self.project.grid = Grid(120, 4, 4)
        self.track.role = "vocals"
        self.track.model = "pyin"
        self.track.notes.author(F(0), F(2), 60)
        for i in range(1, 8):
            app.record_onset(self.track, F(i, 4), True)
            self.track.notes.onsets.append(F(i, 4))
        before = deepcopy(self.track)

        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.arange(0, 2, .125)
            def pitch_changes(self, *args):
                return [.25, .5, .75]
            def block_pitch(self, a, b, *args):
                return [60], b

        backend = TrackBackend.create(self.track, self.project)
        backend.provider = Mono()
        def features(beat):
            return (.8, .8, -15., .1) if beat in (F(0), F(2)) else (.01, .01, -15., 0.)
        with patch.object(backend, "_candidate_features", side_effect=features), \
                patch.object(backend, "_velocity", return_value=100):
            result = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertEqual(result.onsets, (F(0), F(2)))
        self.assertEqual([(n.start, n.end) for n in result.notes], [(F(0), F(2)), (F(2), F(4))])
        self.assertEqual(self.track, before, "Inference must not mutate saved edits or labels")

    def test_vocal_note_labels_preserve_repeated_syllables_and_half_grid_releases(self):
        self.project.grid = Grid(120, 4, 4)
        self.track.role = "vocals"
        self.track.model = "pyin"
        self.track.notes.author(F(0), F(7, 8), 60)
        self.track.notes.author(F(1), F(2), 60)
        app.record_onset(self.track, F(1, 2), True)
        app.record_onset(self.track, F(1), False)
        app.record_onset(self.track, F(9, 4), True)
        backend = TrackBackend.create(self.track, self.project)
        labels = backend._onset_labels(self.track)
        self.assertTrue(labels[F(0)])
        self.assertTrue(labels[F(1)], "An authored rearticulation takes precedence")
        self.assertTrue(labels[F(9, 4)], "Markers outside edited notes stay authoritative")
        self.assertFalse(labels[F(1, 2)], "A stale positive inside a held note is rejected")
        self.assertFalse(labels[F(3, 4)])
        self.assertNotIn(F(7, 8), labels, "A release is not automatically a new onset")
        self.assertNotIn(F(2), labels)
        self.track.notes.undo()
        self.assertNotIn(F(5, 4), backend._onset_labels(self.track))
        self.track.notes.redo()
        self.assertFalse(backend._onset_labels(self.track)[F(5, 4)])

    def test_bass_authored_notes_do_not_change_onset_learning(self):
        self.track.notes.author(F(0), F(2), 60)
        app.record_onset(self.track, F(1), True)
        backend = TrackBackend.create(self.track, self.project)
        self.assertEqual(backend._onset_labels(self.track), {F(1): True})

    def test_new_vocal_timing_invalidates_old_coverage_without_changing_bass_identity(self):
        vocal = app.add_stem(self.project, self.wav, "vocals")
        from audio_to_midi import application
        original_dumps = application.json.dumps
        def old_dumps(value, **kwargs):
            return original_dumps(
                {key: item for key, item in value.items() if key != "vocal_boundary_policy"},
                **kwargs,
            )
        with patch.object(application.json, "dumps", side_effect=old_dumps):
            old_vocal = app.identity(self.project, vocal)
            old_bass = app.identity(self.project, self.track)
        vocal.settings["coverage"] = [["0", "4"]]
        vocal.settings["coverage_identity"] = old_vocal
        self.assertFalse(app.complete(self.project, vocal))
        self.assertEqual(app.identity(self.project, self.track), old_bass)

    def test_mono_velocity_follows_cqt_harmonic_energy(self):
        from audio_to_midi import velocity

        self.assertEqual(velocity.velocity(1.0, 1.0), 127)
        self.assertEqual(velocity.velocity(10 ** -1.2, 1.0), 64)  # -12 dB on the GM curve
        self.assertEqual(velocity.velocity(1e-9, 1.0), velocity.MIN_VELOCITY)
        time = np.arange(16000) / 8000
        tone = sum(np.sin(2 * np.pi * 110 * h * time) / h for h in (1, 2, 3))
        level = np.where(time < 1, 1.0, 10 ** (-12 / 20))  # second note 12 dB quieter
        path = self.root / "vocals.wav"
        sf.write(path, (0.4 * level * tone).astype(np.float32), 8000)
        track = app.add_stem(self.project, path, "vocals")

        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0, 1])
            def pitch_changes(self, *args):
                return []
            def block_pitch(self, a, b, *args):
                return [45], b
        backend = TrackBackend.create(track, self.project)
        backend.provider = Mono()
        loud, quiet = backend.predict(track, F(0), F(4), lambda: False).notes
        self.assertGreaterEqual(loud.velocity, 120)
        self.assertAlmostEqual(quiet.velocity, loud.velocity * 10 ** (-12 / 40), delta=6)

    def test_drum_velocity_is_band_rms_per_kit_piece(self):
        from core import adtof_drums
        from core.adtof_drums import DrumHit

        sr = 44100
        time = np.arange(sr * 2) / sr
        audio = np.zeros_like(time)
        rng = np.random.default_rng(0)
        hits = []
        for i, gain_db in enumerate((0, -12, -24, -6)):
            t = 0.5 * i
            seg = (time >= t) & (time < t + 0.15)
            decay = np.exp(-(time[seg] - t) * 30)
            audio[seg] += 10 ** (gain_db / 20) * np.sin(2 * np.pi * 60 * (time[seg] - t)) * decay  # kick
            audio[seg] += 0.2 * np.diff(rng.standard_normal(seg.sum() + 1)) * decay  # same hi-hat on every kick
            hits += [DrumHit(t, 36, 0.9), DrumHit(t, 42, 0.9)]
        path = self.root / "drums.wav"
        sf.write(path, (0.5 * audio).astype(np.float32), sr)
        project = Project.create("Drums", Grid(120, 4, 4))
        track = app.add_stem(project, path, "drums")
        track.settings["license_acknowledged"] = True

        class Fake:
            _act = None
            ready = True
            _defaults = adtof_drums.DEFAULT_THRESHOLDS
            def __init__(self, *args):
                pass
            def prepare(self):
                pass
            def set_activations(self, activations):
                pass
            def hits(self):
                return tuple(hits)
        backend = TrackBackend.create(track, project)
        backend.provider = Fake()
        with patch.object(adtof_drums, "AdtofDrumTranscriber", Fake):
            notes = backend.predict(track, F(0), F(4), lambda: False).notes
        kicks = [n.velocity for n in sorted(notes, key=lambda n: n.start) if n.pitch == 36]
        hats = [n.velocity for n in notes if n.pitch == 42]
        self.assertGreater(kicks[0], kicks[3])
        self.assertGreater(kicks[3], kicks[1])
        self.assertGreater(kicks[1], kicks[2])
        self.assertAlmostEqual(kicks[1] / kicks[0], 10 ** (-12 / 40), delta=0.1)
        self.assertLessEqual(max(hats) - min(hats), 6)  # kick level does not leak into the hi-hat
        self.assertGreaterEqual(min(hats), 110)

    def test_visible_batches_merge_continuation_without_false_restrike(self):
        class Mono(MonoEvidence):
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0])
            def pitch_changes(self, *args):
                return []
            def block_pitch(self, a, b, *args):
                return [60], b
        backend = TrackBackend.create(self.track, self.project)
        backend.provider = Mono()
        for a, b in ((F(0), F(2)), (F(2), F(4))):
            snapshot = app.token(self.project, self.track)
            result = backend.predict(self.track, a, b, lambda: False)
            app.publish(self.project, snapshot, result)
        self.assertEqual([(n.start, n.end) for n in self.track.notes.resolved()], [(F(0), F(4))])

    def test_repeated_author_and_rejection_are_idempotent(self):
        a = self.track.notes.author(F(0), F(1), 60)
        revision = self.track.notes.revision
        b = self.track.notes.author(F(0), F(1), 60)
        self.assertEqual(a.id, b.id)
        self.assertEqual(self.track.notes.revision, revision)
        self.track.notes.reject(F(0), F(1), 60)
        revision = self.track.notes.revision
        self.track.notes.reject(F(0), F(1), 60)
        self.assertEqual(self.track.notes.revision, revision)

    def test_key_override_parsing(self):
        from audio_to_midi.adapters import normalize_key
        self.assertEqual(normalize_key("A minor"), "Am")
        self.assertEqual(normalize_key("Bb major"), "Bb")
        self.assertEqual(normalize_key("Am (C)"), "Am")
        with self.assertRaises(ValueError):
            normalize_key("unknown")

    def test_outputs_cannot_overwrite_original_audio(self):
        original = self.wav.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            export_midi(self.project, self.wav)
        self.assertEqual(self.wav.read_bytes(), original)

    def test_exports_cannot_overwrite_the_timing_source(self):
        from audio_to_midi.domain import ChordSegment
        from audio_to_midi.midi import export_musicxml

        original = self.root / "original.wav"
        original.write_bytes(self.wav.read_bytes())
        self.project.mix_path = str(self.wav)
        self.project.stages["timing"] = {"source": str(original)}
        self.project.chords = [ChordSegment(F(0), F(4), "C")]
        before = original.read_bytes()
        for export in (export_midi, export_musicxml):
            with self.subTest(export=export.__name__):
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    export(self.project, original)
                self.assertEqual(original.read_bytes(), before)

    def test_harmony_audio_changes_invalidate_cache_and_pending_results(self):
        other_path = self.root / "other.wav"
        sf.write(other_path, np.zeros(16000), 8000)
        other = app.add_stem(self.project, other_path, "other")
        before = app.token(self.project, self.track)
        import os
        stat = other_path.stat()
        os.utime(other_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        self.assertNotEqual(before, app.token(self.project, self.track))
        self.assertFalse(app.publish(self.project, before, Prediction(F(0), F(4), (), ())))

    def test_environment_doctor_does_not_load_optional_models(self):
        from audio_to_midi.environment import inspect_environment
        with patch("audio_to_midi.environment.import_module") as imports:
            report = inspect_environment()
        self.assertTrue(report["base_ready"])
        self.assertEqual(len(imports.call_args_list), 9)
        self.assertFalse(any(call.args[0] in ("torchcrepe", "basic_pitch", "demucs") for call in imports.call_args_list))
        import json
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["doctor"]), 0)
        self.assertTrue(json.loads(output.getvalue())["base_ready"])

    def test_cli_exports_individual_role_and_chords_without_other_tracks(self):
        from audio_to_midi.domain import ChordSegment
        self.project.chords = [ChordSegment(F(0), F(1), "E")]
        self.track.notes.author(F(0), F(1), 60)
        self.track.settings["imported_midi"] = "source.mid"
        folder = self.root / "project"
        save_project(self.project, folder)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["export", str(folder), str(self.root / "bass.mid"), "--role", "bass"]), 0)
            self.assertEqual(main(["export", str(folder), str(self.root / "chords.mid"), "--role", "chords"]), 0)
            self.assertEqual(main(["export", str(folder), str(self.root / "chords.musicxml"), "--role", "chords"]), 0)
        for name, expected in (("bass", [60]), ("chords", [40, 64, 68, 71])):
            midi = mido.MidiFile(self.root / (name + ".mid"))
            pitches = [msg.note for lane in midi.tracks for msg in lane if msg.type == "note_on"]
            self.assertEqual(sorted(pitches), expected)
        sheet = (self.root / "chords.musicxml").read_text(encoding="utf-8")
        self.assertIn("<root-step>E</root-step>", sheet)
        self.assertIn("<kind text=\"\">major</kind>", sheet)

    def test_basic_pitch_explicitly_uses_onnx_even_with_other_backends_installed(self):
        import sys
        from types import ModuleType, SimpleNamespace
        from core import poly_pitch

        package = ModuleType("basic_pitch")
        package.FilenameSuffix = SimpleNamespace(onnx="onnx")
        package.build_icassp_2022_model_path = lambda suffix: self.root / (suffix + ".model")
        inference = ModuleType("basic_pitch.inference")
        loaded = []
        inference.Model = lambda path: loaded.append(path) or object()
        inference.predict = lambda *args, **kwargs: (None, None, [(0, .5, 60, .8, [])])
        with patch.dict(sys.modules, {"basic_pitch": package, "basic_pitch.inference": inference}):
            with patch.object(poly_pitch, "_BASIC_PITCH_MODEL", None):
                notes = poly_pitch.transcribe_notes(np.ones(22050, dtype=np.float32), 22050, "piano", "basic_pitch")
        self.assertEqual(loaded, [self.root / "onnx.model"])
        self.assertEqual(notes, [(0., .5, 60, .8, .8)])

    def test_piano_hr_confidence_uses_frames_not_key_velocity(self):
        import sys
        from types import ModuleType, SimpleNamespace
        from core import poly_pitch

        package = ModuleType("piano_transcription_inference")
        package.PianoTranscription = lambda **kwargs: model
        package.sample_rate = 16000
        package.config = SimpleNamespace(frames_per_second=100, begin_note=21)
        frames = np.zeros((100, 88))
        frames[:50, 60 - 21] = .99
        frames[50:, 64 - 21] = .3
        output = {
            "output_dict": {"frame_output": frames},
            "est_note_events": [
                {"onset_time": 0, "offset_time": .5, "midi_note": 60, "velocity": 20},
                {"onset_time": .5, "offset_time": 1, "midi_note": 64, "velocity": 120},
            ],
        }
        model = SimpleNamespace(transcribe=lambda *args: output)
        with patch.dict(sys.modules, {"piano_transcription_inference": package}), \
                patch.object(poly_pitch, "_PIANO_HR_MODEL", model):
            events = poly_pitch.transcribe_notes(np.ones(16000), 16000, "piano", "piano_hr")
        self.assertAlmostEqual(events[0][4], .99)
        self.assertAlmostEqual(events[1][4], .3)
        self.assertLess(events[0][3], events[1][3])

    def test_hidden_predictions_retain_onsets_and_export_uses_filter(self):
        from audio_to_midi.midi import export_musicxml
        from xml.etree import ElementTree as ET
        self.track.notes.detection_level = 0
        result = Prediction(F(0), F(4), (
            Note("strong", F(0), F(2), 60, confidence=.995),
            Note("weak", F(2), F(4), 64, confidence=.1),
        ), (F(0), F(2)))
        self.assertTrue(app.publish(self.project, app.token(self.project, self.track), result))
        self.assertEqual(self.track.notes.resolved(), [])
        self.assertEqual(self.track.notes.onsets, [F(0), F(2)])
        snapshot = app.token(self.project, self.track)
        self.track.notes.detection_level = 1
        self.assertEqual(app.token(self.project, self.track), snapshot)
        self.assertTrue(app.complete(self.project, self.track))
        path = self.root / "filtered.mid"
        export_midi(self.project, path)
        import mido
        self.assertEqual([msg.note for msg in mido.MidiFile(path)
                          if msg.type == "note_on" and msg.velocity], [60])
        xml_path = self.root / "filtered.musicxml"
        export_musicxml(self.project, xml_path)
        self.assertEqual({pitch.text for pitch in ET.parse(xml_path).findall(".//pitch/step")}, {"C"})

    def test_cached_polyphony_carries_voice_and_restrike_splits(self):
        from core.poly_pitch import BlockNote
        class Poly:
            def prepare(self, *args, **kwargs):
                return True
            def onset_times(self, *args):
                return np.array([0, .5, 1])
            def block_notes(self, a, b, *args):
                return [BlockNote(60, b, .8, a == .5, .9)]
        track = app.add_stem(self.project, self.wav, "piano")
        track.model = "piano_hr"
        backend = TrackBackend.create(track, self.project)
        backend.provider = Poly()
        result = backend.predict(track, F(0), F(4), lambda: False)
        self.assertEqual([(n.start, n.end) for n in result.notes], [(F(0), F(2)), (F(2), F(4))])
        self.assertEqual([n.confidence for n in result.notes], [.9, .9])

    def test_profile_import_reuses_compatible_legacy_rows_and_reports_extras(self):
        import json
        path = self.root / "profile.json"
        path.write_text(json.dumps({"cand_X": [[.1, .2, -20, .3]], "cand_y": [1], "fp": []}))
        self.assertIn("fp", app.import_profile(self.track, path))
        self.assertIn("onset_profile", self.track.settings)

    def test_cli_create_import_export_info_and_refuse_incomplete(self):
        folder = self.root / "cli"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["create", str(folder), "--bpm", "120", "--meter", "12/8"]), 0)
            self.assertEqual(main(["add-stem", str(folder), "bass", str(self.wav)]), 0)
            self.assertEqual(main(["info", str(folder)]), 0)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["export", str(folder), str(self.root / "bad.mid")])
            self.assertEqual(error.exception.code, 1)
            self.assertEqual(main(["export", str(folder), str(self.root / "partial.mid"), "--allow-partial"]), 0)
        self.assertTrue((self.root / "partial.mid").exists())

    def test_shared_legacy_features_retain_expected_units(self):
        from core import onset_features
        times = np.arange(0, 1, .1)
        envelope = np.array([0, 0, 0, 0, .1, .5, .2, .1, 0, 0])
        self.assertAlmostEqual(onset_features.transient_intensity(times, envelope, .3, .7), .45)
        self.assertAlmostEqual(onset_features.rms_db(np.ones(100), 100, 0, 1), 0, places=8)
        magnitude = np.ones((83, 10))
        value = onset_features.percussive_spike(times, magnitude, .5, .4)
        self.assertTrue(0 <= value <= 1)
        self.assertAlmostEqual(value, onset_features.percussive_spike(times, magnitude * 100, .5, .4))

    def test_real_pyin_synthetic_tone_end_to_end(self):
        samples = np.arange(16000) / 8000
        audio = .4 * np.sin(2 * np.pi * 440 * samples)
        audio[:400] *= np.linspace(0, 1, 400)
        audio[-400:] *= np.linspace(1, 0, 400)
        sf.write(self.wav, audio, 8000)
        vocals = app.add_stem(self.project, self.wav, "vocals")
        snapshot = app.token(self.project, vocals)
        prediction = app.TranscriptionService().predict(self.project, vocals, F(0), F(4))
        self.assertTrue(prediction.notes)
        self.assertTrue(all(n.pitch == 69 for n in prediction.notes))
        self.assertTrue(app.publish(self.project, snapshot, prediction))
        save_project(self.project, self.root / "tone-project")
        loaded = load_project(self.root / "tone-project")
        output = self.root / "tone.mid"
        export_midi(loaded, output, [loaded.track(vocals.id)], include_chords=False)
        parsed = mido.MidiFile(output)
        self.assertTrue(any(m.type == "note_on" and m.note == 69 for lane in parsed.tracks for m in lane))


if __name__ == "__main__":
    unittest.main()
