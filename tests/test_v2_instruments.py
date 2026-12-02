from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audio_to_midi.application import add_stem
from audio_to_midi.domain import Note, Project, SUPPORTED_ROLES
from audio_to_midi.instruments import _publish, eligibility, extract_instrument
from audio_to_midi.pipeline import Cancelled, PreparationError
from audio_to_midi.storage import load_project, save_project
from audio_to_midi.timebase import Grid


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.media = self.root / "media"
        self.media.mkdir()
        self.wav = self.media / "bass.wav"
        sf.write(self.wav, np.zeros(8000), 8000)
        self.project = Project.create("Sampling", Grid(120))
        self.track = add_stem(self.project, self.wav, "bass")
        self.track.notes.generated = [
            Note("hidden", F(0), F(1), 28, confidence=.1),
            Note("visible", F(1), F(2), 30, confidence=.9),
        ]
        self.track.notes.detection_level = 50
        self.track.notes.author(F(3), F(4), 31)

    def fake_worker(self, argv, **kwargs):
        snapshot = load_project(Path(argv[-3]))
        self.assertEqual(snapshot.grid, self.project.grid)
        self.assertEqual(snapshot.tracks[0].notes.resolved(), self.track.notes.resolved())
        self.assertIsNone(snapshot.mix_path)
        self.assertEqual(len(snapshot.tracks), 1)
        out = Path(argv[-2])
        package = out / "Instrument"
        package.mkdir(parents=True)
        (package / "Bass.dspreset").write_text("<DecentSampler/>", encoding="utf-8")
        (out / "Bass-Instrument.zip").write_bytes(b"validated-by-worker")
        (out / "timings.json").write_text(json.dumps({
            "samples": 15, "cache_hits": 3, "training_notes": 117, "excluded_notes": 2,
        }), encoding="utf-8")

    def test_export_snapshots_unsaved_resolved_notes_and_publishes_new_folder(self):
        saved = self.root / "project"
        save_project(self.project, saved)
        before = (saved / "project.json").read_bytes()
        self.project.grid = Grid(93, offset_seconds=.3)
        self.track.notes.author(F(5), F(6), 33)
        original = deepcopy(self.project)
        with patch("audio_to_midi.instruments._run_process", side_effect=self.fake_worker):
            result = extract_instrument(self.project, self.track.id, self.root / "export", project_folder=saved)
        self.assertTrue(result.preset.is_file())
        self.assertEqual(result.cache_hits, 3)
        self.assertEqual(result.samples, 15)
        self.assertEqual(result.training_notes, 117)
        self.assertEqual(result.excluded_notes, 2)
        self.assertEqual(self.project, original)
        self.assertEqual((saved / "project.json").read_bytes(), before)
        self.assertFalse(list(self.root.glob(".instrument-*")))

    def test_failure_or_cancellation_never_publishes_partial_output(self):
        for error in (PreparationError("worker failed"), Cancelled("stopped")):
            with self.subTest(error=error), patch(
                "audio_to_midi.instruments._run_process", side_effect=error,
            ):
                with self.assertRaises(type(error)):
                    extract_instrument(self.project, self.track.id, self.root / "export")
            self.assertFalse((self.root / "export").exists())
            self.assertFalse(list(self.root.glob(".instrument-*")))

    def test_existing_source_and_low_disk_destinations_are_rejected_before_worker(self):
        with patch("audio_to_midi.instruments._run_process") as worker:
            for out in (self.media / "instrument", self.media):
                with self.assertRaises(ValueError):
                    extract_instrument(self.project, self.track.id, out)
            with patch("audio_to_midi.instruments.shutil.disk_usage", return_value=SimpleNamespace(free=100)):
                with self.assertRaisesRegex(OSError, "1 GiB"):
                    extract_instrument(self.project, self.track.id, self.root / "export")
            worker.assert_not_called()

    def test_all_stem_roles_are_eligible_but_filtered_empty_notes_are_not(self):
        for role in SUPPORTED_ROLES:
            self.track.role = role
            self.assertEqual(eligibility(self.track), "", role)
        self.track.role = "bass"
        self.track.notes.authored.clear()
        self.track.notes.generated.clear()
        self.assertIn("resolved", eligibility(self.track))

    def test_publication_retries_only_windows_locks_and_remains_cancellable(self):
        lock = PermissionError("temporarily locked")
        lock.winerror = 32
        messages = []
        with patch.object(Path, "rename", side_effect=[lock, None]) as rename, patch(
            "audio_to_midi.instruments.sleep",
        ):
            _publish(self.root / "staging", self.root / "output", None, messages.append)
        self.assertEqual(rename.call_count, 2)
        self.assertIn("retrying", messages[0])
        with patch.object(Path, "rename", side_effect=lock), patch(
            "audio_to_midi.instruments.sleep",
        ):
            cancelled = iter((False, True))
            with self.assertRaises(Cancelled):
                _publish(self.root / "staging", self.root / "output", lambda: next(cancelled), None)
        with patch.object(Path, "rename", side_effect=PermissionError("not a sharing error")) as rename:
            with self.assertRaises(PermissionError):
                _publish(self.root / "staging", self.root / "output", None, None)
            self.assertEqual(rename.call_count, 1)

    def full_stem(self, role):
        self.track.role, self.track.model = role, ""
        self.track.notes.generated.clear()
        self.track.notes.authored = [
            Note(f"n-{i}", F(i * 2), F(i * 2) + F(3, 5), 64 if i < 8 else 64 + i)
            for i in range(11)
        ]
        audio = np.zeros(12 * 24000, dtype=np.float32)
        for note in self.track.notes.authored:
            first = round(float(note.start) / 2 * 24000)
            count = round(.3 * 24000)
            time = np.arange(count) / 24000
            audio[first:first + count] = .05 * np.sin(2 * np.pi * 440 * 2 ** ((note.pitch - 69) / 12) * time)
        return audio

    def test_full_stem_training_keeps_all_notes_without_pitch_example_or_bar_caps(self):
        from audio_to_midi.instrument_worker import train_full_stem
        audio = self.full_stem("other")
        def extension(source, **kwargs):
            return np.pad(source["wave"], (0, 24000)), {}
        with patch("audio_to_midi.instrument_worker.texture_wave", side_effect=extension):
            donors, fitted, canonical, audit, training = train_full_stem(self.project, self.track, audio, 24000)
        self.assertEqual(audit["identified_notes"], 11)
        self.assertEqual(audit["training_notes"], 11)
        self.assertEqual(audit["excluded_notes"], 0)
        self.assertEqual({row["note_id"] for row in audit["notes"]}, {f"n-{i}" for i in range(11)})
        coords, _, _, weights, ids, synthetic = training
        self.assertEqual(len(np.unique(ids)), 11)
        self.assertIn(74, coords[:, 1])
        self.assertLess(len(donors), audit["training_notes"])
        for trajectory in np.unique(ids):
            selected = ids == trajectory
            self.assertAlmostEqual(weights[selected & synthetic].sum() / weights[selected].sum(), .2)

    def test_vocal_and_overlapping_note_bodies_are_retained_with_warnings(self):
        from audio_to_midi.instrument_worker import prepare_note
        audio = self.full_stem("vocals")
        a, b = Note("a", F(0), F(3, 5), 64), Note("b", F(0), F(3, 5), 67)
        rows = [(0., .3, a), (0., .3, b)]
        source, audit = prepare_note(a, 0, rows, audio, "vocals")
        self.assertGreater(source["weight"], 0)
        self.assertTrue(any("Overlapping" in warning for warning in audit["warnings"]))

    def test_unusable_notes_are_accounted_for_instead_of_silently_omitted(self):
        from audio_to_midi.instrument_worker import train_full_stem
        audio = self.full_stem("vocals")
        self.track.notes.authored.append(Note("silent", F(22), F(23), 68))
        with patch("audio_to_midi.instrument_worker.texture_wave",
                   side_effect=lambda source, **kwargs: (np.pad(source["wave"], (0, 24000)), {})):
            _, _, _, audit, _ = train_full_stem(self.project, self.track, audio, 24000)
        self.assertEqual(audit["identified_notes"], 12)
        self.assertEqual(audit["training_notes"], 11)
        self.assertEqual(audit["excluded_notes"], 1)
        excluded = [row for row in audit["notes"] if row["status"] == "excluded"]
        self.assertEqual(excluded[0]["note_id"], "silent")
        self.assertIn("audio", excluded[0]["reason"])

    def test_all_observations_affect_bounded_tensor_and_drums_do_not_mix_keys(self):
        from audio_to_midi.instrument_tensor import fit_tensor, predict_tensor
        coords = np.tile([0., 64., .1], (129, 1))
        logs = np.zeros((129, 2))
        logs[-1] = 129
        model = fit_tensor(coords, logs, np.ones_like(logs, dtype=bool), np.ones(129))
        prediction, _ = predict_tensor(model, np.array([[0., 64., .1]]))
        np.testing.assert_allclose(prediction, 1.)
        coords = np.array([[0., 36., .1], [0., 38., .1]])
        model = fit_tensor(coords, np.array([[1.], [6.]]), np.ones((2, 1), dtype=bool),
                           np.ones(2), categorical_pitch=True)
        prediction, _ = predict_tensor(model, coords)
        np.testing.assert_allclose(prediction[:, 0], [1., 6.])

    def test_drum_render_and_cache_are_gm_one_shots_without_sustain_loops(self):
        import xml.etree.ElementTree as ET
        from audio_to_midi.instrument_worker import render_drum, train_full_stem
        from audio_to_midi.sampler.presets import cached_render, save_render, write_preset
        self.track.role, self.track.model = "drums", ""
        self.track.notes.generated.clear()
        self.track.notes.authored = [Note("kick", F(0), F(1, 10), 36)]
        time = np.arange(24000) / 24000
        audio = (.2 * np.sin(2 * np.pi * 65 * time) * np.exp(-time * 20)).astype(np.float32)
        donors, fitted, canonical, audit, training = train_full_stem(self.project, self.track, audio, 24000)
        self.assertEqual(audit["training_notes"], 1)
        self.assertFalse(training[-1].any())
        record = render_drum(36, 80, (60, 99), donors, fitted, canonical)
        self.assertIsNone(record["loop"])
        self.assertTrue(np.isfinite(record["wave"]).all())
        cache = self.root / "drum.npz"
        save_render(cache, "drum", record)
        self.assertIsNone(cached_render(cache, "drum")["loop_object"])
        record["file"] = "Samples/kick.wav"
        preset = self.root / "Drums.dspreset"
        write_preset(preset, [record])
        group = ET.parse(preset).find(".//group")
        self.assertEqual(group.attrib["ampEnvEnabled"], "false")
        self.assertEqual(group.attrib["pitchKeyTrack"], "0")
        sample = group.find("sample")
        self.assertEqual(sample.attrib["loopEnabled"], "false")
        self.assertEqual(sample.attrib["loNote"], "36")
        self.assertNotIn("loopStart", sample.attrib)

    def test_crossfaded_preset_has_no_mapping_holes_gain_bumps_or_drum_key_bleed(self):
        import xml.etree.ElementTree as ET
        from audio_to_midi.sampler.presets import VELOCITIES, write_preset, zones
        for role, roots, low, high in (("bass", (16, 28, 40, 52), 12, 59),
                                       ("drums", (36, 38, 42), 36, 42),
                                       ("vocals", (64,), 60, 71)):
            key_zones = [(p, p) for p in roots] if role == "drums" else zones(roots, low, high)
            records = [
                {"pitch": pitch, "name": str(pitch), "velocity": velocity,
                 "key_zone": key_zone, "velocity_zone": velocity_zone,
                 "release_seconds": .15, "file": f"Samples/{pitch}-{velocity}.wav",
                 "loop": None if role == "drums" else {"start": 90000, "end": 175000}}
                for pitch, key_zone in zip(roots, key_zones)
                for velocity, velocity_zone in zip(VELOCITIES, zones(VELOCITIES, 1, 127))
            ]
            preset = self.root / f"{role}.dspreset"
            write_preset(preset, records, volume=1., crossfade=True)
            tree = ET.parse(preset)
            groups = tree.findall("./groups/group")
            modulator = tree.find("./modulators/midiVelocity")
            self.assertEqual(modulator.get("scope"), "voice")
            tables = {}
            for binding in modulator:
                self.assertEqual(binding.get("modBehavior"), "multiply")
                tables[int(binding.get("groupIndex"))] = np.array([
                    [float(value) for value in pair.split(",")]
                    for pair in binding.get("translationTable").split(";")
                ])
            for pitch in range(low, high + 1):
                for velocity in range(1, 128):
                    with self.subTest(role=role, pitch=pitch, velocity=velocity):
                        contributions = []
                        for index, group in enumerate(groups):
                            self.assertEqual(group.get("ampVelTrack"), "0")
                            table = tables[index]
                            velocity_gain = np.interp(velocity / 127, table[:, 0], table[:, 1])
                            for sample in group:
                                if (int(sample.get("loNote")) <= pitch <= int(sample.get("hiNote"))
                                        and int(sample.get("loVel")) <= velocity <= int(sample.get("hiVel"))):
                                    gain = velocity_gain * float(sample.get("volume", "1"))
                                    if gain > 1e-9:
                                        contributions.append((int(sample.get("rootNote")), gain))
                        expected = 0. if role == "drums" and pitch not in roots else 1.
                        self.assertAlmostEqual(sum(g for _, g in contributions), expected, places=9)
                        self.assertLessEqual(len(contributions), 2 if role == "drums" else 4)
                        if role == "drums":
                            self.assertTrue(all(root == pitch for root, _ in contributions))
                        if role == "bass" and pitch == 22 and velocity == 60:
                            self.assertEqual(len(contributions), 4)
                            np.testing.assert_allclose([g for _, g in contributions], .25, atol=1e-9)
