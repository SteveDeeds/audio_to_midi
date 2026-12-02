from dataclasses import asdict, replace
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

from audio_to_midi import application as app
from audio_to_midi.adapters import TrackBackend
from audio_to_midi.domain import Note, Project
from audio_to_midi.drum_lanes import DEFAULT_LANES, DrumLane, lanes_for, read_lanes, set_lanes
from audio_to_midi.midi import export_midi, export_musicxml
from audio_to_midi.storage import load_project, save_project
from audio_to_midi.timebase import Grid
from core.adtof_drums import AdtofDrumTranscriber


class DrumLaneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wav = self.root / "drums.wav"
        sf.write(self.wav, np.zeros(32000), 16000)
        self.project = Project.create("Drums", Grid())
        self.track = app.add_stem(self.project, self.wav, "drums")
        self.track.model = "adtof"
        self.track.settings["license_acknowledged"] = True

    def test_five_starters_discover_exact_pitches_without_coarse_collapse(self):
        self.assertEqual(lanes_for(self.track), list(DEFAULT_LANES))
        self.track.notes.generated = [Note(str(pitch), F(0), F(1, 4), pitch) for pitch in (42, 46, 43, 50, 62)]
        lanes = lanes_for(self.track)
        self.assertEqual(len(lanes), 9)
        self.assertEqual(len({lane.pitch for lane in lanes}), len(lanes))
        self.assertTrue({43, 46, 50, 62} <= {lane.pitch for lane in lanes})
        self.assertNotIn("drum_lanes", self.track.settings)

    def test_add_and_remap_survive_reload_and_actual_midi_and_musicxml_exports(self):
        self.track.notes.generated = [Note("tom", F(0), F(1, 4), 47)]
        lanes = [replace(lane, pitch=80) if lane.id == "tom" else lane for lane in lanes_for(self.track)]
        lanes.append(DrumLane("low-tom", "Low tom", 43, 2, 43))
        set_lanes(self.track, lanes)
        self.track.notes.author(F(1), F(5, 4), 43)
        app.record_drum(self.track, self.project, F(1), F(5, 4), 43, True)
        path = self.root / "project"
        save_project(self.project, path)
        restored = load_project(path)
        track = restored.track(self.track.id)
        self.assertEqual(lanes_for(track), lanes)
        self.assertEqual({note.pitch for note in track.notes.resolved()}, {43, 80})
        midi = self.root / "drums.mid"
        export_midi(restored, midi, tracks=[track], include_chords=False)
        notes = [msg for part in mido.MidiFile(midi).tracks for msg in part if msg.type == "note_on" and msg.velocity]
        self.assertEqual({msg.note for msg in notes}, {43, 80})
        self.assertEqual({msg.channel for msg in notes}, {9})
        xml = self.root / "drums.musicxml"
        export_musicxml(restored, xml, tracks=[track], include_chords=False)
        self.assertIn("<midi-unpitched>81</midi-unpitched>", xml.read_text(encoding="utf-8"))

    def test_invalid_assignments_fail_before_notes_are_changed(self):
        self.track.notes.generated = [Note("tom", F(0), F(1, 4), 47)]
        before = list(self.track.notes.generated)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            set_lanes(self.track, [replace(lane, pitch=38) if lane.id == "tom" else lane for lane in DEFAULT_LANES])
        self.assertEqual(self.track.notes.generated, before)
        with self.assertRaisesRegex(ValueError, "acoustic identity"):
            set_lanes(self.track, [replace(lane, family=4) if lane.id == "tom" else lane for lane in DEFAULT_LANES])
        malformed = [asdict(lane) for lane in DEFAULT_LANES]
        malformed[0]["pitch"] = True
        with self.assertRaisesRegex(ValueError, "MIDI notes"):
            read_lanes(malformed)

    def test_native_future_proposals_and_negative_feedback_use_stable_learning_family(self):
        set_lanes(self.track, [replace(lane, pitch=80) if lane.id == "tom" else lane for lane in DEFAULT_LANES])
        self.track.notes.reject(F(0), F(1, 4), 80)
        app.record_drum(self.track, self.project, F(0), F(1, 4), 80, False)
        frames = np.zeros((200, 5), dtype=np.float32)
        frames[[0, 100], 2] = .8
        backend = TrackBackend.create(self.track, self.project)
        backend.provider = AdtofDrumTranscriber(str(self.wav))
        backend.provider.set_activations(frames)
        with patch("core.adtof_drums.compute_activations", side_effect=AssertionError("Must reuse evidence")):
            prediction = backend.predict(self.track, F(0), F(4), lambda: False)
        self.assertTrue(prediction.notes)
        self.assertEqual({note.pitch for note in prediction.notes}, {80})
        self.assertEqual({cls for _, cls in backend.provider._feedback}, {2})
