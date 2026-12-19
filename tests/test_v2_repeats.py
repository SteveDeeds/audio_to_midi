from fractions import Fraction as F
import unittest

import numpy as np

from audio_to_midi.domain import Note, NoteStore, Track
from audio_to_midi.repeats import suggest
from audio_to_midi.timebase import Grid


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(120)
        self.track = Track("bass", "bass", "", 8., 8000, "precision_pitch")
        self.track.notes.authored = [
            Note("first", F(0), F(1), 28, source="authored"),
            Note("missing", F(2), F(3), 26, velocity=82, source="authored"),
        ]
        self.features = {k: np.tile(np.eye(16), (4, 1)) for k in ("cqt", "mel")}
        self.rms = np.ones(64)

    def suggestions(self):
        return suggest(self.track, self.grid, self.features, self.rms, 1, F(8), F(12))

    def test_transfers_only_missing_authored_notes_at_exact_relative_beats(self):
        self.track.notes.generated = [Note("already", F(8), F(9), 28)]
        before = self.track.notes._snapshot()
        result = self.suggestions()
        self.assertEqual([(s.source_bar, s.target_bar, s.start, s.end, s.source_note.pitch)
                          for s in result], [(1, 3, F(10), F(11), 26)])
        self.assertEqual(result[0].source_note.velocity, 82)
        self.assertEqual(self.track.notes._snapshot(), before)

    def test_target_user_edits_and_rejections_protect_the_whole_bar(self):
        self.track.notes.author(F(9), F(10), 40)
        self.assertEqual(self.suggestions(), [])
        self.track.notes.authored = self.track.notes.authored[:2]
        self.track.notes.reject(F(9), F(10), None)
        self.assertEqual(self.suggestions(), [])

    def test_silence_and_changed_pitch_order_are_not_repeats(self):
        self.rms[32:48] = 0
        self.assertEqual(self.suggestions(), [])
        self.rms[:] = 1
        self.features["cqt"][32:48] = self.features["cqt"][32:48][::-1]
        self.assertEqual(self.suggestions(), [])

    def test_target_onset_feedback_is_not_overwritten(self):
        self.track.training = [dict(domain="onset", beat="9", keep=False)]
        self.assertEqual(self.suggestions(), [])

    def test_local_note_check_rejects_variation_despite_high_bar_similarity(self):
        self.track.notes.authored = [Note("short", F(2), F(9, 4), 26, source="authored")]
        self.features["mel"][40] = 0
        self.features["mel"][40, 8] = .85
        self.features["mel"][40, 9] = np.sqrt(1 - .85 ** 2)
        self.assertEqual(self.suggestions(), [])

    def test_conflicting_corrected_donors_do_not_choose_an_arbitrary_pitch(self):
        self.track.notes.authored.append(Note("conflict", F(14), F(15), 30, source="authored"))
        result = self.suggestions()
        self.assertEqual([s.source_note.pitch for s in result], [28])

    def test_matching_donors_are_deduplicated(self):
        self.track.notes.authored.append(Note("agree", F(14), F(15), 26, source="authored"))
        self.assertEqual([s.source_note.pitch for s in self.suggestions()], [28, 26])

    def test_no_cascading_or_clipping_boundary_notes(self):
        self.track.notes.authored = [
            Note("repeat", F(2), F(3), 26, source="repeat:5:original"),
            Note("tie", F(3), F(5), 28, source="authored"),
            Note("triplet", F(1, 3), F(2, 3), 40, source="authored"),
        ]
        self.assertEqual(self.suggestions(), [])

    def test_untouched_target_generated_voice_is_not_overlapped(self):
        self.track.notes.generated = [Note("voice", F(10), F(11), 40)]
        self.assertEqual([s.source_note.pitch for s in self.suggestions()], [28])

    def test_incomplete_window_and_offset_bar_numbering(self):
        self.assertEqual(suggest(self.track, self.grid, self.features, self.rms,
                                 1, F(9), F(12)), [])
        self.track.notes.authored = [Note("later", F(4), F(5), 28, source="authored")]
        result = suggest(self.track, self.grid, self.features, self.rms, 2, F(12), F(16))
        self.assertEqual([(s.source_bar, s.target_bar, s.start) for s in result], [(2, 4, F(12))])

    def test_accepted_provenance_is_resolved_and_undoable(self):
        store = NoteStore()
        store.author(F(10), F(11), 26, source="repeat:1:missing")
        self.assertEqual(store.resolved()[0].source, "repeat:1:missing")
        self.assertTrue(store.undo())
        self.assertEqual(store.resolved(), [])
        self.assertTrue(store.redo())
        self.assertEqual(store.resolved()[0].source, "repeat:1:missing")
