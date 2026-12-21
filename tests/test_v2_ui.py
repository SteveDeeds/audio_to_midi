from fractions import Fraction as F
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QMessageBox

from audio_to_midi.adapters import Prediction
from audio_to_midi.application import add_stem, publish, token
from audio_to_midi.domain import Note
from audio_to_midi.feedback import FeedbackError, FeedbackJournal
from audio_to_midi.ui import ProjectWindow


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wav = self.root / "bass.wav"
        sf.write(self.wav, np.zeros(16000), 8000)
        from PySide6.QtCore import QSettings

        settings = patch("audio_to_midi.ui.QSettings", lambda *_: QSettings(
            str(self.root / "settings.ini"), QSettings.Format.IniFormat))
        settings.start()
        self.addCleanup(settings.stop)
        journal = patch("audio_to_midi.ui.FeedbackJournal", lambda: FeedbackJournal(self.root / "feedback"))
        journal.start()
        self.addCleanup(journal.stop)
        self.window = ProjectWindow()
        self.window.auto.setChecked(False)
        self.track = add_stem(self.window.project, self.wav, "bass")
        self.track.settings["license_acknowledged"] = True
        self.track.settings["madmom_license_acknowledged"] = True
        self.window.project.key = "C"
        self.window._sync_tracks()
        self.addCleanup(self.dispose)

    def dispose(self):
        self.window._cancel()
        if self.window.job:
            self.window.job.wait(10000)
            self.app.processEvents()
        timeout = time.monotonic() + 10
        while self.window._reference_jobs and time.monotonic() < timeout:
            self.app.processEvents()
            time.sleep(.005)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def wait_idle(self):
        timeout = time.monotonic() + 10
        while self.window.job and time.monotonic() < timeout:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNone(self.window.job)

    def wait_cqt(self):
        """The piano-roll spectrum appears once the whole-song level is measured in the background."""
        timeout = time.monotonic() + 10
        while self.window.timeline.cqt is None and time.monotonic() < timeout:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNotNone(self.window.timeline.cqt)

    def vocal_words(self):
        return dict(model="small.en", mode="automatic_recognition", audio_sha256="a" * 64,
                    words=[dict(word="hello", start=.1, end=.5)])

    def make_vocal(self):
        self.track.role, self.track.model = "vocals", "madmom_cnn_fcpe"
        self.track.notes.generated = [Note("voice", F(0), F(2), 60)]
        self.window._sync_tracks()

    def test_model_and_vocal_tuning_controls_are_removed_but_confidence_remains(self):
        self.make_vocal()
        for name in ("models", "model_source", "vocal_controls", "vocal_panel"):
            self.assertFalse(hasattr(self.window, name))
        self.assertFalse(self.window.confidence_panel.isHidden())
        self.assertEqual(self.window.confidence_slider.value(), 100)
        self.assertTrue(self.window.actions["detect_words"].isEnabled())
        self.assertTrue(self.window.actions["import_words"].isEnabled())

    def test_instrument_action_eligibility_and_current_note_snapshot(self):
        self.assertFalse(self.window.actions["extract_instrument"].isEnabled())
        self.track.notes.author(F(0), F(2), 28)
        self.window._refresh()
        self.assertTrue(self.window.actions["extract_instrument"].isEnabled())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch(
            "audio_to_midi.ui.QFileDialog.getExistingDirectory", return_value=str(self.root),
        ), patch.object(self.window, "_run") as run, patch(
            "audio_to_midi.ui.extract_instrument", return_value="result",
        ) as extract:
            self.window._extract_instrument()
            self.track.notes.author(F(3), F(4), 30)
            operation = run.call_args.args[0]
            self.assertEqual(operation(lambda: False, lambda _: None), "result")
            snapshot = extract.call_args.args[0]
            self.assertEqual(len(snapshot.track(self.track.id).notes.resolved()), 1)
            self.assertEqual(run.call_args.args[2], "instrument")
            self.assertTrue(run.call_args.kwargs["reports"])
        self.make_vocal()
        self.assertTrue(self.window.actions["extract_instrument"].isEnabled())

    def test_repeat_analysis_uses_snapshot_and_visible_window(self):
        self.track.notes.author(F(0), F(1), 28)
        self.window._refresh()
        self.assertTrue(self.window.actions["repeat_notes"].isEnabled())
        with patch.object(self.window, "_run") as run, patch(
            "audio_to_midi.ui.analyze_repeats", return_value=[]
        ) as analyze:
            self.window._suggest_repeat_notes()
            self.track.notes.author(F(1), F(2), 40)
            self.assertEqual(run.call_args.args[0](lambda: False), [])
            snapshot = analyze.call_args.args[0]
            self.assertEqual(len(snapshot.notes.authored), 1)
            self.assertEqual(analyze.call_args.args[2:4],
                             (self.window.timeline.start, self.window.timeline.end))
            self.assertEqual(run.call_args.kwargs["kind"], "repeats")

    def test_repeat_preview_checkboxes_choose_notes_without_editing(self):
        from audio_to_midi.dialogs import RepeatSuggestionsDialog
        from audio_to_midi.repeats import RepeatSuggestion

        note = Note("donor", F(0), F(1), 28, source="authored")
        suggestions = [RepeatSuggestion(1, 2, note, F(4), F(5), .99),
                       RepeatSuggestion(1, 3, note, F(8), F(9), .99)]
        dialog = RepeatSuggestionsDialog(self.window, suggestions)
        self.assertEqual(dialog.selected(), suggestions)
        dialog.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(dialog.selected(), suggestions[1:])
        self.assertEqual(self.track.notes.authored, [])
        dialog.close()

    def test_repeat_acceptance_is_one_undoable_edit_with_saved_provenance(self):
        from audio_to_midi.repeats import RepeatSuggestion

        self.track.notes.author(F(0), F(1), 28)
        suggestion = RepeatSuggestion(1, 2, self.track.notes.authored[0], F(4), F(5), .99)
        current = token(self.window.project, self.track)
        with patch("audio_to_midi.ui.RepeatSuggestionsDialog") as dialog:
            dialog.DialogCode.Accepted = 1
            dialog.return_value.exec.return_value = 1
            dialog.return_value.selected.return_value = [suggestion]
            self.window._accept_repeat_notes(current, [suggestion])
        self.assertEqual(len(self.track.notes.authored), 2)
        self.assertTrue(self.track.notes.authored[-1].source.startswith("repeat:1:"))
        self.window._undo()
        self.assertEqual(len(self.track.notes.authored), 1)
        self.window._redo()
        self.assertEqual(len(self.track.notes.authored), 2)

    def test_repeat_preview_discarded_after_edits_and_cancel_does_not_publish(self):
        from audio_to_midi.repeats import RepeatSuggestion

        self.track.notes.author(F(0), F(1), 28)
        suggestion = RepeatSuggestion(1, 2, self.track.notes.authored[0], F(4), F(5), .99)
        old = token(self.window.project, self.track)
        self.track.notes.author(F(1), F(2), 40)
        with patch("audio_to_midi.ui.RepeatSuggestionsDialog") as dialog:
            self.window._accept_repeat_notes(old, [suggestion])
            dialog.assert_not_called()
            dialog.DialogCode.Accepted = 1
            dialog.return_value.exec.return_value = 0
            self.window._accept_repeat_notes(token(self.window.project, self.track), [suggestion])
        self.assertEqual(len(self.track.notes.authored), 2)
        self.assertEqual(self.track.notes.generated, [])

    def test_instrument_completion_shows_playable_preset_and_archive_paths(self):
        from audio_to_midi.instruments import InstrumentExport
        result = InstrumentExport(self.root, self.root / "Bass.dspreset", self.root / "Bass.zip", 45., 0)
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok) as info:
            self.window._instrument_exported(result)
        self.assertIn(str(result.preset), info.call_args.args[2])
        self.assertIn(str(result.archive), info.call_args.args[2])
        self.assertIn("45.0s", self.window.status.text())

    def test_feedback_captures_confirm_reject_and_undo_without_a_project_save(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        other = Note("untouched", F(1), F(2), 72, confidence=.8)
        self.track.notes.generated = [proposal, other]
        window._refresh()
        window._confirm_note(proposal)
        first = window.feedback.events(window.project.id, self.track.id)
        self.assertEqual([e["action"] for e in first], ["confirm"])
        self.assertIsNone(window.folder)
        self.assertEqual(first[0]["before"][0]["proposal"]["confidence"], .8)
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        self.assertEqual([e["label"] for e in window.feedback.examples(window.project.id, self.track.id, identity)], [1])
        window._undo()
        self.assertFalse(window.feedback.examples(window.project.id, self.track.id, identity))
        window._redo()
        window._remove_note(window.timeline.selected or self.track.notes.authored[0])
        events = window.feedback.events(window.project.id, self.track.id)
        self.assertEqual([e["action"] for e in events], ["confirm", "undo", "redo", "reject"])
        self.assertEqual(events[1]["target"], first[0]["id"])
        self.assertEqual(events[2]["target"], first[0]["id"])
        self.assertEqual([e["label"] for e in window.feedback.examples(window.project.id, self.track.id, identity)], [0])
        self.assertIn(other, self.track.notes.generated)

    def test_feedback_velocity_resize_and_lyric_edits_are_not_pitch_rejections(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        window._confirm_note(proposal)
        old = self.track.notes.authored[0]
        window._replace_note(old, old.start, old.end, old.pitch, 75, lyric="private lyric")
        old = self.track.notes.authored[0]
        window._resize_note(old, F(3, 2))
        events = window.feedback.events(window.project.id, self.track.id)
        self.assertEqual(events[1]["fields"], ["velocity", "lyric"])
        self.assertEqual(events[2]["fields"], ["end"])
        self.assertNotIn("private lyric", str(events))
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        self.assertEqual([e["label"] for e in window.feedback.examples(window.project.id, self.track.id, identity)], [1])

    def test_feedback_failure_rolls_back_notes_training_and_undo_history(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        before = window._edit_state(self.track)
        for target, error in (
            ("audio_to_midi.feedback.FeedbackJournal.record", FeedbackError("disk full")),
            ("audio_to_midi.feedback.note_data", ValueError("invalid proposal")),
        ):
            with self.subTest(target=target):
                with patch(target, side_effect=error):
                    with self.assertRaisesRegex(FeedbackError, "rolled back"):
                        window._confirm_note(proposal)
                self.assertEqual(window._edit_state(self.track), before)
                self.assertEqual(self.track.notes.generated, [proposal])
                self.assertFalse(window._history[self.track.id])
                self.assertFalse(window.feedback.events(window.project.id))

    def test_feedback_failure_rolls_back_undo_and_redo_with_event_histories(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        window._confirm_note(proposal)
        for operation in (window._undo, window._redo):
            before = window._edit_state(self.track)
            histories = deepcopy((window._history, window._future,
                                  window._feedback_history, window._feedback_future))
            with patch.object(window.feedback, "record", side_effect=FeedbackError("disk full")):
                with self.assertRaisesRegex(FeedbackError, "rolled back"):
                    operation()
            self.assertEqual(window._edit_state(self.track), before)
            self.assertEqual((window._history, window._future,
                              window._feedback_history, window._feedback_future), histories)
            operation()
        self.assertEqual([e["action"] for e in window.feedback.events(window.project.id)],
                         ["confirm", "undo", "redo"])

    def test_feedback_rejection_after_metadata_edits_keeps_one_original_scored_example(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        window._confirm_note(proposal)
        old = self.track.notes.authored[0]
        window._replace_note(old, old.start, old.end, old.pitch, 90)
        window._remove_note(self.track.notes.authored[0])
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        examples = window.feedback.examples(window.project.id, self.track.id, identity)
        self.assertEqual([(e["id"], e["confidence"], e["label"]) for e in examples],
                         [("proposal", .8, 0)])

    def test_feedback_resume_does_not_fit_decisions_undone_while_capture_was_off(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        window._confirm_note(proposal)
        window.actions["capture_feedback"].trigger()
        window._undo()
        window.actions["capture_feedback"].trigger()
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        self.assertFalse(window.feedback.examples(window.project.id, self.track.id, identity))

    def test_feedback_pitch_correction_and_undo_preserve_original_candidates(self):
        window = self.window
        wrong = Note("wrong", F(0), F(1), 60, confidence=.8)
        right = Note("right", F(0), F(1), 64, confidence=.7)
        self.track.notes.generated = [wrong, right]
        window._refresh()
        window._confirm_note(wrong)
        old = self.track.notes.authored[0]
        window._replace_note(old, old.start, old.end, 64, old.velocity)
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        examples = window.feedback.examples(window.project.id, self.track.id, identity)
        self.assertEqual({e["id"]: e["label"] for e in examples}, {"wrong": 0, "right": 1})
        window._undo()
        examples = window.feedback.examples(window.project.id, self.track.id, identity)
        self.assertEqual({e["id"]: e["label"] for e in examples}, {"wrong": 1})
        window._redo()
        examples = window.feedback.examples(window.project.id, self.track.id, identity)
        self.assertEqual({e["id"]: e["label"] for e in examples}, {"wrong": 0, "right": 1})

    def test_feedback_diagnostics_never_publish_or_change_notes(self):
        window = self.window
        self.track.notes.generated = [
            Note(f"note-{i}", F(i, 2), F(i + 1, 2), 60 if i % 2 else 72, confidence=.7)
            for i in range(8)]
        window._refresh()
        for note in list(self.track.notes.generated)[:6]:
            if note.pitch == 60:
                window._confirm_note(note)
            else:
                window._remove_note(note)
        before = deepcopy(self.track)
        with patch.object(QMessageBox, "information") as dialog:
            window._feedback_diagnostics()
        self.assertEqual(self.track, before)
        self.assertIn("No generated or authored notes were changed", dialog.call_args.args[2])

    def test_staff_context_can_explicitly_confirm_without_labeling_selection(self):
        window = self.window
        proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        window._select_note(proposal)
        self.assertFalse(window.feedback.events(window.project.id))
        with patch.object(window, "_popup", side_effect=lambda menu, at: next(
                a for a in menu.actions() if a.text() == "Confirm note").trigger()):
            window._info_menu(0., proposal, None)
        self.assertEqual(window.feedback.events(window.project.id)[0]["action"], "confirm")

    def test_word_publication_is_undoable_and_saved_without_changing_notes(self):
        from audio_to_midi.storage import load_project, save_project
        from audio_to_midi.vocal_words import note_key

        self.make_vocal()
        before = deepcopy(self.track.notes.generated)
        prior_token = token(self.window.project, self.track)
        self.window._word_publisher(self.track)(self.vocal_words())
        self.assertEqual(self.track.notes.generated, before)
        self.assertEqual(token(self.window.project, self.track), prior_token)
        self.assertEqual(self.window.timeline.word_labels[note_key(before[0])], "hello")
        self.assertIn("vocal_words", self.track.settings)
        self.window._undo()
        self.assertNotIn("vocal_words", self.track.settings)
        self.window._redo()
        self.assertEqual(self.track.settings["vocal_words"], self.vocal_words())
        save_project(self.window.project, self.root / "project")
        restored = load_project(self.root / "project").track(self.track.id)
        self.assertEqual(restored.settings["vocal_words"], self.vocal_words())

    def test_word_labels_rematch_after_note_edits_without_viewport_stealing(self):
        from audio_to_midi.vocal_words import note_key

        self.make_vocal()
        first = Note("first", F(0), F(2), 60)
        later = Note("later", F(2), F(4), 64)
        self.track.notes.generated = [first, later]
        self.track.settings["vocal_words"] = dict(
            self.vocal_words(), words=[dict(word="held", start=.1, end=1.1)],
        )
        self.window.timeline.start, self.window.timeline.end = F(2), F(4)
        self.window._refresh()
        self.assertNotIn(note_key(later), self.window.timeline.word_labels)
        self.assertEqual(self.window.timeline.word_labels[note_key(first)], "held")
        self.track.notes.generated = [later]
        self.window._refresh()
        self.assertEqual(self.window.timeline.word_labels[note_key(later)], "held")

    def test_zero_labels_explain_intro_gap_with_bar_one_offset(self):
        from audio_to_midi.timebase import Grid

        self.make_vocal()
        self.window.project.grid = Grid(126.048, offset_seconds=2.466819440145341)
        self.track.duration = 20
        self.track.notes.generated = [Note("intro", F(0), F(8), 60)]
        annotation = dict(self.vocal_words(), words=[dict(word="first", start=8.56, end=8.96)])
        self.window._word_publisher(self.track)(annotation)
        status = self.window.status.text()
        self.assertIn("0 notes labeled", status)
        self.assertIn("No note/word time overlap", status)
        self.assertIn("2.47-6.27 s", status)
        self.assertIn("8.56 s (bar 4)", status)
        self.assertEqual(self.track.notes.generated, [Note("intro", F(0), F(8), 60)])

    def test_zero_labels_distinguish_missing_notes_from_filtered_notes(self):
        self.make_vocal()
        self.track.notes.generated = []
        self.window._word_publisher(self.track)(self.vocal_words())
        self.assertIn("No musical notes yet", self.window.status.text())
        self.track.notes.generated = [Note("quiet", F(0), F(2), 60, confidence=.1)]
        self.track.notes.detection_level = 1
        self.window._word_publisher(self.track)(self.vocal_words())
        self.assertIn("filtering or edits", self.window.status.text())

    def test_note_publication_reports_newly_matched_words(self):
        self.make_vocal()
        self.track.notes.generated = []
        self.track.settings["vocal_words"] = self.vocal_words()
        prediction = Prediction(F(0), F(4), (Note("sung", F(0), F(2), 60),), (F(0),))
        self.assertTrue(self.window._publish((token(self.window.project, self.track), prediction)))
        self.assertIn("1 notes labeled", self.window.status.text())
        self.assertEqual(list(self.window.timeline.word_labels.values()), ["hello"])

    def test_word_publication_rejects_stale_audio_or_replaced_words(self):
        self.make_vocal()
        accept = self.window._word_publisher(self.track)
        self.track.settings["vocal_words"] = self.vocal_words()
        accept(dict(self.vocal_words(), model="base.en"))
        self.assertEqual(self.track.settings["vocal_words"]["model"], "small.en")
        self.assertIn("stale", self.window.status.text())
        accept = self.window._word_publisher(self.track)
        self.track.audio_path = str(self.root / "replacement.wav")
        sf.write(self.track.audio_path, np.zeros(16000), 8000)
        accept(self.vocal_words())
        self.assertIn("stale", self.window.status.text())

    def test_detect_words_runs_background_recognition_for_selected_model(self):
        self.make_vocal()
        data = dict(schema=1, model="small.en", audio_sha256="a" * 64,
                    analyses={"recognized": dict(mode="automatic_recognition",
                                                 words=self.vocal_words()["words"])})
        with patch("audio_to_midi.ui.QInputDialog.getItem", return_value=("small.en", True)), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
                patch("audio_to_midi.provision.missing", return_value=[]), \
                patch("audio_to_midi.provision.ensure"), \
                patch("audio_to_midi.lyrics.analyze_lyrics", return_value=data) as recognize:
            self.window._detect_words()
            self.wait_idle()
        self.assertEqual(recognize.call_args.kwargs["model_name"], "small.en")
        self.assertTrue(callable(recognize.call_args.kwargs["cancelled"]))
        self.assertEqual(self.track.settings["vocal_words"], self.vocal_words())

    def test_import_words_chooses_recognition_and_verifies_stem_checksum(self):
        import json
        from audio_to_midi.evidence_cache import checksum

        self.make_vocal()
        words = self.vocal_words()
        words["audio_sha256"] = checksum(self.wav)
        analysis = dict(schema=1, model="small.en", audio_sha256=words["audio_sha256"],
                        analyses={"recognized": words,
                                  "aligned": dict(words, mode="known_lyrics_alignment")})
        path = self.root / "words.json"
        path.write_text(json.dumps(analysis), encoding="utf-8")
        with patch("audio_to_midi.ui.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
                patch("audio_to_midi.ui.QInputDialog.getItem", return_value=("Detected words", True)):
            self.window._import_words()
            self.wait_idle()
        self.assertEqual(self.track.settings["vocal_words"], words)
        analysis["audio_sha256"] = "b" * 64
        path.write_text(json.dumps(analysis), encoding="utf-8")
        with patch("audio_to_midi.ui.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
                patch("audio_to_midi.ui.QInputDialog.getItem", return_value=("Detected words", True)):
            self.window._import_words()
            self.wait_idle()
        self.assertIn("does not match", self.window.status.text())
        self.assertEqual(self.track.settings["vocal_words"], words)

    def test_score_export_quantization_default_selection_and_cancel(self):
        from audio_to_midi.musicxml import QUANTIZATIONS

        expected_default = "1/16"
        for label in ("1/16", "1/32", None):
            with self.subTest(label=label), \
                    patch.object(self.window, "_export_scope",
                                 return_value=([self.track], True, False)), \
                    patch("audio_to_midi.ui.QInputDialog.getItem",
                          return_value=(label or "", label is not None)) as choose, \
                    patch("audio_to_midi.ui.QFileDialog.getSaveFileName",
                          return_value=(str(self.root / "score.musicxml"), "")) as save, \
                    patch("audio_to_midi.ui.export_musicxml") as export:
                self.window._export_score()
                args = choose.call_args.args
                self.assertEqual(args[3][args[4]], expected_default)
                if label is None:
                    save.assert_not_called()
                    export.assert_not_called()
                else:
                    export.assert_called_once_with(
                        self.window.project, self.root / "score.musicxml", [self.track],
                        include_chords=True, quantization=dict(QUANTIZATIONS)[label],
                    )
                    expected_default = label
                    self.assertEqual(self.window.score_grid_choice.currentText(), label)

    def test_staff_tracks_source_edits_undo_playback_and_shared_export_rhythm(self):
        window = self.window
        window._add_note(F(1, 4), 40, F(1, 2))
        self.assertFalse(window.staff_panel.isHidden())
        self.assertEqual((window.staff.start, window.staff.end), (window.timeline.start, window.timeline.end))
        fragment = next(n for n in window.staff.score.notes if not n.rest)
        self.assertEqual(fragment.source.note, window.timeline.selected)
        window._set_play_cursor(.3)
        self.assertEqual(window.staff.playhead, window.timeline.playhead)
        window.score_grid_choice.setCurrentIndex(window.score_grid_choice.findText("1/32"))
        self.assertEqual(window.score_quantization, F(1, 8))
        old = window.timeline.selected
        window._move_note(old, F(1, 2), 42)
        fragment = next(n for n in window.staff.score.notes if not n.rest)
        self.assertEqual((fragment.attack, fragment.source.note.pitch), (F(1, 2), 42))
        window._undo()
        fragment = next(n for n in window.staff.score.notes if not n.rest)
        self.assertEqual((fragment.attack, fragment.source.note.pitch), (F(1, 4), 40))
        window._set_window(F(1))
        window._refresh()
        self.assertEqual((window.staff.start, window.staff.end), (window.timeline.start, window.timeline.end))
        window.tracks.setCurrentIndex(window.tracks.findData("__mix__"))
        self.assertTrue(window.staff_panel.isHidden())

    def test_staff_and_cqt_have_identical_pixel_positions_after_splitter_resize(self):
        window = self.window
        window._add_note(F(1, 4), 40, F(1, 2))
        window.show()
        self.app.processEvents()
        for sizes in ([350, 180], [240, 290]):
            window.track_splitter.setSizes(sizes)
            self.app.processEvents()
            self.assertEqual(window.staff.width(), window.timeline.width())
            fragment = next(n for n in window.staff.score.notes if not n.rest)
            self.assertAlmostEqual(window.staff.note_rect(fragment).center().x(), window.timeline._x(F(1, 4)))

    def test_staff_triplet_quantization_resets_when_meter_cannot_export_it(self):
        window = self.window
        window.score_grid_choice.setCurrentIndex(window.score_grid_choice.findText("1/8 triplet"))
        self.assertEqual(window.score_quantization, F(1, 3))
        window.project.grid = window.project.grid.__class__(numerator=6, denominator=8)
        window._refresh()
        self.assertEqual(window.score_quantization, F(1, 4))
        self.assertFalse(any("triplet" in window.score_grid_choice.itemText(i)
                             for i in range(window.score_grid_choice.count())))

    def test_staff_drag_updates_cqt_and_export_source_with_one_undoable_correction(self):
        from PySide6.QtCore import QPointF

        window = self.window
        old = Note("ai", F(1), F(2), 40, 83, lyric="word")
        self.track.notes.generated = [old]
        window._refresh()
        window.show()
        window.activateWindow()
        self.app.processEvents()
        fragment = next(n for n in window.staff.score.notes if not n.rest)
        at = window.staff.note_rect(fragment).center()
        target = QPointF(window.timeline._x(F(3, 2)), at.y() - window.staff.SPACE / 2)
        event = lambda p: SimpleNamespace(position=lambda: p, button=lambda: Qt.MouseButton.LeftButton,
                                          modifiers=lambda: Qt.KeyboardModifier.NoModifier)
        before = deepcopy(window.project)
        window.staff.mousePressEvent(event(at))
        window.staff.mouseMoveEvent(event(target))
        self.assertEqual(window.project, before)
        self.assertEqual(window.timeline.notes, [old])
        self.assertEqual((window.timeline.note_preview[1].start, window.timeline.note_preview[1].pitch), (F(3, 2), 41))
        window.staff.mouseReleaseEvent(event(target))
        self.assertIsNone(window.timeline.note_preview)
        moved = self.track.notes.resolved()[0]
        self.assertEqual((moved.start, moved.end, moved.pitch, moved.velocity, moved.lyric, moved.source),
                         (F(3, 2), F(5, 2), 41, 83, "word", "authored"))
        self.assertEqual(window.timeline.notes, [moved])
        self.assertEqual(len(window._history[self.track.id]), 1)
        self.assertEqual(next(n for n in window.staff.score.notes if not n.rest).source.note, moved)
        window._undo()
        self.assertEqual(window.timeline.notes, [old])
        window._redo()
        self.assertEqual(window.timeline.notes, [moved])

    def test_escape_cancels_staff_drag_and_cqt_preview_without_cancelling_analysis(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtTest import QTest

        window = self.window
        window._add_note(F(1), 40, F(2))
        window._stop()
        window.show()
        window.activateWindow()
        self.app.processEvents()
        fragment = next(n for n in window.staff.score.notes if not n.rest)
        at = window.staff.note_rect(fragment).center()
        event = lambda p: SimpleNamespace(position=lambda: p, button=lambda: Qt.MouseButton.LeftButton,
                                          modifiers=lambda: Qt.KeyboardModifier.NoModifier)
        before = deepcopy(window.project)
        window.staff.mousePressEvent(event(at))
        window.staff.mouseMoveEvent(event(QPointF(at.x() + 40, at.y())))
        self.assertIsNotNone(window.timeline.note_preview)
        with patch.object(window, "_cancel") as cancel:
            QTest.keyClick(window.staff, Qt.Key.Key_Escape)
            cancel.assert_not_called()
        self.assertIsNone(window.staff._drag)
        self.assertIsNone(window.timeline.note_preview)
        self.assertEqual(window.project, before)

    def test_display_theme_menu_is_exclusive_saved_and_does_not_rebuild_audio_or_score(self):
        window = self.window
        self.track.notes.author(F(1), F(2), 40)
        window._refresh()
        before, document = deepcopy(window.project), window.staff.document
        with patch.object(window, "_load_envelope") as reload_audio:
            window.actions["theme_light-blue"].trigger()
            reload_audio.assert_not_called()
        self.assertEqual((window.timeline.theme.name, window.staff.theme.name), ("light-blue", "light-blue"))
        self.assertTrue(window.actions["theme_light-blue"].isChecked())
        self.assertFalse(window.actions["theme_dark"].isChecked())
        self.assertIs(window.staff.document, document)
        self.assertEqual(window.project, before)
        window.settings.sync()
        restored = ProjectWindow()
        self.addCleanup(restored.deleteLater)
        self.addCleanup(restored.close)
        self.assertEqual((restored.timeline.theme.name, restored.staff.theme.name), ("light-blue", "light-blue"))
        window.actions["theme_dark"].trigger()
        self.assertEqual((window.timeline.theme.name, window.staff.theme.name), ("dark", "dark"))

    def test_all_eight_themes_use_three_bins_and_recolor_one_cache_without_transcription(self):
        from audio_to_midi.spectrogram import colorize
        from audio_to_midi.view_theme import THEMES

        window = self.window
        self.wait_cqt()
        ident = window._cqt_identity(str(self.wav))
        self.assertEqual(window.timeline.cqt.height(), 264)
        self.assertEqual(window.timeline.overview_cqt.height(), 264)
        self.assertEqual(sum(t.is_light for t in THEMES.values()), 4)
        self.assertEqual(sum(not t.is_light for t in THEMES.values()), 4)
        self.assertEqual(len(window.theme_group.actions()), 8)
        levels = np.linspace(0, 1, 264 * 40).reshape(264, 40)
        window.timeline.set_cqt_levels(levels)
        window.timeline.set_overview_levels(levels)
        before, document = deepcopy(window.project), window.staff.document
        with patch.object(window, "_run") as transcribe, patch.object(window, "_request_reference") as reference:
            for name, theme in THEMES.items():
                with self.subTest(theme=name):
                    window.actions[f"theme_{name}"].trigger()
                    self.assertEqual(window._cqt_identity(str(self.wav)), ident)
                    self.assertIs(window.timeline._cqt_levels, levels)
                    np.testing.assert_array_equal(window.timeline._cqt_display_buffer, colorize(levels, name))
                    np.testing.assert_array_equal(window.timeline._overview_display_buffer, colorize(levels, name))
                    self.assertEqual(window.staff.theme.name, name)
                    self.assertEqual(window.staff.theme.is_light, theme.is_light)
                    self.assertEqual(sum(a.isChecked() for a in window.theme_group.actions()), 1)
            stale = (*ident[:2], 1)
            window._overview_ready(stale, np.ones((88, 20)), 2)
            self.assertIs(window.timeline._overview_levels, levels)
            with patch.object(window, "_load_envelope") as reload_audio:
                window._reference_ready(stale, 0)
                reload_audio.assert_not_called()
            reference.assert_not_called()
            transcribe.assert_not_called()
        self.assertIs(window.staff.document, document)
        self.assertEqual(window.project, before)

    def wait_yourmt3(self):
        timeout = time.monotonic() + 10
        while self.window._yourmt3_jobs and time.monotonic() < timeout:
            self.app.processEvents()
            time.sleep(.005)
        self.assertFalse(self.window._yourmt3_jobs)

    def test_yourmt3_lane_does_not_delay_fast_results_or_duplicate_input(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        self.track.role, self.track.model = "piano", "yourmt3"
        self.window.project.mix_path = str(self.wav)
        self.window._sync_tracks()
        def predict(service, project, track, a, b, cancelled, report=lambda text: None):
            calls.append(track.model)
            if track.model == "yourmt3":
                report("YourMT3+ test progress")
                entered.set()
                while not release.wait(.01):
                    if cancelled():
                        from audio_to_midi.adapters import Cancelled
                        raise Cancelled()
            return Prediction(a, b, (), ())
        with patch("audio_to_midi.ui.TranscriptionService.predict", new=predict):
            self.window._analyze_range(self.track.id, F(0), F(4), self.window._analysis_run, False)
            self.assertTrue(entered.wait(5))
            self.window._analyze_range(self.track.id, F(0), F(4), self.window._analysis_run, False)
            fast = threading.Event()
            self.window._run(lambda cancel: "fast", lambda result: fast.set())
            self.wait_idle()
            self.assertTrue(fast.is_set())
            self.assertEqual(calls, ["yourmt3"])
            self.assertTrue(self.window._yourmt3_jobs)
            release.set()
            self.wait_yourmt3()
        self.assertIn("stem-derived", self.window.yourmt3_status.text())

    def test_yourmt3_cancellation_stops_worker_and_clears_retry(self):
        entered = threading.Event()
        self.track.role, self.track.model = "piano", "yourmt3"
        def predict(service, project, track, a, b, cancelled, report):
            entered.set()
            while not cancelled():
                time.sleep(.005)
            from audio_to_midi.adapters import Cancelled
            raise Cancelled()
        with patch("audio_to_midi.ui.TranscriptionService.predict", new=predict):
            self.window._analyze_range(self.track.id, F(0), F(4), self.window._analysis_run, False)
            self.assertTrue(entered.wait(5))
            self.track.revision += 1
            self.window._analyze_range(self.track.id, F(0), F(4), self.window._analysis_run, False)
            self.window._cancel()
            self.wait_yourmt3()
        self.assertFalse(self.track.notes.generated)
        self.assertFalse(self.window._yourmt3_pending)
        self.assertIn("cancelled", self.window.yourmt3_status.text())

    def test_yourmt3_failures_and_stale_results_are_explicit(self):
        self.track.role, self.track.model = "piano", "yourmt3"
        with patch("audio_to_midi.ui.TranscriptionService.predict", side_effect=RuntimeError("checkpoint broken")):
            self.window._analyze_range(self.track.id, F(0), F(4), self.window._analysis_run, False)
            self.wait_yourmt3()
        self.assertIn("YourMT3+ failed: RuntimeError: checkpoint broken", self.window.yourmt3_status.text())
        snapshot = token(self.window.project, self.track)
        self.track.settings["inference_source"] = "mix"
        self.window._accept_yourmt3(
            (snapshot, Prediction(F(0), F(4), (), ())), "stem-derived")
        self.assertIn("stale", self.window.yourmt3_status.text())

    def test_install_completion_does_not_analyze_a_changed_model(self):
        callbacks = []
        self.track.settings.pop("license_acknowledged", None)
        with patch("audio_to_midi.provision.missing", return_value=["checkpoint"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
                patch.object(self.window, "_run", side_effect=lambda operation, callback, **kw: callbacks.append(callback)):
            self.window._analyze(False)
        self.track.model = "piano_hr"
        with patch.object(self.window, "_analyze") as analyze:
            callbacks[0](None)
        analyze.assert_not_called()

    def test_analysis_automatically_upgrades_old_pitched_model_without_changing_authored_notes(self):
        self.track.role, self.track.model = "piano", "yourmt3"
        self.track.settings.update(inference_source="mix", decoder_parameters={"onset_threshold": .5})
        self.track.notes.author(F(0), F(1), 60)
        self.track.notes.detection_level = 37
        authored = list(self.track.notes.authored)
        self.window._sync_tracks()
        with patch("audio_to_midi.provision.missing", return_value=[]), \
                patch.object(self.window, "_analyze_range"):
            self.window._analyze(False)
        self.assertEqual(self.track.model, "precision_pitch")
        self.assertNotIn("inference_source", self.track.settings)
        self.assertNotIn("decoder_parameters", self.track.settings)
        self.assertEqual(self.track.notes.authored, authored)
        self.assertEqual(self.track.notes.detection_level, 37)

    def test_edit_undo_redo_rejections_and_training(self):
        self.window._add_note(F(0), 60)
        self.assertEqual(len(self.window._rows), 1)
        self.assertTrue(self.track.training)
        self.window._undo()
        self.assertEqual(len(self.window._rows), 0)
        self.assertEqual(self.track.training, [])
        self.window._redo()
        self.assertEqual(len(self.window._rows), 1)
        self.window._select_note(self.window._rows[0])
        self.window._rest()
        self.assertEqual(len(self.window._rows), 0)
        self.window._undo()
        self.assertEqual(len(self.window._rows), 1)

    def test_confidence_slider_is_reversible_undoable_and_does_not_reanalyze(self):
        generated = [
            Note("high", F(0), F(4), 60, confidence=.995),
            Note("low", F(0), F(4), 64, confidence=.1),
        ]
        self.track.notes.generated = generated.copy()
        self.window._add_note(F(0), 67)
        self.window._refresh()
        with patch.object(self.window.service, "predict") as analyze:
            self.window.confidence_slider.setValue(0)
            self.assertEqual([n.pitch for n in self.window._rows], [67])
            self.window.confidence_slider.setValue(1)
            self.assertEqual([n.pitch for n in self.window._rows], [60, 67])
            self.window._undo()
            self.assertEqual(self.window.confidence_slider.value(), 0)
            self.window._redo()
            self.assertEqual(self.window.confidence_slider.value(), 1)
            self.window.confidence_slider.setValue(100)
            self.assertEqual([n.pitch for n in self.window._rows], [60, 64, 67])
            analyze.assert_not_called()
        self.assertEqual(self.track.notes.generated, generated)
        self.window.confidence_slider.setValue(1)
        self.window.folder = self.root / "project"
        self.window._save()
        from audio_to_midi.storage import load_project
        self.assertEqual(load_project(self.window.folder).tracks[0].notes.detection_level, 1)

    def test_confidence_slider_is_per_track_and_hidden_for_mix(self):
        self.window.confidence_slider.setValue(10)
        piano = add_stem(self.window.project, self.wav, "piano")
        self.window._sync_tracks()
        self.window.tracks.setCurrentIndex(self.window.tracks.findData(piano.id))
        self.assertEqual(self.window.confidence_slider.value(), 100)
        self.window.tracks.setCurrentIndex(self.window.tracks.findData(self.track.id))
        self.assertEqual(self.window.confidence_slider.value(), 10)
        self.window.tracks.setCurrentIndex(self.window.tracks.findData("__mix__"))
        self.assertTrue(self.window.confidence_panel.isHidden())

    def test_confidence_slider_controls_playback_notes(self):
        self.track.notes.generated = [
            Note("high", F(0), F(4), 60, confidence=.995),
            Note("low", F(0), F(4), 64, confidence=.1),
        ]
        with patch.object(self.window, "_player"), \
                patch("audio_to_midi.ui.render_notes",
                      return_value=np.zeros(16000, dtype=np.float32)) as render:
            self.window.confidence_slider.setValue(0)
            self.window._play()
            render.assert_not_called()
            self.window.confidence_slider.setValue(1)
            self.window._play()
            self.assertEqual([row[2] for row in render.call_args.args[0]], [60])
        self.window._stop()

    def test_left_click_confirms_ai_note_preserving_values_and_supporting_undo(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.storage import load_project

        window, timeline = self.window, self.window.timeline
        proposal = Note("ai", F(0), F(2), 60, 83, confidence=.8)
        other = Note("other", F(0), F(2), 64, 71, confidence=.7)
        self.track.notes.generated = [proposal, other]
        window._refresh()
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        point = QPoint(round(timeline._x(F(1))),
                       round(timeline._y(60) + timeline._row_height() / 2))
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        confirmed = timeline.selected
        self.assertEqual(confirmed.source, "authored")
        self.assertEqual((confirmed.start, confirmed.end, confirmed.pitch, confirmed.velocity),
                         (proposal.start, proposal.end, proposal.pitch, proposal.velocity))
        self.assertEqual(self.track.notes.generated, [proposal, other])
        self.assertIn(other, window._rows)
        history = len(window._history[self.track.id])
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        self.assertEqual(len(window._history[self.track.id]), history)
        window._undo()
        self.assertIn(proposal, window._rows)
        self.assertFalse(self.track.notes.authored)
        window._redo()
        window.confidence_slider.setValue(0)
        self.assertEqual(window._rows, [confirmed])
        window.folder = self.root / "project"
        window._save()
        self.assertEqual(load_project(window.folder).tracks[0].notes.resolved(), [confirmed])
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        self.assertEqual(timeline.selected, confirmed)
        QTest.keyClick(timeline, Qt.Key.Key_Delete)
        self.assertEqual(self.track.notes.resolved(), [])
        window._undo()
        self.assertEqual(self.track.notes.resolved(), [confirmed])

    def test_accept_all_on_screen_respects_window_filter_and_is_one_persistent_edit(self):
        from audio_to_midi.storage import load_project

        window = self.window
        window.timeline.start, window.timeline.end = F(1), F(3)
        spanning = Note("spanning", F(0), F(4), 60, 83, confidence=.9, lyric="hello")
        chord = Note("chord", F(1), F(2), 64, 71, confidence=.9)
        hidden = Note("hidden", F(1), F(2), 65, confidence=.1)
        before = Note("before", F(0), F(1), 62, confidence=.9)
        after = Note("after", F(3), F(4), 66, confidence=.9)
        proposals = [spanning, chord, hidden, before, after]
        self.track.notes.generated = proposals[:]
        manual = self.track.notes.author(F(1), F(2), 67)
        other_track = add_stem(window.project, self.wav, "piano")
        other_track.notes.generated = [Note("other", F(1), F(2), 72)]
        window.confidence_slider.setValue(50)
        window._refresh()
        window._select_note(manual)
        history = len(window._history.get(self.track.id, []))
        self.assertTrue(window.actions["accept_visible"].isEnabled())
        window.tool_buttons["accept_visible"].click()
        accepted = {note.pitch: note for note in self.track.notes.authored}
        self.assertEqual(set(accepted), {60, 64, 67})
        self.assertEqual((accepted[60].start, accepted[60].end, accepted[60].velocity, accepted[60].lyric),
                         (F(0), F(4), 83, "hello"))
        self.assertEqual(accepted[64].velocity, 71)
        self.assertEqual(accepted[67], manual)
        self.assertEqual(window.timeline.selected, manual)
        self.assertEqual(self.track.notes.generated, proposals)
        self.assertFalse(other_track.notes.authored)
        self.assertEqual(len(window._history[self.track.id]), history + 1)
        self.assertFalse(window.actions["accept_visible"].isEnabled())
        identity = window.feedback.context(window.project, self.track)["identity_sha256"]
        examples = window.feedback.examples(window.project.id, self.track.id, identity)
        self.assertEqual({e["pitch"]: e["label"] for e in examples}, {60: 1, 64: 1})
        window._confirm_visible_notes()
        self.assertIn("No AI notes", window.status.text())
        self.assertEqual(len(window._history[self.track.id]), history + 1)
        window._undo()
        self.assertEqual(self.track.notes.authored, [manual])
        self.assertFalse(window.feedback.examples(window.project.id, self.track.id, identity))
        window._redo()
        self.assertEqual({n.pitch for n in self.track.notes.authored}, {60, 64, 67})
        self.assertEqual({e["pitch"]: e["label"] for e in window.feedback.examples(
            window.project.id, self.track.id, identity)}, {60: 1, 64: 1})
        window.confidence_slider.setValue(0)
        window.folder = self.root / "project"
        window._save()
        self.assertEqual(load_project(window.folder).track(self.track.id).notes.resolved(),
                         self.track.notes.authored)
        window._remove_note(accepted[64])
        self.assertEqual({e["pitch"]: e["label"] for e in window.feedback.examples(
            window.project.id, self.track.id, identity)}, {60: 1, 64: 0})

    def test_accept_all_on_screen_records_each_drum_and_rolls_back_feedback_failure(self):
        window = self.window
        self.track.role, self.track.model = "drums", "drum_onsets"
        proposals = [Note("kick", F(0), F(1), 36, confidence=.8),
                     Note("snare", F(0), F(1), 38, confidence=.8)]
        self.track.notes.generated = proposals
        window._refresh()
        with patch.object(window.feedback, "record", side_effect=FeedbackError("disk full")):
            with self.assertRaisesRegex(FeedbackError, "rolled back"):
                window._confirm_visible_notes()
        self.assertFalse(self.track.notes.authored)
        self.assertFalse(self.track.training)
        self.assertFalse(window._history.get(self.track.id))
        self.assertEqual(self.track.notes.generated, proposals)
        window._confirm_visible_notes()
        self.assertEqual({n.pitch for n in self.track.notes.authored}, {36, 38})
        self.assertEqual({r["pitch"] for r in self.track.training if r["domain"] == "drum" and r["keep"]},
                         {36, 38})
        window._undo()
        self.assertFalse(self.track.notes.authored)
        self.assertFalse(self.track.training)

    def test_accept_all_on_screen_is_disabled_without_an_editable_track_window(self):
        window = self.window
        self.assertFalse(window.actions["accept_visible"].isEnabled())
        self.track.notes.generated = [Note("ai", F(0), F(1), 60)]
        window._refresh()
        self.assertTrue(window.actions["accept_visible"].isEnabled())
        window.workspace_tabs.setCurrentIndex(0)
        self.assertFalse(window.actions["accept_visible"].isEnabled())
        window.workspace_tabs.setCurrentIndex(1)
        window.tracks.setCurrentIndex(window.tracks.findData("__mix__"))
        self.assertFalse(window.actions["accept_visible"].isEnabled())

    def test_right_click_note_selects_without_confirming_and_offers_note_actions(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from audio_to_midi.dialogs import NoteInfoDialog

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        proposal = Note("ai", F(0), F(2), 60, 83, confidence=.8)
        self.track.notes.generated = [proposal]
        window._refresh()
        at = QPoint(round(timeline._x(F(1))), round(timeline._y(60) + timeline._row_height() / 2))
        menus = []
        with patch.object(window, "_popup", side_effect=lambda menu, _: menus.append(menu)), \
                patch.object(window, "_audition") as audition:
            QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
        self.assertEqual(timeline.selected, proposal)
        self.assertEqual(self.track.notes.resolved(), [proposal])
        self.assertFalse(self.track.notes.authored)
        audition.assert_not_called()
        actions = {action.text(): action for action in menus[0].actions()}
        self.assertEqual(list(actions)[:4], ["Delete", "Info...", "Join with next note", "Split note"])
        self.assertFalse(actions["Join with next note"].isEnabled())
        self.assertTrue(actions["Split note"].isEnabled())
        with patch.object(NoteInfoDialog, "exec", return_value=NoteInfoDialog.DialogCode.Rejected) as info:
            actions["Info..."].trigger()
        info.assert_called_once()
        self.assertEqual(self.track.notes.resolved(), [proposal])
        actions["Delete"].trigger()
        self.assertEqual(self.track.notes.resolved(), [])
        window._undo()
        self.assertEqual(self.track.notes.resolved(), [proposal])

    def test_split_and_join_context_actions_preserve_notes_and_undo(self):
        window = self.window
        original = Note("ai", F(0), F(2), 60, 83, confidence=.8)
        other = Note("other", F(0), F(2), 64, 71, confidence=.7)
        later = Note("later", F(3), F(4), 67)
        self.track.notes.generated = [original, other, later]
        window._refresh()
        menus = []
        with patch.object(window, "_popup", side_effect=lambda menu, _: menus.append(menu)):
            window._info_menu(.6, original, None)
        next(a for a in menus[-1].actions() if a.text() == "Split note").trigger()
        parts = [n for n in self.track.notes.resolved() if n.pitch == 60]
        self.assertEqual([(n.start, n.end, n.velocity, n.source) for n in parts],
                         [(F(0), F(5, 4), 83, "authored"), (F(5, 4), F(2), 83, "authored")])
        self.assertEqual(window.timeline.selected, parts[0])
        self.assertIn(other, self.track.notes.resolved())
        self.assertIn(later, self.track.notes.resolved())
        window._undo()
        self.assertEqual(self.track.notes.resolved(), [original, other, later])
        window._redo()
        first = window._rows[0]
        with patch.object(window, "_popup", side_effect=lambda menu, _: menus.append(menu)):
            window._info_menu(.25, first, None)
        next(a for a in menus[-1].actions() if a.text() == "Join with next note").trigger()
        joined = window.timeline.selected
        self.assertEqual((joined.start, joined.end, joined.pitch, joined.velocity), (F(0), F(2), 60, 83))
        self.assertEqual(self.track.notes.resolved(), [joined, other, later])
        window._undo()
        self.assertEqual([n for n in window._rows if n.pitch == 60], parts)
        window._redo()
        self.assertEqual(window.timeline.selected, None)
        self.assertIn(joined, self.track.notes.resolved())

    def test_join_next_pitch_across_gap_preserves_unrelated_notes_and_rejects_stale_edits(self):
        window = self.window
        first = Note("first", F(0), F(1), 60, 83)
        following = Note("next", F(2), F(3), 64, 71)
        untouched = Note("other", F(3), F(4), 67)
        self.track.notes.generated = [first, following, untouched]
        window._refresh()
        window._join_note(first)
        joined = window.timeline.selected
        self.assertEqual((joined.start, joined.end, joined.pitch, joined.velocity),
                         (F(0), F(3), 60, 83))
        self.assertEqual(self.track.notes.resolved(), [joined, untouched])
        history = len(window._history[self.track.id])
        with self.assertRaisesRegex(ValueError, "changed"):
            window._join_note(first)
        with self.assertRaisesRegex(ValueError, "interior grid"):
            window._split_note(joined, F(0))
        self.assertEqual(len(window._history[self.track.id]), history)
        window._undo()
        self.assertEqual(self.track.notes.resolved(), [first, following, untouched])

    def test_vocal_lyric_context_edits_persist_and_follow_resize_split_join_undo(self):
        from audio_to_midi.storage import load_project, save_project
        from audio_to_midi.vocal_words import note_key

        self.make_vocal()
        window = self.window
        self.track.settings["vocal_words"] = self.vocal_words()
        window._refresh()
        note = window._rows[0]
        menus = []
        with patch.object(window, "_popup", side_effect=lambda menu, _: menus.append(menu)):
            window._info_menu(.5, note, None)
        edit = next(a for a in menus[-1].actions() if a.text() == "Edit lyric...")
        with patch("audio_to_midi.ui.QInputDialog.getText", return_value=("correct words", False)):
            edit.trigger()
        self.assertEqual(window._rows, [note])
        with patch("audio_to_midi.ui.QInputDialog.getText", return_value=("correct words", True)) as dialog:
            edit.trigger()
        self.assertEqual(dialog.call_args.kwargs["text"], "hello")
        authored = window.timeline.selected
        self.assertEqual((authored.source, authored.lyric), ("authored", "correct words"))
        self.assertEqual(window.timeline.word_labels[note_key(authored)], "correct words")
        window._undo()
        self.assertEqual(window.timeline.word_labels[note_key(note)], "hello")
        window._redo()
        window._resize_note(window._rows[0], F(3))
        self.assertEqual(window.timeline.selected.lyric, "correct words")
        window._split_note(window.timeline.selected, F(1))
        parts = window._rows
        self.assertEqual([n.lyric for n in parts], ["correct words", ""])
        self.assertEqual(list(window.timeline.word_labels.values()), ["correct words"])
        window._join_note(parts[0])
        joined = window.timeline.selected
        self.assertEqual((joined.end, joined.lyric), (F(3), "correct words"))
        save_project(window.project, self.root / "lyric-project")
        loaded = load_project(self.root / "lyric-project").track(self.track.id)
        self.assertEqual(loaded.notes.resolved(), [joined])
        with patch("audio_to_midi.ui.QInputDialog.getText", return_value=("", True)):
            window._edit_lyric(joined)
        self.assertEqual(window.timeline.selected.lyric, "")
        self.assertEqual(window.timeline.word_labels, {})
        window._undo()
        self.assertEqual(list(window.timeline.word_labels.values()), ["correct words"])

    def test_vocal_lyric_can_be_added_without_recognition(self):
        self.make_vocal()
        with patch("audio_to_midi.ui.QInputDialog.getText", return_value=("new lyric", True)):
            self.window._edit_lyric(self.window._rows[0])
        self.assertEqual(list(self.window.timeline.word_labels.values()), ["new lyric"])
        self.assertNotIn("vocal_words", self.track.settings)

    def test_ai_edge_click_confirms_but_context_info_does_not(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.dialogs import NoteInfoDialog

        window, timeline = self.window, self.window.timeline
        proposal = Note("ai", F(0), F(2), 60, confidence=.9)
        self.track.notes.generated = [proposal]
        window._refresh()
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        y = round(timeline._y(60) + timeline._row_height() / 2)
        with patch.object(NoteInfoDialog, "exec", return_value=NoteInfoDialog.DialogCode.Rejected), \
                patch.object(window, "_popup", side_effect=lambda menu, _: next(
                    action for action in menu.actions() if action.text() == "Info...").trigger()):
            QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
                             QPoint(round(timeline._x(F(1))), y))
        self.assertFalse(self.track.notes.authored)
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(round(timeline._x(F(2))) - 2, y))
        self.assertEqual([(n.start, n.end, n.source) for n in window._rows],
                         [(F(0), F(2), "authored")])

    def test_confirming_ai_drum_records_positive_feedback(self):
        drums = add_stem(self.window.project, self.wav, "drums")
        self.window._sync_tracks()
        self.window.tracks.setCurrentIndex(self.window.tracks.findData(drums.id))
        note = Note("hit", F(0), F(1, 4), 46, 95, confidence=.8)
        drums.notes.generated = [note]
        self.window._refresh()
        self.window._confirm_note(note)
        self.assertEqual([n.pitch for n in drums.notes.authored], [46])
        self.assertTrue(any(row["domain"] == "drum" and row["pitch"] == 46 and row["keep"]
                            for row in drums.training))
        self.window._undo()
        self.assertFalse(drums.notes.authored)
        self.assertFalse(drums.training)

    def test_reference_failure_is_visible_and_does_not_cache_a_success(self):
        ident = self.window._cqt_identity(str(self.wav))
        self.window._references.clear()
        self.window._reference_jobs.clear()
        with patch("audio_to_midi.ui.song_overviews", side_effect=ValueError("invalid audio")), \
                patch("audio_to_midi.ui.threading.Thread") as thread:
            thread.side_effect = lambda **kwargs: SimpleNamespace(start=kwargs["target"])
            self.window._request_reference(ident)
        self.assertNotIn(ident, self.window._reference_jobs)
        self.assertNotIn(ident, self.window._references)
        self.assertIn("ValueError: invalid audio", self.window.status.text())

    def test_overview_cached_across_navigation_and_ignores_late_other_source(self):
        window, timeline = self.window, self.window.timeline
        ident = window._cqt_identity(str(self.wav))
        levels = np.full((88, 800), .4, dtype=np.float32)
        window._overview_ready(ident, levels, 2)
        self.assertIs(timeline._overview_levels, levels)
        self.assertEqual(timeline.overview_duration, 2)
        window._references[ident] = 1
        with patch.object(window, "_queue_visible"), patch.object(window, "_request_reference") as request:
            window._navigate(1)
            self.assertIs(timeline._overview_levels, levels)
            self.assertEqual(timeline.overview_duration, 2)
            request.assert_not_called()
        window._overview_ready(("other.wav", 1, 1), np.ones((88, 3), dtype=np.float32), 3)
        self.assertIs(timeline._overview_levels, levels)
        window.tracks.clear()
        window._load_envelope()
        self.assertIsNone(timeline.overview_cqt)
        self.assertEqual(timeline.overview_duration, 0)

    def test_overview_click_shows_clicked_section_and_aligns_stopped_cursor(self):
        window, timeline = self.window, self.window.timeline
        ident = window._cqt_identity(str(self.wav))
        window._overview_ready(ident, np.ones((88, 800), dtype=np.float32), 40)
        window._references[ident] = 1
        with patch.object(window, "_queue_visible") as queue:
            for fraction in (0, .5, 1):
                with self.subTest(fraction=fraction):
                    event = SimpleNamespace(
                        position=lambda: SimpleNamespace(
                            x=lambda: timeline.KEYS + fraction * (timeline.width() - timeline.KEYS - 1),
                            y=lambda: timeline.OVERVIEW_TOP + 10),
                        button=lambda: Qt.MouseButton.LeftButton,
                    )
                    timeline.mousePressEvent(event)
                    clicked = window.project.grid.seconds_to_beat(fraction * 40)
                    self.assertLessEqual(timeline.start, clicked)
                    self.assertGreaterEqual(timeline.end, clicked)
                    self.assertEqual(timeline.end - timeline.start, window.bars * window.project.grid.bar_beats)
                    self.assertEqual(window.play_cursor, max(
                        0.0, window.project.grid.beat_to_seconds(timeline.start)))
                    self.assertEqual(window.timeline.playhead, window.play_cursor)
                    self.assertEqual(window.chord_view.playhead, window.play_cursor)
                    self.assertEqual(window.staff.playhead, window.play_cursor)
            self.assertEqual(queue.call_count, 3)

    def test_stopped_arrow_navigation_plays_from_new_screen_start(self):
        from PySide6.QtTest import QTest

        window = self.window
        window.bars = 1
        window._set_window(F(0))
        window._refresh()
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append((stereo, rate)),
            stop=lambda: None, close_port=lambda: None,
        )
        with patch.object(window, "_queue_visible"):
            for key, expected in ((Qt.Key.Key_Right, 1.0), (Qt.Key.Key_Left, 0.0)):
                with self.subTest(key=key):
                    window._set_play_cursor(.25)
                    QTest.keyClick(window.timeline, key)
                    self.assertEqual(window.play_cursor, expected)
                    self.assertEqual(window.timeline.playhead, expected)
                    self.assertEqual(window.chord_view.playhead, expected)
                    self.assertEqual(window.staff.playhead, expected)
                    with patch("audio_to_midi.ui.time.monotonic", return_value=100.0):
                        window._play()
                        self.assertEqual(window._clock[1], expected)
                        self.assertEqual(len(played[-1][0]), round((2.0 - expected) * 8000))
                        window._stop()

    def test_screen_changes_during_playback_do_not_seek_and_stop_keeps_position(self):
        window = self.window
        sf.write(self.wav, np.zeros(48000), 8000)
        window.bars = 1
        window._set_window(F(0))
        window._refresh()
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: None,
            stop=lambda: None, close_port=lambda: None,
        )
        window._set_play_cursor(.25)
        with patch.object(window, "_queue_visible"), \
                patch("audio_to_midi.ui.time.monotonic", return_value=100.0):
            window._play()
            clock = window._clock
            window._navigate(1)
            window._overview_navigate(5.0)
            self.assertEqual(window.play_cursor, .25)
            self.assertEqual(window._clock, clock)
            with patch("audio_to_midi.ui.time.monotonic", return_value=102.0):
                window._tick()
                self.assertEqual(window.timeline.start, F(4))
                self.assertEqual(window.play_cursor, 2.25)
                self.assertEqual(window._clock, clock)
                window._stop()
                self.assertEqual(window.play_cursor, 2.25)
                self.assertIsNone(window._clock)

    def test_unchanged_screen_preserves_explicit_cursor(self):
        window = self.window
        window._set_play_cursor(.25)
        with patch.object(window, "_queue_visible"):
            window._navigate(-1)
            window._overview_navigate(0.0)
            window._zoom(1)
        self.assertEqual(window.timeline.start, F(0))
        self.assertEqual(window.play_cursor, .25)

    def use_neural_vocals(self):
        self.track.role = "vocals"
        self.track.model = "madmom_cnn"
        self.track.settings["madmom_license_acknowledged"] = True
        self.window._sync_tracks()

    def test_removing_vocal_controls_preserves_legacy_saved_parameters_and_notes(self):
        self.use_neural_vocals()
        self.track.settings["vocal_parameters"] = {"neural_threshold": .55}
        self.track.notes.generated = [Note("hidden", F(10), F(12), 60)]
        self.window._sync_tracks()
        self.assertEqual(self.track.settings["vocal_parameters"]["neural_threshold"], .55)
        self.assertEqual(self.track.notes.generated, [Note("hidden", F(10), F(12), 60)])
        self.assertFalse(hasattr(self.window, "vocal_controls"))

    def test_neural_vocal_whole_track_analysis_is_disabled_and_rejected(self):
        self.use_neural_vocals()
        self.assertFalse(self.window.actions["analyze_all"].isEnabled())
        self.assertFalse(self.window.actions["profile"].isEnabled())
        with patch("audio_to_midi.provision.missing") as missing:
            with self.assertRaisesRegex(ValueError, "visible"):
                self.window._analyze(True)
            missing.assert_not_called()

    def test_neural_vocal_publication_checks_current_view_even_if_token_is_current(self):
        self.use_neural_vocals()
        snapshot = token(self.window.project, self.track)
        result = Prediction(F(0), F(4), (Note("g", F(0), F(4), 60),), (F(0),))
        self.window._set_window(F(8))
        self.window._publish((snapshot, result))
        self.assertEqual(self.track.notes.generated, [])
        self.assertEqual(self.track.notes.onsets, [])
        self.assertIn("visible", self.window.status.text())

    def test_neural_vocal_analysis_requests_only_current_displayed_bars(self):
        self.use_neural_vocals()
        sf.write(self.wav, np.zeros(64000), 8000)
        self.track.duration = 8
        self.window._set_window(F(4))
        result = Prediction(F(4), F(12), (Note("g", F(4), F(8), 60),), (F(4),))
        with patch.object(self.window.service, "predict", return_value=result) as predict, \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(False)
            self.wait_idle()
        self.assertEqual(predict.call_args.args[2:4], (F(4), F(12)))
        self.assertEqual(self.track.notes.generated, list(result.notes))

    def test_undo_does_not_restore_obsolete_generated_publication(self):
        self.window._add_note(F(0), 60)
        result = Prediction(F(0), F(4), (Note("new", F(1), F(2), 67),), ())
        publish(self.window.project, token(self.window.project, self.track), result)
        self.window._undo()
        self.assertEqual([n.id for n in self.track.notes.resolved()], ["new"])

    def test_async_publication_and_stale_edit_rejection(self):
        result = Prediction(F(0), F(4), (Note("g", F(0), F(1), 60),), (F(0),))
        with patch.object(self.window.service, "predict", return_value=result), \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(False)
            self.wait_idle()
        self.assertEqual(len(self.window._rows), 1)
        old = token(self.window.project, self.track)
        self.window._add_note(F(1), 64)
        self.window._publish((old, result))
        self.assertIn("stale", self.window.status.text())
        self.assertEqual(len(self.track.notes.resolved()), 2)

    def test_worker_error_is_visible_and_window_remains_editable(self):
        with patch.object(self.window.service, "predict", side_effect=RuntimeError("missing model")), \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(False)
            self.wait_idle()
        self.assertIn("missing model", self.window.status.text())
        self.window._add_note(F(0), 60)
        self.assertEqual(len(self.window._rows), 1)

    def test_previous_at_start_does_not_cancel_visible_analysis(self):
        self.window.debounce.start()
        run_id = self.window._analysis_run
        with patch.object(self.window, "_load_envelope") as load:
            for _ in range(100):
                self.window._navigate(-1)
        self.assertEqual(self.window.timeline.start, F(0))
        self.assertEqual(self.window._analysis_run, run_id)
        self.assertTrue(self.window.debounce.isActive())
        load.assert_not_called()

    def test_rewind_button_stops_playback_and_resets_shared_window(self):
        from unittest.mock import Mock
        from audio_to_midi.ui import CHORDS, MIX

        self.window.project.mix_path = str(self.wav)
        self.window._sync_tracks()
        button = self.window.tool_buttons["rewind"]
        self.assertEqual(button.text(), "|<<")
        self.assertEqual(button.defaultAction(), self.window.actions["rewind"])
        self.assertEqual(self.window.actions["rewind"].shortcut().toString(), "Home")
        for view in (self.track.id, MIX, CHORDS):
            with self.subTest(view=view):
                self.window.tracks.setCurrentIndex(self.window.tracks.findData(view))
                self.assertFalse(button.isHidden())
                self.window._set_window(F(80))
                self.window._refresh()
                self.window.preview = Mock()
                self.window._clock = (time.monotonic(), 40.0, 100.0, 1.0)
                self.window._set_play_cursor(40.0)
                self.window.clock.start()
                self.window.rebalance.start()
                with patch.object(self.window, "_play") as play:
                    button.click()
                    play.assert_not_called()
                self.window.preview.stop.assert_called_once()
                self.assertIsNone(self.window._clock)
                self.assertEqual(self.window.timeline.playhead, 0.0)
                self.assertEqual(self.window.chord_view.playhead, 0.0)
                self.assertFalse(self.window.clock.isActive())
                self.assertFalse(self.window.rebalance.isActive())
                self.assertEqual(self.window.timeline.start, F(0))
                self.assertEqual(self.window.timeline.end,
                                 self.window.bars * self.window.project.grid.bar_beats)
                self.assertEqual(self.window.chord_view.start, F(0))
                self.assertEqual(self.window.chord_view.end, self.window.timeline.end)

    def test_rapid_navigation_analyzes_only_the_final_window(self):
        sf.write(self.wav, np.zeros(800000), 8000)
        self.track.duration = 100
        self.window._set_window(F(160))
        with patch.object(self.window, "_load_envelope"), \
                patch.object(self.window, "_refresh"), \
                patch.object(self.window, "_analyze") as analyze:
            self.window.auto.setChecked(True)
            for _ in range(39):
                self.window._navigate(-1)
            self.assertEqual(self.window.timeline.start, F(4))
            self.assertTrue(self.window.debounce.isActive())
            analyze.assert_not_called()
            from PySide6.QtTest import QTest

            deadline = time.monotonic() + 2
            while not analyze.called and time.monotonic() < deadline:
                QTest.qWait(20)
            analyze.assert_called_once_with(False, auto=True)
        self.window.debounce.stop()

    def test_analysis_queue_keeps_only_the_latest_pending_request(self):
        entered, release = threading.Event(), threading.Event()
        calls, results = [], []

        def first(cancelled):
            entered.set()
            release.wait(5)
            return "obsolete"

        self.window._run(first, results.append)
        try:
            self.assertTrue(entered.wait(5))
            for number in range(100):
                def operation(cancelled, number=number):
                    calls.append(number)
                    return number

                self.window._run(operation, results.append)
            self.assertTrue(self.window.job.cancelled.is_set())
            self.assertIsNotNone(self.window.pending)
        finally:
            release.set()
            self.wait_idle()
        self.assertEqual(calls, [99])
        self.assertEqual(results, [99])
        self.assertIsNone(self.window.pending)

    def test_background_activity_status_clears_when_finished(self):
        self.window._run(lambda cancel: None, lambda value: None, kind="mix",
                         message="Computing the chord view spectrum...")
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "")
        self.assertTrue(self.window.cancel_button.isHidden())

    def test_status_stays_one_line_without_resizing_the_roll(self):
        from PySide6.QtCore import Qt

        window = self.window
        window.show()
        self.wait_idle()
        self.app.processEvents()
        geometry = window.timeline.geometry()
        status_height = window.statusBar().height()
        window_size = window.size()
        for message in (
            "First line\rSecond line\nThird line\r\nFourth line",
            "Progress:\u2028next batch\u2029finished",
            "<b>Error</b><br>Details",
            "A very long status message " * 100,
            "",
        ):
            with self.subTest(message=message[:40]):
                window.status.setText(message)
                self.app.processEvents()
                self.assertEqual(window.status.text(), " ".join(message.split()))
                self.assertEqual(window.status.toolTip(), message)
                self.assertEqual(window.status.textFormat(), Qt.TextFormat.PlainText)
                self.assertFalse(window.status.wordWrap())
                self.assertEqual(window.timeline.geometry(), geometry)
                self.assertEqual(window.statusBar().height(), status_height)
                self.assertEqual(window.size(), window_size)
        window.status.setText("Details\nhere")
        window.status.clear()
        self.assertEqual(window.status.text(), "")
        self.assertEqual(window.status.toolTip(), "")

    def test_multiline_reported_activity_clears_when_finished(self):
        def work(cancel, report):
            report("Processing\r\nbatch 1\nof 2")

        self.window._run(work, lambda value: None, message="Analyzing:\n", reports=True)
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "")
        self.assertEqual(self.window.status.toolTip(), "")

    def test_reported_activity_status_clears_when_finished(self):
        def work(cancel, report):
            report("Processing batch 1")

        self.window._run(work, lambda value: None, message="Analyzing:", reports=True)
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "")

    def test_cancelled_activity_status_clears_when_worker_stops(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.window._run(lambda cancel: release.wait(5), lambda value: self.fail("Cancelled result"),
                         message="Analyzing...")
        self.window._cancel()
        self.assertEqual(self.window.status.text(), "Analyzing...")
        release.set()
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "")

    def test_queued_activity_keeps_status_until_last_job_finishes(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.window._run(lambda cancel: None, lambda value: None, kind="mix", message="First task...")
        self.window._run(lambda cancel: release.wait(5), lambda value: None,
                         kind="mix", message="Second task...")
        first = self.window.job
        timeout = time.monotonic() + 10
        while self.window.job is first and time.monotonic() < timeout:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNot(self.window.job, first)
        self.assertEqual(self.window.status.text(), "Second task...")
        release.set()
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "")

    def test_background_completion_notice_is_not_cleared_as_activity(self):
        self.window._run(lambda cancel: None, lambda value: self.window.status.setText("Notes updated."),
                         message="Analyzing...")
        self.wait_idle()
        self.assertEqual(self.window.status.text(), "Notes updated.")

    def test_window_renders_and_track_switch_does_not_move_shared_window(self):
        second = add_stem(self.window.project, self.wav, "vocals")
        self.window._sync_tracks()
        self.window._navigate(1)
        self.assertEqual(self.window.timeline.start, F(4))  # half of the 2-bar screen
        self.window._navigate(1)
        self.window.tracks.setCurrentIndex(1)
        self.assertEqual(self.window.active.id, second.id)
        self.assertEqual(self.window.timeline.start, F(8))
        self.window.show()
        self.app.processEvents()
        image = self.window.grab().toImage()
        self.assertGreater(image.width(), 500)
        self.assertFalse(image.isNull())

    def test_arrow_keys_and_page_keys_scroll_half_a_screen(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        window = self.window
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        width = window.timeline.end - window.timeline.start
        self.assertEqual(window.timeline.start, F(0))
        QTest.keyClick(window.timeline, Qt.Key.Key_Right)
        self.assertEqual(window.timeline.start, width / 2)
        self.assertEqual(window.timeline.end - window.timeline.start, width)
        QTest.keyClick(window.timeline, Qt.Key.Key_PageDown)
        self.assertEqual(window.timeline.start, width)
        QTest.keyClick(window.timeline, Qt.Key.Key_Left)
        self.assertEqual(window.timeline.start, width / 2)
        QTest.keyClick(window.timeline, Qt.Key.Key_PageUp)
        QTest.keyClick(window.timeline, Qt.Key.Key_Left)
        self.assertEqual(window.timeline.start, F(0))

    def test_up_down_arrows_scroll_an_octave_without_editing_notes(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        window = self.window
        self.track.notes.author(F(0), F(1), 60)
        window._refresh()
        before = self.track.notes.resolved()
        span = (window.timeline.start, window.timeline.end)
        low, high = window.timeline.low, window.timeline.high
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        QTest.keyClick(window.timeline, Qt.Key.Key_Up)
        self.assertEqual((window.timeline.low, window.timeline.high), (low + 12, high + 12))
        window._refresh()
        QTest.keyClick(window.timeline, Qt.Key.Key_Down)
        self.assertEqual((window.timeline.low, window.timeline.high), (low, high))
        self.assertEqual(self.track.notes.resolved(), before)
        self.assertEqual((window.timeline.start, window.timeline.end), span)

        window.timeline.low, window.timeline.high = 80, 120
        QTest.keyClick(window.timeline, Qt.Key.Key_Up)
        self.assertEqual((window.timeline.low, window.timeline.high), (87, 127))
        window.timeline.low, window.timeline.high = 5, 45
        QTest.keyClick(window.timeline, Qt.Key.Key_Down)
        self.assertEqual((window.timeline.low, window.timeline.high), (0, 40))

        self.track.role = "drums"
        self.track.model = "adtof"
        window._sync_tracks()
        drum_range = (window.timeline.low, window.timeline.high)
        QTest.keyClick(window.timeline, Qt.Key.Key_Up)
        QTest.keyClick(window.timeline, Qt.Key.Key_Down)
        self.assertEqual((window.timeline.low, window.timeline.high), drum_range)

    def test_onset_markers_follow_resolved_notes_and_undo(self):
        self.track.notes.generated = [
            Note("a", F(0), F(1), 60), Note("b", F(1), F(2), 62),
            Note("voice", F(1), F(3), 67),
        ]
        self.track.notes.onsets = [F(0), F(1), F(3)]
        self.window._refresh()
        self.assertEqual(self.window.timeline.onsets, [F(0), F(1)])
        self.window._checkpoint()
        self.track.notes.reject(F(1), F(2), 62)
        self.window._edited()
        self.assertEqual(self.window.timeline.onsets, [F(0), F(1)])
        self.window._checkpoint()
        self.track.notes.reject(F(1), F(3), 67)
        self.window._edited()
        self.assertEqual(self.window.timeline.onsets, [F(0)])
        self.window._undo()
        self.assertEqual(self.window.timeline.onsets, [F(0), F(1)])
        self.window._redo()
        self.assertEqual(self.window.timeline.onsets, [F(0)])

    def test_save_reopen_preserves_edit_state(self):
        self.window.folder = self.root / "project"
        self.window._add_note(F(0), 60)
        self.window._save()
        from audio_to_midi.storage import load_project
        loaded = load_project(self.window.folder)
        self.assertEqual(loaded.tracks[0].notes.resolved(), self.track.notes.resolved())

    def test_title_and_warning_follow_edits_undo_redo_and_save(self):
        window = self.window
        window.folder = self.root / "project"
        window._save()
        clean_title = f"{window.project.name}[*] - Audio to MIDI"
        self.assertEqual(window.windowTitle(), clean_title)
        self.assertFalse(window.isWindowModified())
        window._navigate(1)
        self.assertEqual(window.windowTitle(), clean_title)
        self.assertFalse(window.isWindowModified())
        window.confidence_slider.setValue(75)
        self.assertEqual(window.windowTitle(), clean_title)
        self.assertTrue(window.isWindowModified())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(window._confirm_replace())
        window._undo()
        self.assertEqual(window.windowTitle(), clean_title)
        self.assertFalse(window.isWindowModified())
        with patch.object(QMessageBox, "question") as question:
            self.assertTrue(window._confirm_replace())
        question.assert_not_called()
        window._redo()
        self.assertTrue(window.isWindowModified())
        with patch("audio_to_midi.ui.save_project", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                window._save()
        self.assertTrue(window.isWindowModified())
        window._save()
        self.assertEqual(window.windowTitle(), clean_title)
        self.assertFalse(window.isWindowModified())

    def test_modified_state_updates_do_not_emit_qt_title_warnings(self):
        messages = []
        previous = qInstallMessageHandler(lambda _kind, _context, message: messages.append(message))
        try:
            self.window.folder = self.root / "project"
            self.window._save()
            self.window.show()
            self.app.processEvents()
            self.window.confidence_slider.setValue(75)
            self.assertTrue(self.window.isWindowModified())
            self.window._undo()
            self.assertFalse(self.window.isWindowModified())
            self.window._redo()
            self.assertTrue(self.window.isWindowModified())
            self.window._save()
            self.assertFalse(self.window.isWindowModified())
        finally:
            qInstallMessageHandler(previous)
        self.assertEqual([message for message in messages if "QWidget::setWindowModified" in message], [])

    def test_checking_clean_timing_metadata_does_not_create_changes(self):
        window = self.window
        window.project.stages["timing"] = {"source": None}
        window._reset_state()
        before = deepcopy(window.project)
        window._refresh()
        with patch.object(QMessageBox, "question") as question:
            self.assertTrue(window._confirm_replace())
            self.assertTrue(window._confirm_replace())
        question.assert_not_called()
        self.assertEqual(window.project, before)
        self.assertFalse(window.isWindowModified())

    def test_save_existing_project_has_no_dialog_and_exit_has_no_warning(self):
        from PySide6.QtGui import QCloseEvent
        from audio_to_midi.ui import QFileDialog

        self.wait_idle()
        self.window.folder = self.root / "project"
        self.window._add_note(F(0), 60)
        with patch.object(QFileDialog, "getExistingDirectory") as folder_dialog:
            self.window.actions["save"].trigger()
        folder_dialog.assert_not_called()
        event = QCloseEvent()
        with patch.object(QMessageBox, "question") as question:
            self.window.closeEvent(event)
        question.assert_not_called()
        self.assertTrue(event.isAccepted())

    def test_saved_project_warns_only_after_new_changes_and_failed_save_stays_dirty(self):
        self.window.folder = self.root / "project"
        self.window._save()
        self.track.settings["test_setting"] = True
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as question:
            self.assertFalse(self.window._confirm_replace())
        question.assert_called_once()
        with patch("audio_to_midi.ui.save_project", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.window._save()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(self.window._confirm_replace())
        self.window._save()
        with patch.object(QMessageBox, "question") as question:
            self.assertTrue(self.window._confirm_replace())
        question.assert_not_called()

    def test_opened_project_is_clean_and_nested_training_changes_are_unsaved(self):
        from audio_to_midi.ui import QFileDialog

        self.window.folder = self.root / "project"
        self.window._save()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.window.folder)), patch.object(
            QMessageBox, "question",
        ) as question:
            self.window._open()
            self.assertTrue(self.window._confirm_replace())
        question.assert_not_called()
        self.assertFalse(self.window.isWindowModified())
        self.window.project.tracks[0].training.append({"label": 1})
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(self.window._confirm_replace())

    def test_new_project_and_pristine_window_are_clean(self):
        from audio_to_midi.ui import QFileDialog, QInputDialog

        window = ProjectWindow()
        try:
            self.assertFalse(window.isWindowModified())
            with patch.object(QMessageBox, "question") as question:
                self.assertTrue(window._confirm_replace())
            question.assert_not_called()
            with patch.object(QInputDialog, "getText", return_value=("New song", True)), patch.object(
                QFileDialog, "getExistingDirectory", return_value=str(self.root),
            ):
                window._new()
            self.assertFalse(window.isWindowModified())
            with patch.object(QMessageBox, "question") as question:
                self.assertTrue(window._confirm_replace())
            question.assert_not_called()
            window.project.key = "B"
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
                self.assertFalse(window._confirm_replace())
        finally:
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                window.close()
            window.deleteLater()

    def test_cancelled_first_save_leaves_unsaved_changes(self):
        from audio_to_midi.ui import QFileDialog

        with patch.object(QFileDialog, "getExistingDirectory", return_value=""):
            self.window._save()
        self.assertIsNone(self.window.folder)
        self.assertTrue(self.window.isWindowModified())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(self.window._confirm_replace())

    def test_unsaved_timing_session_changes_are_detected(self):
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        self.window.folder = self.root / "project"
        self.window.session = BeatSession([Beat(i * 0.5, 0.9) for i in range(16)], 120, 8)
        self.window._save()
        self.window.session.pin(0, 1)
        before = deepcopy(self.window.project)
        self.window._refresh()
        self.assertTrue(self.window.isWindowModified())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(self.window._confirm_replace())
        self.assertEqual(self.window.project, before)

    def test_analysis_after_save_is_unsaved_and_declining_exit_keeps_window_open(self):
        from PySide6.QtGui import QCloseEvent

        self.wait_idle()
        self.window.folder = self.root / "project"
        self.window._save()
        result = Prediction(F(0), F(4), (Note("generated", F(0), F(1), 60),), ())
        self.window._publish((token(self.window.project, self.track), result))
        self.assertTrue(self.window.isWindowModified())
        event = QCloseEvent()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as question:
            self.window.closeEvent(event)
        question.assert_called_once()
        self.assertFalse(event.isAccepted())

    def test_whole_track_publishes_multiple_batches_and_marks_complete(self):
        from audio_to_midi.application import complete

        sf.write(self.wav, np.zeros(48000), 8000)
        self.track.duration = 6
        calls = []

        def predict(project, track, a, b, cancelled, report):
            calls.append((a, b))
            return Prediction(a, b, (), ())

        with patch.object(self.window.service, "predict", side_effect=predict), \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(True)
            timeout = time.monotonic() + 10
            while not complete(self.window.project, self.track) and time.monotonic() < timeout:
                self.app.processEvents()
                time.sleep(.005)
            self.wait_idle()
        self.assertEqual(calls, [(F(0), F(1)), (F(1), F(4)), (F(4), F(8)), (F(8), F(12))])
        self.assertTrue(complete(self.window.project, self.track))

    def test_visible_notes_publish_before_background_and_visible_chunks_run_first(self):
        from audio_to_midi.application import complete

        sf.write(self.wav, np.zeros(80000), 8000)
        self.track.duration = 10
        self.window._set_window(F(8))
        calls = []
        entered, release = threading.Event(), threading.Event()

        def predict(project, track, a, b, cancelled, report):
            calls.append((a, b))
            report("Test pitch progress")
            if len(calls) == 2:
                entered.set()
                release.wait(5)
            return Prediction(a, b, (Note(f"chunk:{a}", a, b, 40),), ())

        with patch.object(self.window.service, "predict", side_effect=predict), \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(True)
            try:
                deadline = time.monotonic() + 5
                while not entered.is_set() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.005)
                self.assertTrue(entered.is_set())
                self.app.processEvents()
                self.assertEqual(calls[:2], [(F(8), F(9)), (F(9), F(12))])
                self.assertTrue(self.window._rows)
                self.assertEqual(self.window._rows[0].start, F(8))
                self.assertFalse(complete(self.window.project, self.track))
                self.assertIn("Visible bass", self.window.status.text())
                self.assertIn("Test pitch progress", self.window.status.text())
            finally:
                release.set()
            deadline = time.monotonic() + 10
            while not complete(self.window.project, self.track) and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.wait_idle()
        self.assertEqual(calls[2], (F(12), F(16)))
        self.assertTrue(complete(self.window.project, self.track))
        self.assertTrue(all(b - a <= F(4) for a, b in calls))

    def test_automatic_analysis_completes_background_but_neural_vocals_stay_visible_only(self):
        with patch.object(self.window, "_continue_background") as background, \
                patch.object(self.window, "_analyze_range") as analyze, \
                patch("audio_to_midi.provision.missing", return_value=[]):
            self.window._analyze(False, auto=True)
            background.assert_called_once()
            analyze.assert_not_called()
            background.reset_mock()
            self.use_neural_vocals()
            self.window._analyze(False, auto=True)
            background.assert_not_called()
            self.assertFalse(analyze.call_args.args[4])

    def test_navigation_to_covered_bars_still_resumes_unfinished_background(self):
        publish(self.window.project, token(self.window.project, self.track),
                Prediction(F(0), F(2), (), ()))
        self.window._set_window(F(0))
        self.window.timeline.end = F(2)
        self.window.auto.setChecked(True)
        self.window._queue_visible()
        self.assertTrue(self.window.debounce.isActive())
        self.window.auto.trigger()
        self.assertFalse(self.window.debounce.isActive())

    def test_navigation_preempts_background_and_discards_its_late_result(self):
        sf.write(self.wav, np.zeros(80000), 8000)
        self.track.duration = 10
        self.window._set_window(F(8))
        publish(self.window.project, token(self.window.project, self.track),
                Prediction(F(8), F(16), (), ()))
        entered, release = threading.Event(), threading.Event()
        calls = []

        def predict(project, track, a, b, cancelled, report):
            calls.append((a, b))
            if len(calls) == 1:
                entered.set()
                release.wait(5)
                return Prediction(a, b, (Note("obsolete-background", a, b, 40),), ())
            return Prediction(a, b, (Note(f"visible:{a}", a, b, 43),), ())

        with patch.object(self.window.service, "predict", side_effect=predict), \
                patch("audio_to_midi.provision.missing", return_value=[]), \
                patch.object(self.window, "_load_envelope"):
            self.window._analyze(True)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(calls[0], (F(4), F(8)))
                self.window._navigate(1)
                self.window._analyze(False)
                self.assertTrue(self.window.job.cancelled.is_set())
                self.assertIsNotNone(self.window.pending)
            finally:
                release.set()
            deadline = time.monotonic() + 5
            while len(calls) < 3 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.wait_idle()
        self.assertEqual(calls[1], (F(12), F(13)))
        self.assertFalse(any(n.id == "obsolete-background" for n in self.track.notes.generated))
        self.assertTrue(self.window._rows)

    def _mix_only(self, seconds=20.0, rate=8000):
        """Turn the fixture into a mix-only project (detection is stubbed)."""
        mix_path = self.root / "mix.wav"
        sf.write(mix_path, np.zeros(int(seconds * rate)), rate)
        self.window.project.tracks.clear()
        self.window.folder = self.root / "project"
        self.window.folder.mkdir()
        with patch.object(self.window, "_detect"):
            self.window._set_mix(mix_path)
        copy = Path(self.window.project.mix_path)
        self.assertEqual(copy, (self.window.folder / "audio" / "mix.wav").resolve())
        return copy

    def test_external_mix_is_copied_into_the_project(self):
        from audio_to_midi.storage import load_project, save_project
        from audio_to_midi.ui import QFileDialog

        window = self.window
        copy = self._mix_only(seconds=1.0)
        self.assertEqual(window.timing["source"], str(copy))
        window._save()
        # A project saved by an older version still points at the original in Downloads.
        outside = self.root / "Downloads" / "song.wav"
        outside.parent.mkdir()
        sf.write(outside, np.zeros(800), 8000)
        old = load_project(window.folder)
        old.mix_path = str(outside)
        old.stages["timing"]["source"] = str(outside)
        save_project(old, window.folder)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(window.folder)), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window._open()
        inside = str((window.folder / "audio" / "song.wav").resolve())
        self.assertEqual((window.project.mix_path, window.timing["source"]), (inside, inside))
        self.assertIn("Copied the original mix", window.status.text())
        self.assertEqual(load_project(window.folder).mix_path, inside)
        outside.unlink()
        self.assertEqual(load_project(window.folder).stages["timing"]["source"], inside)

    def test_menu_bar_and_gating(self):
        window = self.window
        self.assertEqual([a.text().replace("&", "") for a in window.menuBar().actions()],
                         ["File", "Edit", "Track", "View", "Transcription", "Help"])
        self.assertEqual([window.tracks.itemText(i) for i in range(window.tracks.count())], ["Bass (bass)"])
        for name in ("detect", "separate", "chords", "clear_pins"):
            self.assertFalse(window.actions[name].isEnabled(), name)
        self.assertTrue(window.actions["import_stems"].isEnabled())
        self.assertTrue(window.actions["analyze"].isEnabled())
        self.assertIn("mix", window.actions["detect"].toolTip())
        self._mix_only()
        self.assertEqual(window.view, "__mix__")
        self.assertEqual([window.tracks.itemText(i) for i in range(window.tracks.count())], ["Mix", "Chords"])
        self.assertTrue(window.actions["detect"].isEnabled())
        for name in ("separate", "import_stems", "chords"):
            self.assertTrue(window.actions[name].isEnabled(), name)  # the original mix is enough
        self.assertIn("Mix \u2713", window.stages.text())

    def test_named_track_management_keeps_identity_notes_and_media(self):
        from audio_to_midi.storage import load_project

        window = self.window
        second = add_stem(window.project, self.wav, "bass", name="Bass DI")
        second.notes.author(F(0), F(1), 43)
        window._sync_tracks()
        window._select_track(second.id)
        with patch("audio_to_midi.ui.QInputDialog.getText", return_value=("Bass amp", True)):
            window._rename_track()
        window._move_track(-1)
        self.assertIs(window.active, second)
        self.assertIs(window.project.tracks[0], second)
        self.assertEqual(second.notes.resolved()[0].pitch, 43)
        window.folder = self.root / "project"
        window._save()
        loaded = load_project(window.folder)
        self.assertEqual([(t.id, t.name) for t in loaded.tracks],
                         [(second.id, "Bass amp"), (self.track.id, "")])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window._remove_track()
        self.assertEqual([t.id for t in window.project.tracks], [self.track.id])
        self.assertTrue(Path(second.audio_path).is_file())

    def test_repeated_type_import_adds_tracks_without_overwriting(self):
        from PySide6.QtWidgets import QDialog
        from audio_to_midi.ui import StemImportDialog

        window = self.window
        window.project.mix_path = str(self.wav)
        window.folder = self.root / "project"
        before = deepcopy(self.track)
        def accept(dialog):
            dialog.names[0].setText("Bass DI")
            dialog.names[1].setText("Bass amp")
            return QDialog.DialogCode.Accepted
        with patch("audio_to_midi.ui.QFileDialog.getOpenFileNames",
                   return_value=([str(self.wav), str(self.wav)], "")), \
                patch.object(StemImportDialog, "exec", new=accept):
            window._import_stems()
        self.assertEqual(self.track, before)
        self.assertEqual([t.name for t in window.project.tracks], ["", "Bass DI", "Bass amp"])
        self.assertEqual(len({t.id for t in window.project.tracks}), 3)

    def test_tracks_view_renders_cqt_and_selects_seeks_and_opens_editor(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest

        window = self.window
        second = add_stem(window.project, self.wav, "bass", name="Bass DI")
        window._sync_tracks()
        ident = (*window._cqt_identity(str(self.wav)), window.project.grid)
        window._track_overview_ready(ident, np.ones((88, 8), dtype=np.float32) * .7, 2)
        window.show()
        window.workspace_tabs.setCurrentIndex(0)
        self.app.processEvents()
        view = window.tracks_view
        self.assertEqual(window.pages.currentWidget(), view)
        self.assertTrue(window.staff_panel.isHidden())
        self.assertFalse(view.grab().isNull())
        self.assertIn(ident, view.images)
        point = QPoint(view.LABEL_WIDTH + 100, view.HEADER_HEIGHT + view.ROW_HEIGHT + 20)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.assertIs(window.active, second)
        self.assertGreater(window.play_cursor, 0)
        self.assertEqual(view.playhead, window.play_cursor)
        self.assertFalse(window.debounce.isActive())
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.assertEqual(window.workspace_tabs.currentIndex(), 1)
        self.assertEqual(window.pages.currentWidget(), window.timeline)
        self.assertIs(window.active, second)

    def test_tracks_view_only_requests_visible_lanes_and_bounds_image_cache(self):
        window = self.window
        for i in range(100):
            add_stem(window.project, self.wav, "other", name=f"Other {i}")
        window._sync_tracks()
        window.show()
        window.workspace_tabs.setCurrentIndex(0)
        self.app.processEvents()
        view = window.tracks_view
        self.assertLess(len(view.visible_rows()), len(window.project.tracks))
        first = view.visible_rows()[0][0]
        view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())
        self.app.processEvents()
        self.assertNotEqual(view.visible_rows()[0][0], first)
        self.assertIn(window.project.tracks[-1].id, [row[0] for row in view.visible_rows()])
        for i in range(50):
            view.set_overview(f"file-{i}", (i,), np.ones((88, 10), dtype=np.float32), 2)
        self.assertLess(len(view.images), 50)
        self.assertIn((49,), view.images)
        self.assertNotIn((0,), view.images)

    def test_beat_preview_redraws_on_timing_edits_and_rejects_late_old_grid(self):
        from audio_to_midi.timebase import Grid

        window = self.window
        window.show()
        window.workspace_tabs.setCurrentIndex(0)
        self.app.processEvents()
        old_ident = (*window._cqt_identity(str(self.wav)), window.project.grid)
        window._track_overview_ready(old_ident, np.ones((88, 8), dtype=np.float32), 2)
        window.project.grid = Grid(bpm=60, offset_seconds=.125)
        ident = (*old_ident[:3], window.project.grid)
        with patch.object(window, "_request_reference") as request:
            window._load_track_overviews()
            request.assert_called_once_with(ident)
            self.assertEqual(window.tracks_view.identities[str(self.wav)], ident)
            window._track_overview_ready(old_ident, np.ones((88, 8), dtype=np.float32), 2)
            self.assertEqual(window.tracks_view.identities[str(self.wav)], ident)
            window._track_overview_ready(ident, np.ones((88, 5), dtype=np.float32), 2)
            request.reset_mock()
            window._load_track_overviews()
            request.assert_not_called()
        self.assertEqual(window.tracks_view.images[ident][0].width(), 5)

    def test_beat_preview_rendering_uses_actual_cell_durations_in_a_tempo_map(self):
        from audio_to_midi.timebase import Grid
        from audio_to_midi.tracks_view import TracksView
        from audio_to_midi.spectrogram import colorize

        view = TracksView()
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.close)
        project = deepcopy(self.window.project)
        project.grid = Grid(anchors=((0., F(0)), (1., F(4)), (3., F(8))))
        view.set_project(project, "__mix__", self.track.id, 0, 3)
        view.resize(900, 200)
        levels = np.zeros((88, 16), dtype=np.float32)
        levels[:, 8:] = 1
        view.set_overview(str(self.wav), ("beat-preview",), levels, 3, grid=project.grid)
        view.show()
        self.app.processEvents()
        image = view.viewport().grab().toImage()
        width = view.viewport().width() - view.LABEL_WIDTH
        y = view.HEADER_HEIGHT + view.ROW_HEIGHT // 2
        expected = colorize(np.array([[0, 1]], dtype=np.float32))[0]
        for seconds, column in ((.8, 0), (1.2, 1), (2.8, 1)):
            with self.subTest(seconds=seconds):
                x = round(view.LABEL_WIDTH + seconds / 3 * width)
                color = image.pixelColor(x, y)
                self.assertEqual((color.red(), color.green(), color.blue()), tuple(expected[column]))

    def test_tracks_tab_returns_from_chords_without_changing_timing(self):
        from audio_to_midi.ui import CHORDS, MIX

        window = self.window
        window.project.mix_path = str(self.wav)
        grid = window.project.grid
        window._sync_tracks()
        window._select_track(CHORDS)
        self.assertEqual(window.pages.currentWidget(), window.chord_view)
        self.assertEqual(window.workspace_tabs.currentIndex(), 1)
        window.workspace_tabs.setCurrentIndex(0)
        self.assertEqual(window.view, MIX)
        self.assertEqual(window.pages.currentWidget(), window.tracks_view)
        self.assertEqual(window.project.grid, grid)

    def test_export_scope_selects_one_of_repeated_names_and_types(self):
        window = self.window
        second = add_stem(window.project, self.wav, "bass")
        window._sync_tracks()
        def pick(parent, title, label, choices, **kwargs):
            return choices[2], True
        with patch("audio_to_midi.ui.QInputDialog.getItem", side_effect=pick), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            selected, include_chords, partial = window._export_scope("Export", "MIDI")
        self.assertEqual([t.id for t in selected], [second.id])
        self.assertFalse(include_chords)
        self.assertTrue(partial)

    def test_cqt_jobs_are_serial_and_failed_previews_can_be_retried(self):
        self.wait_cqt()
        window = self.window
        source = self.root / "other.wav"
        sf.write(source, np.zeros(16000), 8000)
        add_stem(window.project, source, "other")
        first = (*window._cqt_identity(str(self.wav)), window.project.grid)
        second = (*window._cqt_identity(str(source)), window.project.grid)
        entered, release = threading.Event(), threading.Event()
        calls = []
        def compute(path, grid, **kwargs):
            calls.append(path)
            entered.set()
            release.wait(5)
            return 1., np.ones((88, 20), dtype=np.float32), np.ones((88, 8), dtype=np.float32), 2.
        with patch("audio_to_midi.ui.song_overviews", side_effect=compute):
            window._request_reference(first)
            try:
                self.assertTrue(entered.wait(5))
                window._request_reference(second)
                window._request_reference(second)
                self.assertEqual(len(window._reference_jobs), 1)
                self.assertEqual(window._reference_queue, [second])
                self.assertEqual(calls, [str(self.wav)])
            finally:
                release.set()
                deadline = time.monotonic() + 10
                while (window._reference_jobs or window._reference_queue) and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.005)
        self.assertEqual(calls, [str(self.wav), str(source)])
        self.assertFalse(window._reference_jobs)
        window._reference_failed(second, "test failure")
        self.assertIn("test failure", window.status.text())
        with patch.object(window, "_start_reference") as start:
            window._request_reference(second)
            start.assert_not_called()
            window._retry_cqt()
            window._request_reference(second)
            start.assert_called()
        window._reference_queue.clear()

    def test_individual_midi_export_handles_more_than_fifteen_pitched_tracks(self):
        import mido

        window = self.window
        for i in range(20):
            track = add_stem(window.project, self.wav, "other", name="Same name")
            track.notes.author(F(0), F(1), 60 + i)
        with patch.object(window, "_export_scope", return_value=(window.project.tracks, False, True)), \
                patch("audio_to_midi.ui.QFileDialog.getExistingDirectory", return_value=str(self.root)):
            window._export_individual()
        folder = next(self.root.glob("MIDI-tracks-*"))
        outputs = sorted(folder.glob("*.mid"))
        self.assertEqual(len(outputs), 21)
        self.assertEqual(
            [m.note for path in outputs for lane in mido.MidiFile(path).tracks
             for m in lane if m.type == "note_on"], list(range(60, 80)))

    def test_reseparation_only_replaces_owned_tracks(self):
        window = self.window
        window.project.mix_path = str(self.wav)
        window.folder = self.root / "project"
        manual = deepcopy(self.track)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
                patch("audio_to_midi.provision.missing", return_value=[]), \
                patch("audio_to_midi.pipeline.ArtifactStore") as factory, \
                patch.object(window, "_run") as run:
            factory.return_value.output.return_value = self.wav
            window._separate()
            run.call_args.args[1]({"id": "first"})
            self.assertEqual(self.track, manual)
            self.assertEqual(len(window.project.tracks), 7)
            owned = window.project.stages["preparation"]["tracks"]
            bass = window.project.track(owned["bass"])
            bass.notes.author(F(0), F(1), 40)
            window._separate()
            run.call_args.args[1]({"id": "second"})
        self.assertEqual(len(window.project.tracks), 7)
        self.assertEqual(self.track, manual)
        self.assertEqual(bass.notes.resolved()[0].pitch, 40)
        self.assertEqual(window.project.stages["preparation"]["tracks"], owned)

    def test_import_stems_without_mix_creates_persistent_reference(self):
        from audio_to_midi.storage import load_project
        from audio_to_midi.ui import QFileDialog, StemImportDialog
        from PySide6.QtWidgets import QDialog

        window = self.window
        window.project.tracks.clear()
        window.folder = self.root / "project"
        window.folder.mkdir()
        piano = self.root / "piano.wav"
        sf.write(piano, np.full(8000, .2), 8000)
        def accept(dialog):
            dialog.offsets[1].setValue(.5)
            return QDialog.DialogCode.Accepted

        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(self.wav), str(piano)], "")), \
                patch.object(StemImportDialog, "exec", new=accept), \
                patch.object(QMessageBox, "question", side_effect=AssertionError("Unexpected confirmation")), \
                patch.object(window, "_detect"):
            window._import_stems()
        self.assertEqual({track.role for track in window.project.tracks}, {"bass", "piano"})
        self.assertTrue(window.project.stages["stem_reference"]["generated"])
        self.assertEqual(window.tracks.itemText(0), "Mix (generated reference)")
        self.assertAlmostEqual(sf.info(window.project.mix_path).duration, 2)
        piano_track = next(track for track in window.project.tracks if track.role == "piano")
        data, _ = sf.read(piano_track.audio_path)
        self.assertTrue(np.all(data[:4000] == 0))
        window._save()
        self.wav.unlink()
        piano.unlink()
        loaded = load_project(window.folder)
        self.assertTrue(Path(loaded.mix_path).is_file())
        self.assertTrue(all(Path(track.audio_path).is_file() for track in loaded.tracks))

    def test_recorded_take_is_saved_as_an_aligned_stem(self):
        from audio_to_midi.ui import QInputDialog
        from PySide6.QtWidgets import QDialog

        window = self.window
        self._mix_only(seconds=2.0)
        existing = add_stem(window.project, Path(window.project.mix_path), "vocals", name="Original vocal")
        before = deepcopy(existing)
        dialog = SimpleNamespace(
            exec=lambda: QDialog.DialogCode.Accepted,
            audio=lambda: np.full(16000, .1, dtype=np.float32),
            rate=8000,
            latency=SimpleNamespace(value=lambda: 25.0, valueChanged=SimpleNamespace(connect=lambda callback: None)),
        )
        with patch.object(QInputDialog, "getItem", return_value=("vocals", True)), \
                patch("audio_to_midi.recording.RecordStemDialog", return_value=dialog) as factory:
            factory.DialogCode = QDialog.DialogCode
            window._record_stem()
        self.assertEqual(window.active.role, "vocals")
        self.assertEqual(sf.info(window.active.audio_path).frames, 16000)
        self.assertEqual(float(window.settings.value("recording/latency_ms")), 25.0)
        self.assertEqual(existing, before)
        self.assertEqual(len(window.project.tracks), 2)
        window._save()
        from audio_to_midi.storage import load_project
        self.assertEqual(load_project(window.folder).tracks[0].role, "vocals")

    def test_recording_settings_survive_cancel_after_calibration(self):
        from PySide6.QtWidgets import QDialog, QDoubleSpinBox
        from audio_to_midi.ui import QInputDialog

        window = self.window
        self._mix_only(seconds=2.0)
        latency = QDoubleSpinBox()
        latency.setRange(-1000, 1000)
        dialog = SimpleNamespace(latency=latency)

        def cancel():
            latency.setValue(47.5)
            return QDialog.DialogCode.Rejected

        dialog.exec = cancel
        with patch.object(QInputDialog, "getItem", return_value=("vocals", True)), \
                patch("audio_to_midi.recording.RecordStemDialog", return_value=dialog) as factory:
            factory.DialogCode = QDialog.DialogCode
            window._record_stem()
        self.assertEqual(float(window.settings.value("recording/latency_ms")), 47.5)
        self.assertIs(factory.call_args.args[-1], window.actions["metronome"])
        self.assertEqual(window.project.tracks, [])

    def test_import_short_stem_into_mix_and_audition_alignment(self):
        from audio_to_midi.ui import QFileDialog, StemImportDialog
        from PySide6.QtWidgets import QDialog

        window = self.window
        reference = self._mix_only(seconds=2.0)
        source = self.root / "short-vocal.wav"
        sf.write(source, np.full(4000, .4), 8000)
        def accept(dialog):
            dialog.offsets[0].setValue(.25)
            return QDialog.DialogCode.Accepted

        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(source)], "")), \
                patch.object(StemImportDialog, "exec", new=accept), \
                patch.object(QMessageBox, "question", side_effect=AssertionError("Unexpected confirmation")):
            window._import_stems()
        self.assertEqual(window.project.mix_path, str(reference))
        data, _ = sf.read(window.active.audio_path)
        self.assertEqual(len(data), 16000)
        self.assertTrue(np.all(data[:2000] == 0))
        np.testing.assert_allclose(data[2000:6000], .4, atol=.001)
        self.assertTrue(np.all(data[6000:] == 0))
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda audio, rate: played.append((audio, rate)),
            stop=lambda: None, close_port=lambda: None,
        )
        window._compare_stem()
        self.assertEqual(played[0][0].shape, (16000, 2))
        self.assertGreater(played[0][0][3000, 0], played[0][0][3000, 1])
        self.assertEqual(played[0][1], 8000)
        window._stop()

    def test_stem_import_table_allows_repeated_types_and_requires_names(self):
        from PySide6.QtWidgets import QDialogButtonBox
        from audio_to_midi.dialogs import StemImportDialog

        entries = [(self.root / "bass.wav", "bass"), (self.root / "bass2.wav", "bass"),
                   (self.root / "unknown.wav", None)]
        dialog = StemImportDialog(self.window, entries)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual([dialog.table.item(i, 0).text() for i in range(3)],
                         ["bass.wav", "bass2.wav", "unknown.wav"])
        self.assertEqual([offset.value() for offset in dialog.offsets], [0, 0, 0])
        ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.assertFalse(ok.isEnabled())
        self.assertIn("Choose a part", dialog.notice.text())
        self.assertIn("new track", dialog.notice.text())
        dialog.roles[2].setCurrentIndex(dialog.roles[2].findData("vocals"))
        self.assertTrue(ok.isEnabled())
        dialog.names[0].setText(" ")
        self.assertFalse(ok.isEnabled())
        dialog.names[0].setText("Bass DI")
        dialog.roles[1].setCurrentIndex(dialog.roles[1].findData("guitar"))
        self.assertTrue(ok.isEnabled())
        dialog.offsets[1].setValue(-.125)
        self.assertEqual(dialog.values(), [(entries[0][0], "bass", 0.0),
                                           (entries[1][0], "guitar", -.125),
                                           (entries[2][0], "vocals", 0.0)])
        dialog.roles[0].setCurrentIndex(dialog.roles[0].findData("piano"))
        self.assertNotIn("Replacing", dialog.notice.text())

    def test_cancel_stem_import_leaves_project_unchanged(self):
        from PySide6.QtWidgets import QDialog
        from audio_to_midi.ui import QFileDialog, StemImportDialog

        self._mix_only(seconds=2.0)
        before = deepcopy(self.window.project)
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(self.wav)], "")), \
                patch.object(StemImportDialog, "exec", return_value=QDialog.DialogCode.Rejected):
            self.window._import_stems()
        self.assertEqual(self.window.project, before)

    def test_stem_import_table_accepts_with_one_ok(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialog, QDialogButtonBox
        from audio_to_midi.dialogs import StemImportDialog

        dialog = StemImportDialog(self.window, [(self.wav, "bass")])
        self.addCleanup(dialog.deleteLater)
        QTimer.singleShot(0, dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click)
        self.assertEqual(dialog.exec(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.values(), [(self.wav, "bass", 0.0)])

    def test_explicit_audio_replacement_preserves_selected_track_edits(self):
        from PySide6.QtWidgets import QDialog
        from audio_to_midi.ui import QFileDialog, StemImportDialog

        window = self.window
        self._mix_only(seconds=2.0)
        original = add_stem(window.project, self.wav, "bass")
        original.notes.author(F(0), F(1), 60)
        original.notes.generated.append(Note("old", F(1), F(2), 62))
        untouched = add_stem(window.project, self.wav, "bass", name="Do not replace")
        window._sync_tracks()
        window._select_track(original.id)
        replacement = self.root / "bass-replacement.wav"
        sf.write(replacement, np.full(16000, .2), 8000)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(replacement), "")), \
                patch.object(StemImportDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(QMessageBox, "question", side_effect=AssertionError("Unexpected confirmation")):
            window._replace_track_audio()
        self.assertNotEqual(original.audio_path, str(self.wav))
        self.assertEqual(len(original.notes.authored), 1)
        self.assertEqual(original.notes.generated, [])
        self.assertEqual(untouched.audio_path, str(self.wav))
        self.assertEqual(len(window.project.tracks), 2)

    def test_mix_view_pins_count_bars(self):
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window = self.window
        self._mix_only()
        # 120 BPM quarters plus weaker off-beat eighths (the usual tracker octave error).
        beats = [Beat(1.0 + 0.25 * i, 0.9 if i % 2 == 0 else 0.4) for i in range(72)]
        window.session = BeatSession(beats, 240.0, 20.0, 4, 4)
        window._session_changed()
        self.assertEqual({kind for _, kind, _ in window.timeline.beats}, {"uncounted"})
        self.assertAlmostEqual(window.project.grid.offset_seconds, 1.0)
        session = window.session
        at = lambda seconds: next(i for i, b in enumerate(session.beats) if abs(b.time - seconds) < 1e-9)
        window._pin(at(1.0), 1)
        window._pin(at(5.0), 3)
        self.assertAlmostEqual(window.project.grid.bpm, 120, places=3)
        self.assertAlmostEqual(window.project.grid.offset_seconds, 1.0)
        lane = {round(s, 3): (kind, label) for s, kind, label in window.timeline.beats}
        self.assertEqual(lane[1.0], ("pin", "1"))
        self.assertEqual(lane[3.0], ("downbeat", "2"))
        self.assertEqual(lane[1.5][0], "counted")
        self.assertEqual(lane[1.25][0], "uncounted")
        self.assertIn("Count bars \u2713", window.stages.text())
        with self.assertRaisesRegex(ValueError, "already pinned"):
            window._pin(at(3.0), 1)
        window._add_beat(10.1)
        self.assertEqual(len(session.beats), 73)
        self.assertAlmostEqual(window.timeline.selected_beat, 10.1)
        window._remove_selected_beat()
        self.assertEqual(len(session.beats), 72)
        window._select_beat(at(9.0))
        window._pin_selected()
        self.assertEqual(session.beats[at(9.0)].mark, (5, 1))
        window._unpin_selected()
        self.assertIsNone(session.beats[at(9.0)].mark)
        window.timeline.resize(900, 400)
        window.timeline.grab()
        saved = window.project.stages["timing"]["beats"]
        self.assertEqual(len(saved["beats"]), 72)

    def test_mix_view_bar_lines_pass_through_pinned_downbeats(self):
        from fractions import Fraction

        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window = self.window
        self._mix_only()
        times = [i * 0.5 for i in range(16)] + [8.0 + i * 0.4 for i in range(16)]
        window.session = BeatSession([Beat(t, 0.9) for t in times], 120, 20, 4, 4)
        window._session_changed()
        for index, bar in ((0, 1), (8, 3), (16, 5), (24, 7)):
            window._pin(index, bar)
        timeline = window.timeline
        grid = window.project.grid
        self.assertTrue(grid.anchors)
        timeline.resize(1400, 300)
        timeline.start, timeline.end = Fraction(0), Fraction(28)
        bars = {int(beat / 4) + 1: x for beat, x in timeline._grid_lines() if beat % 4 == 0}
        for index, bar in ((0, 1), (8, 3), (16, 5), (24, 7)):
            self.assertEqual(grid.seconds_to_beat(times[index]), (bar - 1) * 4)
            self.assertLessEqual(abs(bars[bar] - timeline._x_seconds(times[index])), 1, f"bar {bar}")
        labels = {label: round(timeline._x_seconds(s)) for s, kind, label in timeline.beats if kind == "pin"}
        self.assertEqual(set(labels), {"1", "3", "5", "7"})

        calls = []
        with patch("audio_to_midi.ui.click_track", side_effect=lambda t, *a: calls.append(list(t)) or 0):
            window._clicks(0.0, 14.5, 1, 8000)
        downbeats, weak = calls
        for index in (0, 8, 16, 24):
            self.assertTrue(any(abs(t - times[index]) < 1e-6 for t in downbeats), times[index])
        self.assertTrue(any(abs(t - 8.4) < 0.03 for t in weak))  # follows the faster second half

        timeline.mode = "notes"
        straight = [x for _, x in timeline._grid_lines()]
        self.assertEqual(len(straight), int(28 / grid.subdivision))

    def test_edit_menu_clear_all_pins_preserves_beats_and_updates_gating(self):
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window = self.window
        action = window.actions["clear_pins"]
        from PySide6.QtWidgets import QMenu

        edit = next(m for m in action.associatedObjects() if isinstance(m, QMenu))
        self.assertEqual(edit.title(), "&Edit")
        actions = edit.actions()
        self.assertEqual(action.text(), "Clear all pins")
        self.assertEqual(actions.index(action), actions.index(window.actions["tap"]) + 1)
        self.assertLess(actions.index(action), actions.index(window.actions["set_timing"]))
        self.assertFalse(action.isEnabled())
        self._mix_only()
        window.session = BeatSession([Beat(i * 0.5, 0.9) for i in range(32)], 120, 20, 4, 4)
        window._session_changed()
        self.assertFalse(action.isEnabled())
        window._pin(0, 1)
        window._pin(8, 2)
        self.assertTrue(action.isEnabled())

        times = [beat.time for beat in window.session.beats]
        action.trigger()
        self.assertEqual(window.session.pins, [])
        self.assertIsNone(window.session.fit)
        self.assertEqual([beat.time for beat in window.session.beats], times)
        self.assertTrue(all(beat.mark is None for beat in window.session.beats))
        self.assertEqual({kind for _, kind, _ in window.timeline.beats}, {"uncounted"})
        self.assertFalse(action.isEnabled())
        saved = window.project.stages["timing"]["beats"]
        self.assertTrue(all(len(beat) == 2 for beat in saved["beats"]))

    def test_separation_asks_once_and_runs_in_background(self):
        window = self.window
        runs = []
        window._run = lambda *args, **kwargs: runs.append((args, kwargs))
        self._mix_only(seconds=2.0)
        with patch("audio_to_midi.provision.missing", return_value=["demucs>=4.0.1"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as ask:
            window._separate()
        self.assertIn("First use", ask.call_args.args[2])
        self.assertEqual(runs, [])
        with patch("audio_to_midi.provision.missing", return_value=[]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as ask:
            window._separate()
        self.assertNotIn("First use", ask.call_args.args[2])
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0][1]["reports"])
        self.assertEqual(runs[0][1]["kind"], "separate")

    def test_chord_detection_offers_separation_without_current_stems(self):
        window = self.window
        mix_path = self._mix_only(seconds=4.0)
        runs = []
        window._run = lambda *args, **kwargs: runs.append((args, kwargs))
        buttons = QMessageBox.StandardButton
        for answer, separates, detects in ((buttons.Cancel, 0, 0), (buttons.No, 0, 1), (buttons.Yes, 1, 0)):
            with self.subTest(answer=answer), patch.object(window, "_separate") as separate, \
                    patch.object(QMessageBox, "question", return_value=answer) as ask:
                runs.clear()
                window._detect_chords()
                self.assertIn("Separate stems", ask.call_args.args[1])
                self.assertEqual(separate.call_count, separates)
                if separates:
                    separate.assert_called_with(then_detect_chords=True)
                self.assertEqual(len(runs), detects)
        add_stem(window.project, mix_path, "piano")
        with patch.object(QMessageBox, "question") as ask:
            runs.clear()
            window._detect_chords()
        ask.assert_not_called()
        self.assertEqual(len(runs), 1)
        # A key detected from the mix is re-judged from the stems; a key the user typed is kept.
        for source, expected in (("detected", "B"), ("user", "E")):
            with self.subTest(key_source=source):
                window.project.key, window.timing["key_source"] = "E", source
                runs.clear()
                window._detect_chords()
                runs[0][0][1](("B", []))
                self.assertEqual(window.project.key, expected)
                self.assertEqual("from E to B" in window.status.text(), expected == "B")

    def test_key_cqt_window_shows_band_traces_per_source(self):
        from audio_to_midi.key_view import KeyChromaDialog

        window = self.window
        mix_path = self._mix_only(seconds=4.0)
        add_stem(window.project, mix_path, "bass")
        window._update_actions()
        action = window.actions["key_chroma"]
        self.assertTrue(action.isEnabled())
        from PySide6.QtWidgets import QMenu

        menus = [m for m in action.associatedObjects() if isinstance(m, QMenu)]
        self.assertEqual([m.title() for m in menus], ["&View"])
        runs = []
        window._run = lambda *args, **kwargs: runs.append(args)
        cqt = np.zeros((616, 20), dtype=np.float32)
        for pitch in (40, 59, 64, 68, 83):
            cqt[(pitch - 21) * 7 + 5] = 1.0
        action.trigger()
        dialog = window._key_dialog
        self.assertIsInstance(dialog, KeyChromaDialog)
        self.assertEqual([dialog.source.itemText(i) for i in range(dialog.source.count())],
                         ["Key detection input", "Full mix", "Bass stem"])
        with patch("audio_to_midi.ui.harmony_cqt", return_value=(cqt, None, cqt, 0.01, 1.0)):
            work, accept = runs[-1][:2]
            accept(work(lambda: False))
        self.assertEqual(set(dialog.chart.profiles), {"Low", "Mid", "High", "All"})
        self.assertEqual(dialog.chart.profiles["All"].shape, (84,))
        self.assertEqual(dialog.chart.profiles["Low"].argmax(), 4 * 7 + 5)
        self.assertEqual(dialog.chart.keys["All"], "E")
        self.assertIn("E", dialog.message.text())
        self.assertFalse(dialog.chart.grab().isNull())
        dialog.shapes.setChecked(True)
        for name, vector in dialog.chart._shown().items():
            self.assertAlmostEqual(float(vector.sum()), 1.0, msg=name)
        self.assertFalse(dialog.chart.grab().isNull())
        dialog.source.setCurrentIndex(2)
        self.assertEqual(dialog.chart.profiles, {})
        with patch("audio_to_midi.ui.mix_cqt", return_value=(cqt, 0.01, 1.0)) as load:
            work, accept = runs[-1][:2]
            accept(work(lambda: False))
        self.assertEqual(load.call_args.args[0], window.project.tracks[0].audio_path)
        self.assertEqual(load.call_args.kwargs["bins_per_semitone"], 7)
        runs.clear()
        dialog.source.setCurrentIndex(0)
        self.assertEqual(runs, [], "results are cached per source")
        self.assertEqual(dialog.chart.keys["All"], "E")
        dialog.close()

    def test_notation_defaults_to_one_staff_and_stays_compact_when_window_grows(self):
        window = self.window
        window.show()
        self.app.processEvents()
        height = window.staff_panel.height()
        self.assertGreaterEqual(window.staff.height(), window.staff.minimumHeight())
        self.assertLessEqual(height, window.staff_panel.minimumSizeHint().height() + 4)
        roll_height = window.pages.height()
        window.resize(1600, 1100)
        self.app.processEvents()
        self.assertAlmostEqual(window.staff_panel.height(), height, delta=4)
        self.assertGreater(window.pages.height(), roll_height)
        window.track_splitter.setSizes([400, 300])
        self.app.processEvents()
        self.assertGreater(window.staff_panel.height(), height)

    def test_tempo_detection_uses_seven_bin_cqt_for_key(self):
        from audio_to_midi.beats import Beat

        window = self.window
        self._mix_only(seconds=4)
        runs = []
        window._run = lambda *args, **kwargs: runs.append(args)
        detection = SimpleNamespace(beats=[Beat(0, 1), Beat(.5, 1)], candidate_bpm=120, duration=4)
        cqt = np.zeros((616, 20), dtype=np.float32)
        for pitch in (40, 59, 64, 68, 83):
            cqt[(pitch - 21) * 7 + 1] = 1
        with patch("audio_to_midi.ui.beat_logic.detect", return_value=detection), \
                patch("audio_to_midi.spectrogram.cqt_image", return_value=cqt) as spectrum:
            window._detect()
            result, key = runs[0][0](lambda: False)
        self.assertIs(result, detection)
        self.assertEqual(key, "E")
        self.assertEqual(spectrum.call_args.kwargs["bins_per_semitone"], 7)

    def test_missing_model_installs_before_analysis(self):
        window = self.window
        runs = []
        window._run = lambda *args, **kwargs: runs.append((args, kwargs))
        track = self.track
        track.role, track.model = "vocals", "crepe_tiny"
        self.enterContext(patch.object(ProjectWindow, "active", property(lambda _: track)))
        with patch("audio_to_midi.provision.missing", return_value=["torchcrepe>=0.0.23"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as ask:
            window._analyze(False)
            self.assertEqual(ask.call_count, 1)
            window._analyze(False, auto=True)
            self.assertEqual(ask.call_count, 1, "declined installs are not re-offered automatically")
        self.assertEqual(runs, [])
        with patch("audio_to_midi.provision.missing", return_value=["torchcrepe>=0.0.23"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window._analyze(False)
            window._analyze(False, auto=True)
        self.assertEqual(len(runs), 1, "one install job, not one per navigation")
        self.assertEqual(runs[0][1]["kind"], "install")

    def test_timing_dialog_counts_the_meter_beat(self):
        from audio_to_midi.dialogs import TimingDialog

        dialog = TimingDialog(self.window, self.window.project.grid, self.window.project.key)
        dialog.bpm.setValue(120)
        dialog.denominator.setCurrentText("8")
        self.assertAlmostEqual(dialog.bpm.value(), 240)
        dialog.numerator.setValue(6)
        yes = patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes)
        with yes:
            self.window._apply_timing(dialog.values())
        grid = self.window.project.grid
        self.assertAlmostEqual(grid.bpm, 120)
        self.assertEqual((grid.numerator, grid.denominator), (6, 8))
        self.assertIn("240 BPM (1/8 = beat)", self.window.summary.text())
        self.assertIn("6/8", self.window.summary.text())
        dialog.bpm.setValue(90)
        with yes:
            self.window._apply_timing(dialog.values())
        self.assertAlmostEqual(self.window.project.grid.bpm, 45)
        self.assertEqual(self.window.timeline.end - self.window.timeline.start, 2 * F(3))
        dialog.close()

    def test_tap_downbeats_in_mix_view_pins_bars_and_sets_meter(self):
        from PySide6.QtWidgets import QInputDialog
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        played = []

        class FakePlayer:
            def play_audio(self, stereo, rate):
                played.append(len(stereo))

            def stop(self):
                played.append("stop")

            def close_port(self):
                pass

        window = self.window
        window.preview = FakePlayer()
        self._mix_only(seconds=40.0)
        window._apply_timing((120.0, 3, 4, 0.0, ""))
        # 4/4 at 120 BPM tracked in eighths; beat 1 of every bar is strongest.
        beats = [Beat(0.1 + 0.25 * i, 0.9 if i % 8 == 0 else 0.6) for i in range(160)]
        window.session = BeatSession(beats, 240.0, 40.0, 3, 4)
        window._session_changed()
        window._tap(1.0)  # remembered only while tapping is on: cleared when it starts
        window.actions["tap"].setChecked(True)
        window._toggle_tap(True)
        self.assertTrue(window.tapping)
        self.assertEqual(window.taps, [])
        self.assertGreater(next(n for n in played if n != "stop"), 300000)
        self.assertIsNotNone(window._now())
        for bar in range(8):
            window._tap(0.1 + 2.0 * bar + 0.08)
        self.assertEqual(len(window.timeline.taps), 8)
        window.actions["tap"].setChecked(False)
        with patch.object(QInputDialog, "getInt", return_value=(1, True)):
            window._toggle_tap(False)
        self.assertFalse(window.tapping)
        self.assertIn("stop", played)
        self.assertIsNone(window.timeline.playhead)
        session = window.session
        self.assertEqual((session.numerator, session.denominator), (4, 4))
        pinned = {b.time: b.mark for b in session.beats if b.pin is not None}
        self.assertEqual(pinned[0.1], (1, 1))
        self.assertEqual(pinned[14.1], (8, 1))
        grid = window.project.grid
        self.assertAlmostEqual(grid.bpm, 120, places=3)
        self.assertAlmostEqual(grid.offset_seconds, 0.1, places=6)
        self.assertEqual((grid.numerator, grid.denominator), (4, 4))
        self.assertIn("8 bars counted", window.status.text())
        self.assertRegex(window.status.text(), r"\b(7[5-9]|8[0-5]) ms late")

    def test_calibrated_taps_move_arrows_and_skip_automatic_second_correction(self):
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window = self.window
        self._mix_only(seconds=40)
        window.session = BeatSession([Beat(.1 + .25 * i, .9) for i in range(160)], 240, 40, 4, 4)
        window.tap_offset_seconds = .32
        for bar in range(8):
            with patch.object(window, "_now", return_value=.1 + 2 * bar + .32):
                window._tap()
        np.testing.assert_allclose(window.timeline.taps, [.1 + 2 * bar for bar in range(8)])
        with patch("audio_to_midi.ui.QInputDialog.getInt", return_value=(1, True)), \
                patch("audio_to_midi.beats._tap_lag", side_effect=AssertionError("double correction")):
            window._finish_taps()
        self.assertEqual(window.session.beats[0].mark, (1, 1))
        self.assertEqual(window.session.beats[56].mark, (8, 1))
        self.assertIn("+320 ms", window.status.text())

    def test_space_key_records_tap_on_press_and_ignores_keyboard_repeat(self):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtTest import QTest

        window = self.window
        self._mix_only(seconds=40)
        window.actions["tap"].setChecked(True)
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        self.assertFalse(window.shortcuts["Space"].autoRepeat())
        with patch.object(window, "_now", return_value=1.25):
            QTest.keyPress(window.timeline, Qt.Key.Key_Space)
        self.assertEqual(window.taps, [1.25])
        self.assertEqual(window.timeline.taps, [1.25])
        repeated = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", True)
        with patch.object(window, "_now", return_value=1.75):
            self.app.sendEvent(window.timeline, repeated)
        self.assertEqual(window.taps, [1.25])
        QTest.keyRelease(window.timeline, Qt.Key.Key_Space)
        window.actions["tap"].setChecked(False)

    def test_tapping_calibration_save_cancel_reset_and_reload_settings(self):
        from audio_to_midi.dialogs import TappingCalibrationDialog

        window = self.window
        action = window.actions["calibrate_tapping"]
        self.assertTrue(action.isEnabled())
        with patch("audio_to_midi.ui.TappingCalibrationDialog") as dialog:
            dialog.DialogCode = TappingCalibrationDialog.DialogCode
            dialog.return_value.exec.return_value = dialog.DialogCode.Accepted
            dialog.return_value.offset_seconds = .32
            action.trigger()
        self.assertEqual(window.tap_offset_seconds, .32)
        self.assertEqual(float(window.settings.value("timing/tap_offset_ms")), 320)
        reopened = ProjectWindow()
        self.assertEqual(reopened.tap_offset_seconds, .32)
        reopened.close()
        reopened.deleteLater()
        with patch("audio_to_midi.ui.TappingCalibrationDialog") as dialog:
            dialog.DialogCode = TappingCalibrationDialog.DialogCode
            dialog.return_value.exec.return_value = dialog.DialogCode.Rejected
            dialog.return_value.offset_seconds = .1
            window._calibrate_tapping()
        self.assertEqual(window.tap_offset_seconds, .32)
        with patch("audio_to_midi.ui.TappingCalibrationDialog") as dialog:
            dialog.DialogCode = TappingCalibrationDialog.DialogCode
            dialog.return_value.exec.return_value = dialog.DialogCode.Accepted
            dialog.return_value.offset_seconds = None
            window._calibrate_tapping()
        self.assertIsNone(window.tap_offset_seconds)
        self.assertFalse(window.settings.contains("timing/tap_offset_ms"))
        window.actions["tap"].setChecked(True)
        window._update_actions()
        self.assertFalse(action.isEnabled())
        window.actions["tap"].setChecked(False)

    def test_tapping_calibration_dialog_measures_stops_and_does_not_modify_project(self):
        from PySide6.QtWidgets import QDialogButtonBox
        from unittest.mock import Mock
        from audio_to_midi.dialogs import TappingCalibrationDialog

        window = self.window
        window.preview = Mock()
        project = window.project
        dialog = TappingCalibrationDialog(window)
        self.addCleanup(dialog.close)
        save = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.assertFalse(save.isEnabled())
        with patch("audio_to_midi.dialogs.time.monotonic", return_value=100):
            dialog._start()
        window.preview.play_audio.assert_called_once()
        with patch("audio_to_midi.dialogs.time.monotonic", return_value=101.32):
            dialog._tap()
        self.assertEqual(dialog.taps, [])
        for downbeat in dialog.downbeats:
            with patch("audio_to_midi.dialogs.time.monotonic", return_value=100 + downbeat + .32):
                dialog._tap()
        dialog._finish()
        self.assertAlmostEqual(dialog.offset_seconds, .32)
        self.assertTrue(save.isEnabled())
        self.assertFalse(dialog.timer.isActive())
        self.assertIsNone(dialog.started)
        window.preview.stop.assert_called_once()
        self.assertIs(window.project, project)
        self.assertIsNone(window.tap_offset_seconds)
        dialog._start()
        self.assertFalse(save.isEnabled())
        dialog.reject()
        self.assertIsNone(dialog.started)
        self.assertFalse(dialog.timer.isActive())
        self.assertEqual(window.preview.stop.call_count, 2)

    def test_calibration_dialog_failed_retry_and_uncorrected_mode(self):
        from PySide6.QtWidgets import QDialogButtonBox
        from unittest.mock import Mock
        from audio_to_midi.dialogs import TappingCalibrationDialog

        window = self.window
        window.preview = Mock()
        dialog = TappingCalibrationDialog(window)
        self.addCleanup(dialog.close)
        save = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        dialog._start()
        dialog.taps = list(dialog.downbeats + .1)
        dialog._finish()
        self.assertTrue(save.isEnabled())
        dialog._start()
        dialog.taps = [float(dialog.downbeats[0] + .1)]
        dialog._finish()
        self.assertFalse(save.isEnabled())
        self.assertIn("at least six", dialog.status.text())
        dialog.uncorrected.click()
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
        self.assertEqual(dialog.offset_seconds, 0)

        reset = TappingCalibrationDialog(window)
        reset.offset_seconds = .32
        reset.reset.click()
        self.assertIsNone(reset.offset_seconds)
        self.assertEqual(reset.result(), reset.DialogCode.Accepted)
        reset.close()

    def test_calibration_playback_failure_is_visible_and_does_not_start_clock(self):
        from unittest.mock import Mock
        from audio_to_midi.dialogs import TappingCalibrationDialog

        self.window.preview = Mock()
        self.window.preview.play_audio.side_effect = RuntimeError("Device unavailable")
        dialog = TappingCalibrationDialog(self.window)
        self.addCleanup(dialog.close)
        dialog._start()
        self.assertIn("Device unavailable", dialog.status.text())
        self.assertIsNone(dialog.started)
        self.assertFalse(dialog.timer.isActive())

    def test_chords_view_does_not_offer_model_selection(self):
        from PySide6.QtCore import QSettings

        window = self.window
        window.settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        self._mix_only(seconds=2.0)
        window.tracks.setCurrentIndex(window.tracks.findData("__chords__"))
        self.assertFalse(hasattr(window, "models"))
        self.assertNotIn("chord_btc", window.actions)
        self.assertEqual(window.chord_model, "template")
        self.wait_idle()

    def test_chords_view_edits_with_undo(self):
        from audio_to_midi.domain import ChordSegment

        window = self.window
        self._mix_only(seconds=2.0)
        window.project.chords = [ChordSegment(F(0), F(4), "C"), ChordSegment(F(4), F(8), "G")]
        window.tracks.setCurrentIndex(window.tracks.findData("__chords__"))
        self.assertIs(window.pages.currentWidget(), window.chord_view)
        self.wait_idle()
        self.assertIsNotNone(window.chord_view.cqt)
        window.chord_view.set_symbol(0, "Am")
        self.assertEqual([c.symbol for c in window.project.chords], ["Am", "G"])
        window._undo()
        self.assertEqual([c.symbol for c in window.project.chords], ["C", "G"])
        window._redo()
        self.assertEqual(window.project.chords[0].symbol, "Am")
        self.assertTrue(window.actions["export_xml"].isEnabled())
        window.resize(1200, 800)
        window.show()
        self.app.processEvents()
        self.assertFalse(window.grab().toImage().isNull())

    def test_clicking_chroma_rows_adds_and_removes_chord_tones(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.domain import ChordSegment

        window = self.window
        self._mix_only(seconds=2.0)
        window.project.chords = [ChordSegment(F(0), F(4), "C"), ChordSegment(F(4), F(8), "N.C.")]
        window.tracks.setCurrentIndex(window.tracks.findData("__chords__"))
        self.wait_idle()
        window.resize(1200, 800)
        window.show()
        self.app.processEvents()
        view = window.chord_view
        view.start, view.end = F(0), F(8)

        def click(beat, pc, button=Qt.MouseButton.LeftButton):
            y = view._chroma_top() + (11 - pc + 0.5) * view._row_height()
            QTest.mouseClick(view, button, Qt.KeyboardModifier.NoModifier, QPoint(round(view._x(F(beat))), round(y)))
            return [c.symbol for c in window.project.chords]

        self.assertEqual(click(1, 10), ["C7", "N.C."])
        self.assertEqual(window.project.chords[0].source, "authored")
        self.assertEqual(click(1, 4, Qt.MouseButton.RightButton), ["Cm7", "N.C."])
        self.assertEqual(click(1, 10, Qt.MouseButton.RightButton), ["Cm", "N.C."])
        self.assertEqual(click(1, 0, Qt.MouseButton.RightButton), ["Eb", "N.C."])
        self.assertEqual(click(1, 4, Qt.MouseButton.RightButton), ["Eb", "N.C."])  # E not in Eb: no change
        self.assertEqual(click(5, 9), ["Eb", "A"])
        window._undo()
        self.assertEqual([c.symbol for c in window.project.chords], ["Eb", "N.C."])
        view = self.window.chord_view
        view.project = self.window.project
        view.cqt = np.zeros((88, 100), dtype=np.float32)
        view.cqt[66 - 21] = 1.0
        view.cqt[65 - 21] = 0.9
        view.cqt[67 - 21] = 0.9
        view.frame_seconds = 0.01
        self.assertIsNotNone(view._chroma_image())
        self.assertEqual(int(view._image_buffer[11 - 6, 0, 0]), 250)
        self.assertEqual(int(view._image_buffer[11 - 5, 0, 0]), 20)
        self.assertEqual(int(view._image_buffer[11 - 7, 0, 0]), 20)

    def test_chroma_display_is_scaled_to_the_whole_song(self):
        view = self.window.chord_view
        view.project = self.window.project
        view.cqt = np.zeros((88, 200), dtype=np.float32)
        view.cqt[60 - 21, :100] = 1.0  # loud C for the first half
        view.cqt[60 - 21, 100:] = 1 - 40 / 60  # same C, 40 dB quieter
        view.frame_seconds = 0.01
        view.start, view.end = F(0), F(4)  # 0-2 s at 120 BPM
        view._chroma_image()
        loud = int(view._image_buffer[11, :, 0].max())
        quiet = int(view._image_buffer[11, 110:, 0].max())
        self.assertEqual(loud, 250)
        self.assertLess(quiet, 30)

    def test_zoom_buttons_and_song_scaled_piano_roll_spectrum(self):
        window = self.window
        rate = 8000
        seconds = np.arange(rate * 4) / rate
        loud = np.sin(2 * np.pi * 220 * seconds) * .5
        mix_path = self.root / "mix.wav"
        sf.write(mix_path, np.concatenate([loud, loud * 10 ** (-40 / 20)]), rate)
        window.project.tracks.clear()
        window.folder = self.root / "project"
        window.folder.mkdir()
        with patch.object(window, "_detect"):
            window._set_mix(mix_path)
        self.wait_cqt()
        loud_red = int(window.timeline._cqt_buffer[..., 0].max())
        window._navigate(1)
        window._navigate(1)  # two half-screen steps: bars 3-4, the quiet half
        quiet_red = int(window.timeline._cqt_buffer[..., 0].max())
        self.assertGreater(loud_red, 200)
        self.assertLess(quiet_red, 60)

        self.assertEqual(window.zoom_label.text(), "2 bars/screen")
        window.actions["zoom_out"].trigger()
        self.assertEqual(window.bars, 4)
        self.assertEqual(window.timeline.end - window.timeline.start, 4 * window.project.grid.bar_beats)
        self.assertEqual(window.zoom_label.text(), "4 bars/screen")
        for _ in range(5):
            window.actions["zoom_in"].trigger()
        self.assertEqual(window.bars, 1)
        self.assertFalse(window.actions["zoom_in"].isEnabled())
        self.assertTrue(window.actions["zoom_out"].isEnabled())

    def test_legacy_chord_preference_downloads_btc_and_routes_detection(self):
        from PySide6.QtCore import QSettings
        from audio_to_midi import provision

        window = self.window
        window.settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        self._mix_only(seconds=2.0)
        self.assertEqual(window.chord_model, "template")
        window.settings.setValue("chords/model", "btc")
        self.assertEqual(window.chord_model, "btc")
        self.assertEqual(window.settings.value("chords/model"), "btc")

        with patch.object(provision, "missing", return_value=["BTC chord weights (~12 MB)"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as asked, \
                patch.object(window, "_run") as run:
            window._detect_chords()
        self.assertIn("12 MB", asked.call_args.args[2])
        run.assert_not_called()

        with patch.object(provision, "missing", return_value=["BTC chord weights (~12 MB)"]), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
                patch.object(window, "_run") as run:
            window._detect_chords()
        self.assertEqual(run.call_args.kwargs["kind"], "install")
        with patch.object(provision, "ensure") as ensure:
            run.call_args.args[0](lambda: False, lambda text: None)
        self.assertEqual(ensure.call_args.args[0], "btc")
        self.assertNotIn("btc", window._installing)

        with patch.object(provision, "missing", return_value=[]), patch.object(window, "_run") as run, \
                patch("audio_to_midi.ui.analyze_harmony", return_value=("C", [])) as analyze:
            window._detect_chords()
            run.call_args.args[0](lambda: False)
        self.assertEqual(analyze.call_args.args[2], "btc")
        self.assertIn("BTC", run.call_args.kwargs["message"])

    def test_chord_detection_rejects_results_after_newer_edits(self):
        from audio_to_midi.domain import ChordSegment

        window = self.window
        self._mix_only(seconds=2.0)
        window.project.chords = [ChordSegment(F(0), F(4), "C")]
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            with patch.object(window, "_run") as run:
                window._detect_chords()
        callback = run.call_args.args[1]
        with patch("audio_to_midi.ui.mark_project_edited"):
            window._set_chords([ChordSegment(F(0), F(4), "Am", source="authored")])
        callback(("G", [ChordSegment(F(0), F(4), "G")]))
        self.assertEqual([c.symbol for c in window.project.chords], ["Am"])
        self.assertIn("changed", window.status.text())

    def test_clear_track_is_undoable(self):
        self.window._add_note(F(0), 60)
        self.window._onset(F(1), True)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window._clear_track()
        self.assertEqual(self.track.notes.resolved(), [])
        self.assertEqual(self.track.notes.onsets, [])
        self.window._undo()
        self.assertEqual(len(self.track.notes.resolved()), 1)

    def test_right_click_menu_rests_a_beat(self):
        from PySide6.QtWidgets import QMenu

        self.window._add_note(F(0), 60, F(4))
        chosen = []

        def pick_first(menu, at):
            self.assertIsInstance(menu, QMenu)
            action = menu.actions()[0]
            chosen.append(action.text())
            action.trigger()

        with patch.object(self.window, "_popup", pick_first):
            self.window._roll_menu(F(5, 4), None)
        self.assertEqual(chosen, ["Rest for this beat"])
        self.assertEqual([(n.start, n.end) for n in self.track.notes.resolved()], [(F(0), F(1)), (F(2), F(4))])

    def test_release_edit_preserves_later_same_pitch_note(self):
        self.window._add_note(F(0), 60)
        self.window._add_note(F(2), 60)
        first = self.window._rows[0]
        self.window._edit_note(first, 1, "1", "4", 60, first.velocity)
        self.assertEqual([(n.start, n.end) for n in self.track.notes.resolved()], [
            (F(0), F(2)), (F(2), F(3)),
        ])

    def test_piano_roll_mouse_editing_and_cqt_background(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        self.assertEqual((timeline.low, timeline.high), (28, 67))
        self.wait_cqt()
        self.assertEqual(timeline.cqt.height(), 264)

        def point(beat, pitch):
            return QPoint(round(timeline._x(F(beat))), round(timeline._y(pitch) + timeline._row_height() / 2))

        left, right = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        none = Qt.KeyboardModifier.NoModifier
        QTest.mouseClick(timeline, left, none, point(F(9, 8), 48))
        self.assertEqual([(n.start, n.end, n.pitch) for n in self.track.notes.resolved()], [(F(1), F(2), 48)])
        self.assertEqual(timeline.selected.pitch, 48)

        QTest.mousePress(timeline, left, none, point(F(1, 8), 50))
        QTest.mouseMove(timeline, point(F(3), 50))
        QTest.mouseRelease(timeline, left, none, point(F(3), 50))
        self.assertIn((F(0), F(3), 50), [(n.start, n.end, n.pitch) for n in self.track.notes.resolved()])

        edge = point(2, 48) - QPoint(2, 0)
        QTest.mousePress(timeline, left, none, edge)
        QTest.mouseMove(timeline, point(F(7, 2), 48))
        QTest.mouseRelease(timeline, left, none, point(F(7, 2), 48))
        self.assertIn((F(1), F(7, 2), 48), [(n.start, n.end, n.pitch) for n in self.track.notes.resolved()])

        with patch.object(window, "_popup", side_effect=lambda menu, _: menu.actions()[0].trigger()):
            QTest.mouseClick(timeline, right, none, point(F(3, 2), 48))
        self.assertEqual([(n.start, n.end, n.pitch) for n in self.track.notes.resolved()], [(F(0), F(3), 50)])
        window._undo()
        self.assertIn((F(1), F(7, 2), 48), [(n.start, n.end, n.pitch) for n in self.track.notes.resolved()])

        QTest.mouseClick(timeline, left, none, QPoint(round(timeline._x(F(2))), timeline.LANE_TOP + 28))
        self.assertIn(F(2), self.track.notes.onsets)

    def test_new_note_dropdown_controls_clicks_and_restores_saved_selection(self):
        from PySide6.QtCore import QPointF

        window, timeline = self.window, self.window.timeline
        timeline.resize(1400, 400)
        self.assertEqual(window.note_length_choice.currentData(), F(1))
        self.assertEqual(
            [window.note_length_choice.itemText(index) for index in range(16)],
            ["1/16", "1/8", "3/16", "1/4", "5/16", "3/8", "7/16", "1/2",
             "9/16", "5/8", "11/16", "3/4", "13/16", "7/8", "15/16", "1"],
        )
        with patch.object(window, "_audition"):
            for index in range(16):
                with self.subTest(sixteenths=index + 1):
                    window.note_length_choice.setCurrentIndex(index)
                    pitch = 40 + index
                    event = SimpleNamespace(
                        position=lambda: QPointF(
                            timeline._x(F(0)),
                            timeline._y(pitch) + timeline._row_height() / 2,
                        ),
                        button=lambda: Qt.MouseButton.LeftButton,
                    )
                    timeline.mousePressEvent(event)
                    timeline.mouseReleaseEvent(event)
                    note = next(n for n in self.track.notes.resolved() if n.pitch == pitch)
                    self.assertEqual(note.end - note.start, F(index + 1, 4))
            window.note_length_choice.setCurrentIndex(0)
            window._add_note(F(1), 60)
        self.assertEqual(timeline.selected.end, F(5, 4))
        restored = ProjectWindow()
        try:
            self.assertEqual(restored.note_length_choice.currentData(), F(1, 4))
            self.assertEqual(restored.timeline.note_length, F(1, 4))
        finally:
            restored.close()
            restored.deleteLater()

    def test_selected_click_length_still_clamps_to_audio_and_next_same_pitch(self):
        window = self.window
        window.note_length_choice.setCurrentIndex(15)
        self.track.notes.generated = [Note("later", F(2), F(3), 60)]
        window._refresh()
        with patch.object(window, "_audition"):
            window._add_note(F(0), 60)
            self.assertEqual(window.timeline.selected.end, F(2))
            window._add_note(F(3), 62)
            self.assertEqual(window.timeline.selected.end, F(4))

    def test_note_body_drag_persists_and_is_a_single_undoable_edit(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from audio_to_midi.storage import load_project, save_project

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        original = Note("ai", F(0), F(1), 48, 83, lyric="hello")
        untouched = Note("other", F(2), F(3), 55)
        self.track.notes.generated = [original, untouched]
        window._refresh()

        def point(beat, pitch):
            return QPoint(
                round(timeline._x(beat)), round(timeline._y(pitch) + timeline._row_height() / 2),
            )

        history = len(window._history.get(self.track.id, []))
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        with patch.object(window, "_audition"):
            QTest.mousePress(timeline, left, none, point(F(1, 2), 48))
            QTest.mouseMove(timeline, point(F(3, 2), 50))
            self.assertEqual(self.track.notes.resolved(), [original, untouched])
            QTest.mouseRelease(timeline, left, none, point(F(3, 2), 50))
        moved = timeline.selected
        self.assertEqual((moved.start, moved.end, moved.pitch, moved.velocity, moved.lyric, moved.source),
                         (F(1), F(2), 50, 83, "hello", "authored"))
        self.assertEqual(self.track.notes.resolved(), [moved, untouched])
        self.assertEqual(len(window._history[self.track.id]), history + 1)
        save_project(window.project, self.root / "drag-project")
        self.assertEqual(load_project(self.root / "drag-project").track(self.track.id).notes.resolved(),
                         [moved, untouched])
        window._undo()
        self.assertEqual(self.track.notes.resolved(), [original, untouched])
        window._redo()
        self.assertEqual(self.track.notes.resolved(), [moved, untouched])

    def test_dragged_note_ends_use_half_grid_and_preserve_adjacent_notes(self):
        from dataclasses import replace
        from PySide6.QtCore import QPointF, Qt

        window, timeline = self.window, self.window.timeline
        timeline.resize(1400, 400)

        def event(beat, pitch=48):
            return SimpleNamespace(
                position=lambda: QPointF(timeline._x(beat), timeline._y(pitch) + timeline._row_height() / 2),
                button=lambda: Qt.MouseButton.LeftButton,
            )

        for step in (F(1, 4), F(1, 3)):
            with self.subTest(step=step):
                window.project.grid = replace(window.project.grid, subdivision=step)
                self.track.notes = type(self.track.notes)()
                window._add_note(F(0), 48, step * 4)
                window._add_note(step * 4, 48, step * 6)
                for end in (step * F(7, 2), step * 4, step / 2):
                    first = window._rows[0]
                    press = event(first.end)
                    edge = press.position() - QPointF(2, 0)
                    press.position = lambda: edge
                    timeline.mousePressEvent(press)
                    self.assertEqual(timeline._drag["kind"], "resize")
                    timeline.mouseMoveEvent(event(end if end > step / 2 else F(0)))
                    self.assertEqual(timeline._drag["end"], end)
                    timeline.mouseReleaseEvent(event(end))
                    self.assertEqual([(n.start, n.end) for n in self.track.notes.resolved()],
                                     [(F(0), end), (step * 4, step * 6)])
                    window._undo()
                    self.assertEqual(window._rows[0].end, first.end)
                    window._redo()
                    self.assertEqual(window._rows[0].end, end)

                timeline.mousePressEvent(event(step / 3, 50))
                timeline.mouseMoveEvent(event(step * F(5, 2), 50))
                timeline.mouseReleaseEvent(event(step * F(5, 2), 50))
                drawn = next(n for n in self.track.notes.resolved() if n.pitch == 50)
                self.assertEqual((drawn.start, drawn.end), (F(0), step * F(5, 2)))

    def test_info_editor_accepts_half_grid_ends_but_not_half_grid_starts(self):
        step = self.window.project.grid.subdivision
        self.window._add_note(F(0), 60)
        note = self.window._rows[0]
        self.window._edit_note(note, 1, "1", str(step * F(7, 2)), 60, note.velocity)
        edited = self.window._rows[0]
        self.assertEqual((edited.start, edited.end), (F(0), step * F(7, 2)))
        with self.assertRaisesRegex(ValueError, "Start must fit"):
            self.window._edit_note(edited, 1, str(1 + step / 2), "1", 60, edited.velocity)
        with self.assertRaisesRegex(ValueError, "note end must fit"):
            self.window._edit_note(edited, 1, "1", str(step / 3), 60, edited.velocity)

    def test_no_note_table_hover_shows_note_stats(self):
        from audio_to_midi.timeline import note_summary

        self.assertFalse(hasattr(self.window, "table"))
        self.assertIs(self.window.pages.widget(0), self.window.timeline)
        self.window._add_note(F(5, 2), 63)
        note = self.window._rows[0]
        self.assertEqual(note_summary(self.window.project, note),
                         f"Eb4 (63) \u00b7 bar 1, beat 3 1/2 \u00b7 1 beat (quarter) \u00b7 velocity {note.velocity}")

    def test_context_info_edits_and_deletes_a_clicked_note(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.dialogs import NoteInfoDialog

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        window._add_note(F(1), 48)
        at = QPoint(round(timeline._x(F(3, 2))), round(timeline._y(48) + timeline._row_height() / 2))
        right, none = Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier

        def edit(dialog):
            self.assertEqual((dialog.bar.value(), dialog.beat.text(), dialog.length.text(), dialog.pitch.text()),
                             (1, "2", "1", "C3 (48)"))
            dialog.beat.setText("1 1/4")
            dialog.length.setText("1/2")
            dialog.pitch.setText("Eb3")
            return NoteInfoDialog.DialogCode.Accepted

        with patch.object(NoteInfoDialog, "exec", edit), \
                patch.object(window, "_popup", side_effect=lambda menu, _: next(
                    action for action in menu.actions() if action.text() == "Info...").trigger()):
            QTest.mouseClick(timeline, right, none, at)
        self.assertEqual([(n.start, n.end, n.pitch) for n in self.track.notes.resolved()], [(F(1, 4), F(3, 4), 51)])

        def delete(dialog):
            dialog._delete()
            return NoteInfoDialog.DialogCode.Accepted

        with patch.object(NoteInfoDialog, "exec", delete):
            window._note_info(window._rows[0])
        self.assertEqual(self.track.notes.resolved(), [])

    def test_info_right_click_pins_exact_audio_position_in_every_part(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        for role in ("bass", "drums", "vocals", "piano", "guitar", "other"):
            with self.subTest(role=role):
                track = self.track if role == "bass" else add_stem(window.project, self.wav, role)
                window._sync_tracks()
                window.tracks.setCurrentIndex(window.tracks.findData(track.id))
                window.session = BeatSession([Beat(i * .5, .9) for i in range(4)], 120, 2)
                window._session_changed()
                pitch = 36 if role == "drums" else 60
                track.notes.author(F(1), F(2), pitch, 90)
                window._refresh()
                before = deepcopy(track.notes)
                at = QPoint(round(timeline._x(F(6, 5))),
                            round(timeline._y(pitch) + timeline._row_height() / 2))
                seconds = timeline._seconds(at.x())
                self.assertGreater(abs(seconds - .5), .05)
                menus = []
                with patch.object(window, "_popup", side_effect=lambda menu, _: menus.append(menu)):
                    QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
                self.assertEqual(track.notes, before, "opening Info context must not delete or confirm")
                actions = {action.text(): action for action in menus[0].actions()}
                self.assertIn("Info...", actions)
                self.assertIn("Delete", actions)
                self.assertIn("Downbeat of bar...", actions)
                next(action for text, action in actions.items() if text.startswith("Downbeat of bar ")).trigger()
                pin = window.session.pins[0]
                self.assertAlmostEqual(pin.time, seconds, places=9)
                self.assertNotAlmostEqual(pin.time, .5, places=2)
                self.assertEqual(track.notes, before)
                self.assertEqual(timeline.beats, window._lane_beats())
                self.assertIn([seconds, 1.0, *pin.mark], window.project.stages["timing"]["beats"]["beats"])
                bar = pin.mark[0]
                self.assertAlmostEqual(float(window.project.grid.seconds_to_beat(seconds)), (bar - 1) * 4,
                                       delta=2e-6)
                # The persisted shared session retains exact click timing.
                restored = BeatSession.from_json(window.project.stages["timing"]["beats"], 4, 4)
                self.assertAlmostEqual(restored.pins[0].time, seconds, places=9)

    def test_info_context_waveform_spectrum_and_empty_roll_do_not_edit_onsets(self):
        from PySide6.QtCore import QPointF, QPoint, Qt
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window, timeline = self.window, self.window.timeline
        drums = add_stem(window.project, self.wav, "drums")
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        window.session = BeatSession([Beat(i * .5, .9) for i in range(4)], 120, 2)
        window._session_changed()
        before = deepcopy(drums.notes)
        for y in (timeline.LANE_TOP + 10, timeline.ROLL_TOP + 10, timeline._rows_top() + 10):
            x = timeline._x_seconds(.61)
            event = SimpleNamespace(position=lambda: QPointF(x, y),
                                    globalPosition=lambda: QPointF(10, 10),
                                    button=lambda: Qt.MouseButton.RightButton)
            with patch.object(window, "_popup") as popup:
                timeline.mousePressEvent(event)
            texts = [action.text() for action in popup.call_args.args[0].actions()]
            self.assertIn("Downbeat of bar...", texts)
            self.assertNotIn("Delete", texts)
            self.assertEqual("Rest for this beat" in texts, y >= timeline._rows_top())
        self.assertEqual(drums.notes, before)
        # Selecting a detected beat must not teach an onset boundary.
        with patch.object(window, "_onset") as onset:
            timeline.mousePressEvent(SimpleNamespace(
                position=lambda: QPointF(timeline._x_seconds(.5), timeline.LANE_TOP + 10),
                globalPosition=lambda: QPointF(10, 10), button=lambda: Qt.MouseButton.LeftButton))
        onset.assert_not_called()
        self.assertEqual(timeline.selected_beat, .5)
        self.assertTrue(window.shortcuts["D"].isEnabled())
        window._pin_selected()
        with patch.object(window, "_popup") as popup:
            window._info_menu(.5, None, QPoint())
        actions = {a.text(): a for a in popup.call_args.args[0].actions()}
        self.assertIn("Unpin", actions)
        self.assertIn("Remove this beat", actions)
        self.assertIn("Clear all pins", actions)
        actions["Unpin"].trigger()
        self.assertEqual(window.session.pins, [])
        self.assertEqual(timeline.beats, window._lane_beats())
        self.assertTrue(window.shortcuts["D"].isEnabled())

    def test_context_note_actions_without_detected_beats(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        window, timeline = self.window, self.window.timeline
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        window._add_note(F(1), 48)
        at = QPoint(round(timeline._x(F(3, 2))), round(timeline._y(48) + timeline._row_height() / 2))
        with patch.object(window, "_popup") as popup:
            QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
        actions = {a.text(): a for a in popup.call_args.args[0].actions()}
        self.assertEqual(len(self.track.notes.resolved()), 1)
        self.assertFalse(actions["Detect beats first (Edit > Detect tempo, meter, and key)"].isEnabled())
        with patch.object(window, "_note_info") as info:
            actions["Info..."].trigger()
        info.assert_called_once_with(window._rows[0])
        actions["Delete"].trigger()
        self.assertEqual(self.track.notes.resolved(), [])
        window._undo()
        with patch.object(window, "_popup") as popup:
            QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
        self.assertEqual(len(self.track.notes.resolved()), 1)
        next(a for a in popup.call_args.args[0].actions() if a.text() == "Delete").trigger()
        self.assertEqual(self.track.notes.resolved(), [])

    def test_info_exact_pin_cancel_and_invalid_pin_leave_no_new_beat(self):
        from audio_to_midi.beats import Beat
        from audio_to_midi.timing import BeatSession

        window = self.window
        window.session = BeatSession([Beat(i * .5, .9) for i in range(4)], 120, 2)
        window._session_changed()
        window._pin(0, 1)
        before = window.session.to_json()
        with patch("audio_to_midi.ui.QInputDialog.getInt", return_value=(2, False)):
            window._pin_at_ask(.61, 2)
        self.assertEqual(window.session.to_json(), before)
        with self.assertRaisesRegex(ValueError, "already pinned"):
            window._pin_at(.61, 1)
        self.assertEqual(window.session.to_json(), before)
        self.assertEqual(window.project.stages["timing"]["beats"], before)
        with patch("audio_to_midi.ui.QInputDialog.getInt", return_value=(2, True)):
            window._pin_at_ask(.61, 2)
        self.assertAlmostEqual(window.session.pins[-1].time, .61)
        with patch.object(window, "_popup") as popup:
            window._info_menu(.61, None, None)
        actions = {a.text(): a for a in popup.call_args.args[0].actions()}
        actions["Remove this beat"].trigger()
        self.assertEqual(window.session.to_json(), before)
        with patch.object(window, "_popup") as popup:
            window._info_menu(.000001, None, None)
        actions = {a.text(): a for a in popup.call_args.args[0].actions()}
        self.assertIn("Unpin nearby beat", actions)
        self.assertIn("Remove nearby beat", actions)
        actions["Unpin nearby beat"].trigger()
        with patch("audio_to_midi.ui.QInputDialog.getInt", return_value=(1, True)):
            actions["Downbeat of bar..."].trigger()
        self.assertEqual(window.session.pins[0].time, .000001,
                         "even a subpixel offset must not snap to a nearby beat")

    def test_drum_track_shows_adtof_lanes_under_half_spectrum(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from audio_to_midi.dialogs import NoteInfoDialog
        from audio_to_midi.timeline import DRUM_LANES, note_summary

        window, timeline = self.window, self.window.timeline
        drums = add_stem(window.project, self.wav, "drums")
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        self.assertTrue(timeline.drums)
        self.assertEqual([name for name, _ in DRUM_LANES], ["Cymbal", "Hi-hat", "Tom", "Snare", "Kick"])
        middle = (timeline.ROLL_TOP + timeline._roll_bottom()) / 2
        self.assertAlmostEqual(timeline._rows_top(), middle)
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

        def lane_y(lane):
            return round(middle + (lane + 0.5) * timeline._row_height())

        QTest.mouseClick(timeline, left, none, QPoint(round(timeline._x(F(1, 8))), lane_y(4)))
        QTest.mouseClick(timeline, left, none, QPoint(round(timeline._x(F(9, 8))), lane_y(1)))
        QTest.mouseClick(timeline, left, none, QPoint(round(timeline._x(F(9, 8))), round(middle - 20)))
        self.assertEqual(sorted(n.pitch for n in drums.notes.resolved()), [36, 42])
        drums.notes.author(F(2), F(3), 46)
        window._refresh()
        open_hat = next(n for n in window._rows if n.pitch == 46)
        self.assertTrue(note_summary(window.project, open_hat, drums=True, track=drums).startswith("Open Hi-Hat (46)"))
        timeline._sync_drum_scroll()
        timeline.drum_scroll.setValue(timeline._lane(46))
        open_y = timeline._y(46) + timeline._row_height() / 2
        self.assertIs(timeline._hit(timeline._x(F(5, 2)), open_y)[0], open_hat)
        self.assertNotEqual(timeline._lane(42), timeline._lane(46))
        dialog = NoteInfoDialog(window, window.project, open_hat, drums=True, track=drums)
        self.assertEqual(dialog.pitch_value(), 46, "opening Info preserves the exact drum pitch")
        dialog.pitch.setCurrentIndex(0)
        self.assertEqual(dialog.pitch_value(), 49)
        dialog.close()
        self.assertFalse(window.grab().toImage().isNull())

    def test_drum_headers_reorder_insert_and_choose_outputs(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from audio_to_midi.drum_lanes import lanes_for

        window, timeline = self.window, self.window.timeline
        drums = add_stem(window.project, self.wav, "drums")
        drums.notes.author(F(0), F(1, 4), 49)
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        window.resize(1280, 1100)
        window.show()
        self.app.processEvents()
        left, right, none = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier

        def header(row):
            return QPoint(20, round(timeline._rows_top() + (row + .5) * timeline._row_height()))

        before = lanes_for(drums)
        QTest.mousePress(timeline, left, none, header(0))
        QTest.mouseMove(timeline, header(2))
        QTest.mouseRelease(timeline, left, none, header(2))
        self.assertEqual([lane.id for lane in lanes_for(drums)], ["hihat", "tom", "cymbal", "snare", "kick"])
        self.assertEqual(drums.notes.authored[0].pitch, 49)
        window._undo()
        self.assertEqual(lanes_for(drums), before)
        window._redo()

        QTest.mouseMove(timeline, header(2))
        self.assertEqual(timeline._hovered_lane, "cymbal")
        with patch.object(timeline.drum_choice, "showPopup"):
            QTest.mouseClick(timeline, left, none, header(2))
        choice = timeline.drum_choice
        self.assertEqual(choice.currentData(), 49)
        occupied = choice.model().item(choice.findData(38))
        self.assertFalse(occupied.font().italic())
        self.assertFalse(occupied.flags() & Qt.ItemFlag.ItemIsEnabled)
        current = choice.model().item(choice.currentIndex())
        self.assertTrue(current.font().bold())
        self.assertFalse(current.font().italic())
        index = choice.findData(51)
        choice.setCurrentIndex(index)
        choice.activated.emit(index)
        self.assertEqual(lanes_for(drums)[2].pitch, 51)
        self.assertEqual(lanes_for(drums)[2].name, "Ride Cymbal")
        self.assertEqual(drums.notes.authored[0].pitch, 51)
        self.assertEqual(lanes_for(drums)[2].family, before[0].family)
        window._undo()
        self.assertEqual(drums.notes.authored[0].pitch, 49)

        for label, offset in (("Add lane above", 0), ("Add lane below", 1)):
            with patch.object(window, "_popup") as popup:
                QTest.mouseClick(timeline, right, none, header(2))
            menu = popup.call_args.args[0]
            actions = {action.text(): action for action in menu.actions()}
            actions[label].trigger()
            lanes = lanes_for(drums)
            self.assertEqual(len(lanes), 6)
            self.assertNotIn(lanes[2 + offset].id, {lane.id for lane in before})
            self.assertEqual(lanes[3 if offset == 0 else 2].id, "cymbal")
            from audio_to_midi.storage import load_project, save_project
            path = self.root / "drum-project"
            save_project(window.project, path)
            self.assertEqual(lanes_for(load_project(path).track(drums.id)), lanes)
            window._undo()
            self.assertEqual(len(lanes_for(drums)), 5)

        QTest.mouseClick(timeline, left, none, header(1))
        self.app.processEvents()
        self.assertTrue(choice.view().isVisible())
        QTest.keyClick(choice.view(), Qt.Key.Key_Escape)
        self.assertFalse(choice.isVisible())
        self.assertEqual(len(lanes_for(drums)), 5)

    def test_drum_rows_stay_compact_and_unused_space_is_not_a_lane(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest

        window, timeline = self.window, self.window.timeline
        drums = add_stem(window.project, self.wav, "drums")
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        window.show()
        for height in (500, 1400):
            timeline.resize(1000, height)
            self.assertEqual(timeline._row_height(), 20)
        blank_y = timeline._rows_top() + 5 * 20 + 10
        self.assertFalse(timeline._in_roll(timeline.KEYS + 50, blank_y))
        with patch.object(window, "_audition"):
            QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                             QPoint(round(timeline._x(F(1, 8))), round(blank_y)))
        self.assertFalse(drums.notes.authored)
        with patch.object(window, "_roll_menu") as menu:
            QTest.mouseClick(timeline, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
                             QPoint(round(timeline._x(F(1, 8))), round(blank_y)))
        menu.assert_not_called()

    def test_drum_lane_remap_is_atomic_undoable_and_preserves_simultaneous_rejection(self):
        from dataclasses import replace
        from audio_to_midi.drum_lanes import lanes_for
        from audio_to_midi.application import record_drum

        window = self.window
        drums = add_stem(window.project, self.wav, "drums")
        drums.notes.generated = [Note("tom", F(0), F(1, 4), 47, confidence=.8),
                                 Note("snare", F(0), F(1, 4), 38, confidence=.8)]
        drums.notes.author(F(1), F(5, 4), 47)
        record_drum(drums, window.project, F(1), F(5, 4), 47, True)
        drums.notes.reject(F(0), F(1, 4), 47)
        record_drum(drums, window.project, F(0), F(1, 4), 47, False)
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        stale = token(window.project, drums)
        changed = [replace(lane, pitch=80, name="Floor tom") if lane.id == "tom" else lane
                   for lane in lanes_for(drums)]
        window._set_drum_lanes(changed)
        self.assertEqual({note.pitch for note in drums.notes.resolved()}, {38, 80})
        self.assertIn((F(0), F(1, 4), 80), drums.notes.rejections)
        self.assertEqual({row["pitch"] for row in drums.training}, {80})
        self.assertTrue(all(row["family"] == 2 for row in drums.training))
        self.assertFalse(publish(window.project, stale, Prediction(F(0), F(1), (), ())))
        self.assertEqual(window.feedback.events(window.project.id, drums.id)[-1]["action"], "drum_lanes")
        window._undo()
        self.assertNotIn("drum_lanes", drums.settings)
        self.assertEqual({note.pitch for note in drums.notes.generated}, {38, 47})
        self.assertIn((F(0), F(1, 4), 47), drums.notes.rejections)
        window._redo()
        self.assertEqual({note.pitch for note in drums.notes.generated}, {38, 80})
        self.assertEqual({note.pitch for note in drums.notes.resolved()}, {38, 80})
        before = window._edit_state(drums)
        with patch.object(window.feedback, "record", side_effect=FeedbackError("disk full")):
            with self.assertRaisesRegex(FeedbackError, "rolled back"):
                window._set_drum_lanes([replace(lane, pitch=79) if lane.id == "tom" else lane for lane in changed])
        self.assertEqual(window._edit_state(drums), before)
        self.assertEqual({note.pitch for note in drums.notes.generated}, {38, 80})

    def test_drum_lane_manager_adds_a_custom_output_and_scrolls_to_create_a_hit(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from audio_to_midi.dialogs import DrumLanesDialog, NoteInfoDialog
        from audio_to_midi.drum_lanes import lanes_for

        window, timeline = self.window, self.window.timeline
        drums = add_stem(window.project, self.wav, "drums")
        window._sync_tracks()
        window.tracks.setCurrentIndex(window.tracks.findData(drums.id))
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        self.assertTrue(window.actions["drum_lanes"].isEnabled())
        dialog = DrumLanesDialog(window, drums)
        self.assertEqual(dialog.table.rowCount(), 5)
        dialog.add_button.click()
        row = dialog.table.rowCount() - 1
        dialog.table.cellWidget(row, 0).setText("Custom floor tom")
        pitch = dialog.table.cellWidget(row, 1)
        pitch.setCurrentIndex(pitch.findData(80))
        family = dialog.table.cellWidget(row, 2)
        family.setCurrentIndex(family.findData(2))
        window._set_drum_lanes(dialog.values())
        dialog.close()
        self.assertEqual(lanes_for(drums)[-1].family, 2)
        self.assertEqual(lanes_for(drums)[-1].pitch, 80)
        timeline._sync_drum_scroll()
        self.assertGreater(timeline.drum_scroll.maximum(), 0)
        timeline.drum_scroll.setValue(timeline.drum_scroll.maximum())
        y = timeline._y(80) + timeline._row_height() / 2
        with patch.object(window, "_audition"):
            QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                             QPoint(round(timeline._x(F(1, 8))), round(y)))
        self.assertEqual({note.pitch for note in drums.notes.authored}, {80})
        self.assertTrue(any(row["domain"] == "drum" and row["family"] == 2 for row in drums.training))
        info = NoteInfoDialog(window, window.project, drums.notes.authored[0], drums=True, track=drums)
        self.assertEqual(info.pitch_value(), 80)
        info.pitch.setCurrentIndex(info.pitch.findData(42))
        self.assertEqual(info.pitch_value(), 42)
        info.close()

    def test_drum_pitch_popup_is_wide_enough_to_show_full_names(self):
        from PySide6.QtWidgets import QComboBox
        from audio_to_midi.drum_lanes import drum_name, lanes_for

        choice = self.window.timeline.drum_choice
        drums = add_stem(self.window.project, self.wav, "drums")
        self.window._sync_tracks()
        self.window.tracks.setCurrentIndex(self.window.tracks.findData(drums.id))
        choice = self.window.timeline.drum_choice
        with patch.object(QComboBox, "showPopup"):
            self.window.timeline._show_drum_choice(lanes_for(drums)[0].id)
        self.assertEqual(choice.count(), 128)
        occupied = choice.model().item(choice.findData(lanes_for(drums)[1].pitch))
        self.assertFalse(occupied.font().italic())
        self.assertFalse(occupied.flags() & Qt.ItemFlag.ItemIsEnabled)
        self.assertTrue(choice.model().item(choice.currentIndex()).font().bold())
        expected_width = max(
            choice.fontMetrics().horizontalAdvance(choice.itemText(index))
            for index in range(choice.count())
        )
        with patch.object(QComboBox, "showPopup"):
            choice.showPopup()
        self.assertGreaterEqual(
            choice.view().minimumWidth(),
            expected_width + choice.view().verticalScrollBar().sizeHint().width(),
        )

    def test_builtin_preview_renders_notes_at_their_grid_time(self):
        from PySide6.QtCore import QSettings

        window = self.window
        window.settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        window.sound_device = None
        window._add_note(F(1), 60, F(2))
        played = []
        window.preview = type("FakePreview", (), {
            "play_audio": lambda _, stereo, rate: played.append((stereo, rate)),
            "stop": lambda _: None, "close_port": lambda _: None,
        })()
        window._play()
        stereo, rate = played[0]
        self.assertEqual((rate, stereo.shape), (8000, (16000, 2)))
        left = np.abs(stereo[:, 0].astype(float))
        self.assertEqual(left[:4000].max(), 0)  # beat 1 at 120 BPM = 0.5 s
        self.assertGreater(left[4000:4100].max(), 0)
        self.assertGreater(left[4100:7900].max(), 1000)
        self.assertEqual(left[8000:].max(), 0)

    def test_playback_speeds_keep_builtin_notes_clicks_and_playhead_aligned(self):
        window = self.window
        window.sound_device = None
        window._add_note(F(1), 69, F(2))
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append((stereo, rate)),
            stop=lambda: None, close_port=lambda: None,
        )
        self.assertEqual([window.speed_choice.itemText(i) for i in range(4)],
                         ["100%", "90%", "75%", "50%"])
        self.assertEqual(window.playback_speed, 1.0)
        for index, speed in enumerate((1.0, 0.9, 0.75, 0.5)):
            with self.subTest(speed=speed):
                window._stop()
                window._set_play_cursor(0.0)
                window.speed_choice.setCurrentIndex(index)
                with patch("audio_to_midi.ui.time.monotonic", return_value=100.0):
                    window._play()
                stereo, rate = played[-1]
                self.assertEqual((rate, len(stereo)), (8000, round(16000 / speed)))
                first, last = round(4000 / speed), round(8000 / speed)
                left = stereo[:, 0].astype(float)
                self.assertEqual(np.abs(left[:first]).max(), 0)
                self.assertGreater(np.abs(left[first:first + 100]).max(), 1000)
                self.assertEqual(np.abs(left[last:]).max(), 0)
                middle = left[first + 400:last - 400]
                spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
                self.assertAlmostEqual(np.argmax(spectrum) * rate / len(middle), 440, delta=4)
                clicks = window._clicks(0.0, 2.0, len(stereo), rate, speed)
                self.assertGreater(np.abs(clicks[first:first + 100]).max(), 0.1)
                self.assertEqual(np.abs(clicks[first - 100:first]).max(), 0)
                with patch("audio_to_midi.ui.time.monotonic", return_value=101.0):
                    self.assertAlmostEqual(window._now(), speed)
                    window._tick()
                    self.assertAlmostEqual(window.timeline.playhead, speed)
                with patch("audio_to_midi.ui.time.monotonic", return_value=100 + 2 / speed + .01):
                    self.assertIsNone(window._now())
                    window._tick()
                self.assertEqual(window.play_cursor, 2.0)
                self.assertEqual(window.timeline.playhead, 2.0)
                self.assertIsNone(window._clock)
        window._stop()

    def test_transport_pause_resume_seek_and_stop_preserve_the_run_start(self):
        window, played = self.window, []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window._seek_cursor(.2)
        with patch("audio_to_midi.ui.time.monotonic", return_value=100):
            window._play_toggle()
        window._update_actions()
        self.assertEqual(window.tool_buttons["play"].text(), "Pause")
        with patch("audio_to_midi.ui.time.monotonic", return_value=100.25):
            window._play_toggle()
        self.assertIsNone(window._clock)
        self.assertAlmostEqual(window.play_cursor, .45)
        self.assertEqual(window.tool_buttons["play"].text(), "Play")
        with patch("audio_to_midi.ui.time.monotonic", return_value=200):
            window._play_toggle()
            window._seek_cursor(1.2)
            window.speed_choice.setCurrentIndex(3)
        self.assertEqual(window._clock[1:], (1.2, 2., .5))
        with patch("audio_to_midi.ui.time.monotonic", return_value=200.4):
            window.actions["stop"].trigger()
        self.assertIsNone(window._clock)
        self.assertAlmostEqual(window.play_cursor, .2)
        self.assertIsNone(window._run_start)
        self.assertEqual(len(played), 4)

    def test_transport_bar_steps_follow_tempo_map_and_song_start_ignores_offset(self):
        from audio_to_midi.timebase import Grid

        window = self.window
        window.project.grid = Grid(120, anchors=((.2, F(0)), (.8, F(4)), (1.8, F(8))))
        window._set_play_cursor(.5)
        window._step_bar(1)
        self.assertAlmostEqual(window.play_cursor, 1.3)
        window._step_bar(-1)
        self.assertAlmostEqual(window.play_cursor, .5)
        window._song_start()
        self.assertEqual(window.play_cursor, 0)
        self.assertIn("00:00.000", window.transport_position.text())

    def test_transport_loop_is_bounded_repeats_at_speed_and_seeks_without_stopping(self):
        window, played = self.window, []
        window.preview = SimpleNamespace(
            play_loop=lambda stereo, rate, **kw: played.append((stereo, rate, kw)),
            stop=lambda: None, close_port=lambda: None,
        )
        window._set_play_cursor(.25)
        window._set_loop_point(False)
        window._set_play_cursor(1.25)
        window._set_loop_point(True)
        window.actions["loop"].setChecked(True)
        window.speed_choice.setCurrentIndex(3)
        window._set_play_cursor(.75)
        with patch("audio_to_midi.ui.time.monotonic", return_value=100):
            window._play()
        stereo, rate, options = played[-1]
        self.assertEqual((len(stereo), rate, options["start_frame"]), (16000, 8000, 8000))
        with patch("audio_to_midi.ui.time.monotonic", return_value=100.4):
            window.actions["metronome"].trigger()
        self.assertGreater(np.abs(played[-1][0]).max(), 0)
        with patch("audio_to_midi.ui.time.monotonic", return_value=101.2):
            self.assertAlmostEqual(window._now(), .35)
            window._tick()
        with patch("audio_to_midi.ui.time.monotonic", return_value=102):
            window._seek_cursor(1.)
        self.assertIsNotNone(window._clock)
        self.assertEqual(played[-1][2]["start_frame"], 12000)
        with patch("audio_to_midi.ui.time.monotonic", return_value=102.6):
            self.assertAlmostEqual(window._now(), .3)
            window._transport_stop()
        self.assertEqual(window.play_cursor, .75)
        self.assertEqual(len(played), 3)

    def test_transport_loop_external_midi_clips_notes_and_honors_latency(self):
        window, played = self.window, []
        self.track.notes.author(F(0), F(4), 60)
        window.sound_device, window.latency_ms = "Test MIDI", 100
        window.preview = SimpleNamespace(
            play_loop=lambda stereo, rate, **kw: played.append((stereo, rate, kw)),
            play_with_midi=lambda *args: None,
            stop=lambda: None, close_port=lambda: None,
        )
        window._set_play_cursor(.25)
        window._set_loop_point(False)
        window._set_play_cursor(1.25)
        window._set_loop_point(True)
        window.actions["loop"].setChecked(True)
        with patch("audio_to_midi.ui.time.monotonic", return_value=100):
            window._play()
        stereo, rate, options = played[-1]
        self.assertEqual((len(stereo), rate), (8000, 8000))
        self.assertEqual(options["notes"], [(0., 1., 60, 100)])
        self.assertEqual((options["device"], options["latency_seconds"]), ("Test MIDI", .1))
        with patch("audio_to_midi.ui.time.monotonic", return_value=101.35):
            self.assertAlmostEqual(window._now(), .5)
        window._clear_loop()
        self.assertFalse(window.actions["loop"].isChecked())
        self.assertIsNone(window._loop_clock)

    def test_transport_loop_rejects_reversed_short_and_out_of_source_regions(self):
        window = self.window
        window._set_play_cursor(1)
        window._set_loop_point(False)
        window._set_play_cursor(.5)
        with self.assertRaisesRegex(ValueError, "later"):
            window._set_loop_point(True)
        window._set_play_cursor(1.05)
        with self.assertRaisesRegex(ValueError, "0.1 seconds"):
            window._set_loop_point(True)
        window._set_play_cursor(3)
        window._set_loop_point(True)
        window.actions["loop"].setChecked(True)
        with self.assertRaisesRegex(ValueError, "beyond"):
            window._play()
        self.assertIsNone(window._clock)
        window._reset_state()
        self.assertIsNone(window._loop_in)
        self.assertIsNone(window._loop_out)
        self.assertFalse(window.actions["loop"].isChecked())

    def test_transport_tapping_disables_controls_and_loop_playback(self):
        window, played = self.window, []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window._loop_in, window._loop_out = F(0), F(1)
        window.actions["loop"].setChecked(True)
        window.actions["tap"].setChecked(True)
        window._update_actions()
        for name in ("play", "stop", "record_stem", "bar_back", "bar_forward", "loop_in", "loop_out", "loop"):
            self.assertFalse(window.actions[name].isEnabled(), name)
        window._play()
        self.assertIsNone(window._loop_clock)
        self.assertEqual(len(played[0]), 16000)
        window.actions["tap"].setChecked(False)
        window._update_actions()

    def test_transport_tracks_seek_continues_on_selected_source_and_reports_loop_errors(self):
        window, played = self.window, []
        other_path = self.root / "other.wav"
        sf.write(other_path, np.full(16000, .5), 8000)
        other = add_stem(window.project, other_path, "bass")
        window._sync_tracks()
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        with patch("audio_to_midi.ui.time.monotonic", return_value=100):
            window._play(.2)
            window._track_seek(other.id, .4)
        self.assertEqual(window.active.id, other.id)
        self.assertEqual(window._clock[1:], (.4, 2., 1.))
        self.assertEqual(len(played[-1]), 12800)
        self.assertGreater(np.abs(played[-1]).max(), 0)
        window.preview.error = "MIDI loop failed"
        with self.assertRaisesRegex(RuntimeError, "MIDI loop failed"):
            window._tick()
        self.assertIsNone(window._clock)
        self.assertFalse(window.clock.isActive())

    def test_bar_axis_click_space_stop_and_home_share_a_persistent_cursor(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from audio_to_midi.ui import CHORDS, MIX

        window = self.window
        window.project.mix_path = str(self.wav)
        window._sync_tracks()
        window.show()
        window.activateWindow()
        self.app.processEvents()
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append((stereo, rate)),
            stop=lambda: None, close_port=lambda: None,
        )
        for view in (self.track.id, MIX, CHORDS):
            with self.subTest(view=view):
                window.tracks.setCurrentIndex(window.tracks.findData(view))
                window._set_window(F(1))
                window._refresh()
                widget = window.chord_view if view == CHORDS else window.timeline
                widget.setFocus()
                self.app.processEvents()
                y = widget.HEADER + 8 if view == CHORDS else widget.height() - 5
                at = QPoint(round(widget._x(F(3, 2))), y)
                QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
                expected = window.timeline._seconds(at.x())
                self.assertAlmostEqual(window.play_cursor, expected)
                self.assertEqual(window.timeline.playhead, window.chord_view.playhead)
                with patch("audio_to_midi.ui.time.monotonic", return_value=100.0):
                    QTest.keyClick(widget, Qt.Key.Key_Space)
                self.assertAlmostEqual(window._clock[1], expected)
                self.assertEqual(len(played[-1][0]), 16000 - round(expected * 8000))
                with patch("audio_to_midi.ui.time.monotonic", return_value=100.1):
                    QTest.keyClick(widget, Qt.Key.Key_Space)
                self.assertIsNone(window._clock)
                self.assertAlmostEqual(window.play_cursor, expected + .1)
                QTest.keyClick(widget, Qt.Key.Key_Home)
                self.assertEqual(window.play_cursor, .5)
                self.assertEqual(window.timeline.start, F(1))
                QTest.keyClick(widget, Qt.Key.Key_Home)
                self.assertEqual(window.play_cursor, 0.0)
                self.assertEqual(window.timeline.start, F(0))

    def test_scrub_keys_preview_context_ending_at_cursor_at_normal_speed(self):
        from PySide6.QtTest import QTest
        from audio_to_midi.preview import SCRUB_WINDOW_SECONDS, scrub_audio
        from audio_to_midi.spectrogram import HOP_LENGTH, SAMPLE_RATE

        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_scrub=lambda stereo, rate: played.append((stereo, rate)),
            stop=lambda: None, close_port=lambda: None,
        )
        window.playback_speed = .5
        window.balance = 100
        window.actions["metronome"].setChecked(True)
        window.sound_device = "must not send MIDI"
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        hop = HOP_LENGTH / SAMPLE_RATE
        with patch("audio_to_midi.ui.stretch_audio") as stretch, \
                patch("audio_to_midi.ui.render_notes") as synth:
            for rate in (8000, 22050, 48000):
                with self.subTest(rate=rate):
                    waveform = np.linspace(-.4, .4, rate * 2, dtype=np.float32)
                    sf.write(self.wav, waveform, rate, subtype="FLOAT")
                    played.clear()
                    window._set_play_cursor(.5)
                    QTest.keyClick(window.timeline, Qt.Key.Key_BracketRight)
                    self.assertAlmostEqual(window.play_cursor, .5 + hop)
                    QTest.keyClick(window.timeline, Qt.Key.Key_BracketLeft)
                    self.assertAlmostEqual(window.play_cursor, .5)
                    self.assertEqual(len(played), 2)
                    for (stereo, played_rate), target in zip(played, (.5 + hop, .5)):
                        self.assertEqual(played_rate, rate)
                        self.assertEqual(len(stereo), round(target * rate) - round((target - .08) * rate))
                        expected = scrub_audio(
                            waveform[round((target - SCRUB_WINDOW_SECONDS) * rate):round(target * rate)], rate,
                        )
                        np.testing.assert_array_equal(stereo, expected)
        stretch.assert_not_called()
        synth.assert_not_called()
        self.assertEqual(window.timeline.playhead, window.chord_view.playhead)
        self.assertIsNone(window._clock)
        self.assertFalse(window.clock.isActive())

    def test_scrubbing_clamps_to_audio_bounds_and_follows_cursor_across_screen_edges(self):
        from audio_to_midi.spectrogram import HOP_LENGTH, SAMPLE_RATE

        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_scrub=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        hop = HOP_LENGTH / SAMPLE_RATE
        window._set_play_cursor(0.0)
        window._scrub(-1)
        self.assertEqual(window.play_cursor, 0.0)
        self.assertEqual(played, [])
        window._set_play_cursor(2.0 - hop / 2)
        window._scrub(1)
        self.assertEqual(window.play_cursor, 2.0)
        self.assertEqual(len(played[-1]), 640)
        window._scrub(1)
        self.assertEqual(len(played), 1)
        window.bars = 1
        window._set_window(F(0))
        window._refresh()
        window._set_play_cursor(2.0 - hop / 2)
        window._scrub(1)
        self.assertEqual(window.timeline.start, F(4))
        self.assertEqual(window.play_cursor, 2.0)
        window._set_window(F(4))
        window._refresh()
        window._scrub(-1)
        self.assertAlmostEqual(window.play_cursor, 2.0 - hop)
        self.assertLess(window.timeline.start, F(4))
        self.assertLessEqual(window.timeline.start, window.project.grid.seconds_to_beat(window.play_cursor))
        self.assertGreater(window.timeline.end, window.project.grid.seconds_to_beat(window.play_cursor))
        window._reset_state()
        self.assertEqual(window.play_cursor, 0.0)
        self.assertEqual(window.timeline.playhead, 0.0)
        self.assertEqual(window.chord_view.playhead, 0.0)

    def test_scrub_never_previews_word_before_cursor_crosses_its_onset(self):
        from audio_to_midi.spectrogram import HOP_LENGTH, SAMPLE_RATE

        window = self.window
        waveform = np.zeros(16000, dtype=np.float32)
        waveform[4000:4320] = .5
        sf.write(self.wav, waveform, 8000, subtype="FLOAT")
        played = []
        window.preview = SimpleNamespace(
            play_scrub=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        hop = HOP_LENGTH / SAMPLE_RATE
        window._set_play_cursor(.5 - hop)
        window._scrub(1)
        self.assertAlmostEqual(window.play_cursor, .5)
        self.assertEqual(np.abs(played[-1]).max(), 0)
        window._scrub(1)
        self.assertAlmostEqual(window.play_cursor, .5 + hop)
        self.assertGreater(np.abs(played[-1]).max(), 1000)
        window._set_play_cursor(hop / 2)
        window._scrub(-1)
        self.assertEqual(window.play_cursor, 0.0)
        self.assertEqual(len(played), 2)

    def test_held_scrub_keys_jog_and_stop_repeating_on_release_or_focus_loss(self):
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtTest import QTest
        from audio_to_midi.spectrogram import HOP_LENGTH, SAMPLE_RATE

        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_scrub=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window._set_play_cursor(.5)
        window.show()
        window.activateWindow()
        window.timeline.setFocus()
        self.app.processEvents()
        QTest.keyPress(window.timeline, Qt.Key.Key_BracketRight)
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            repeat = QKeyEvent(kind, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.NoModifier, "]", True)
            self.app.sendEvent(window.timeline, repeat)
        self.assertEqual(len(played), 1)
        self.assertTrue(window.scrub_repeat.isActive())
        QTest.qWait(160)
        self.assertGreaterEqual(len(played), 2)
        self.assertAlmostEqual(window.play_cursor, .5 + len(played) * HOP_LENGTH / SAMPLE_RATE)
        QTest.keyRelease(window.timeline, Qt.Key.Key_BracketRight)
        count = len(played)
        QTest.qWait(140)
        self.assertEqual(len(played), count)
        self.assertFalse(window.scrub_repeat.isActive())
        self.assertIsNone(window._scrub_direction)
        QTest.keyPress(window.timeline, Qt.Key.Key_BracketLeft)
        self.app.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
        self.assertFalse(window.scrub_repeat.isActive())
        self.assertIsNone(window._scrub_direction)
        QTest.keyRelease(window.timeline, Qt.Key.Key_BracketLeft)
        window._begin_scrub(1)
        with patch.object(window, "_scrub", side_effect=ValueError("Audio became unavailable")):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                window._repeat_scrub()
        self.assertFalse(window.scrub_repeat.isActive())
        self.assertIsNone(window._scrub_direction)

    def test_home_uses_screen_audio_time_with_tempo_map_and_scrub_preserves_tapping(self):
        from dataclasses import replace

        window = self.window
        window.project.grid = replace(window.project.grid, offset_seconds=.2,
                                      anchors=((.2, F(0)), (1.2, F(4))))
        window._set_window(F(1))
        window._refresh()
        window._set_play_cursor(.8)
        window._rewind()
        self.assertAlmostEqual(window.play_cursor, .45)
        self.assertEqual(window.timeline.start, F(1))
        window._rewind()
        self.assertEqual(window.play_cursor, 0.0)
        self.assertEqual(window.timeline.start, F(0))
        self._mix_only(seconds=40)
        self.assertEqual(window.play_cursor, 0.0)
        window.actions["tap"].setChecked(True)
        window._update_actions()
        self.assertFalse(window.actions["scrub_left"].isEnabled())
        self.assertFalse(window.actions["scrub_right"].isEnabled())
        before = window._clock
        with self.assertRaisesRegex(ValueError, "tapping"):
            window._scrub(1)
        self.assertEqual(window._clock, before)
        window.actions["tap"].setChecked(False)

    def test_speed_change_restarts_at_current_position_and_failure_stops_clock(self):
        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window._play()
        with patch.object(window, "_now", return_value=0.5):
            window.speed_choice.setCurrentIndex(3)
        self.assertEqual(len(played[-1]), 24000)  # remaining 1.5 seconds at 50%
        self.assertEqual(window._clock[1:], (0.5, 2.0, 0.5))
        with patch("audio_to_midi.ui.stretch_audio", side_effect=RuntimeError("Stretch failed")):
            with self.assertRaisesRegex(RuntimeError, "Stretch failed"):
                window._play()
        self.assertIsNone(window._clock)
        self.assertFalse(window.clock.isActive())

    def test_adding_a_note_auditions_its_span_with_the_synth(self):
        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window._add_note(F(1), 69, F(2))
        stereo = played[-1]
        self.assertEqual(len(stereo), 4000)  # one beat at 120 BPM, 8 kHz
        self.assertGreater(np.abs(stereo[:, 0].astype(float)).max(), 1000)
        self.assertIsNone(window._clock)

    def test_clicking_existing_note_auditions_once_without_editing(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        window, timeline = self.window, self.window.timeline
        self.track.notes.author(F(1), F(2), 60, 83)
        window._refresh()
        window.resize(1280, 900)
        window.show()
        self.app.processEvents()
        before = deepcopy(self.track.notes)
        point = QPoint(round(timeline._x(F(3, 2))),
                       round(timeline._y(60) + timeline._row_height() / 2))
        with patch.object(window, "_play") as play:
            QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        play.assert_called_once_with(audition=timeline.selected)
        self.assertEqual(self.track.notes, before)

    def test_other_track_has_models_analysis_and_note_editing(self):
        other = add_stem(self.window.project, self.wav, "other")
        self.window._sync_tracks()
        self.window.tracks.setCurrentIndex(self.window.tracks.findData(other.id))
        self.assertEqual(other.model, "basic_pitch")
        self.assertTrue(self.window.actions["analyze"].isEnabled())
        self.assertTrue(self.window.actions["analyze_all"].isEnabled())
        self.assertFalse(self.window.confidence_panel.isHidden())
        with patch.object(self.window, "_play") as play:
            self.window._add_note(F(1), 69, F(2))
        play.assert_called_once()
        self.assertEqual([(n.start, n.end, n.pitch) for n in other.notes.resolved()],
                         [(F(1), F(2), 69)])
        self.assertTrue(self.window.actions["export_xml"].isEnabled())

    def test_slow_external_midi_preserves_pitches_and_wall_clock_latency(self):
        from audio_to_midi.preview import midi_schedule

        window = self.window
        window._add_note(F(1), 69, F(2))
        window.sound_device = "Test MIDI"
        window.latency_ms = 100
        window.actions["metronome"].setChecked(True)
        window.speed_choice.setCurrentIndex(3)
        played = []
        window.preview = SimpleNamespace(
            play_with_midi=lambda *args: played.append(args),
            stop=lambda: None, close_port=lambda: None,
        )
        with patch("audio_to_midi.ui.time.monotonic", return_value=100.0):
            window._play()
        stereo, rate, notes, device, channel, latency, volume = played[-1]
        self.assertEqual((rate, len(stereo), device, channel, latency, volume),
                         (8000, 32000, "Test MIDI", 0, 0.1, 127))
        self.assertEqual(notes, [(1.0, 2.0, 69, 100)])
        self.assertGreater(np.abs(stereo[8000:8100].astype(float)).max(), 1000)
        events = midi_schedule(notes, latency)
        self.assertAlmostEqual(next(t for t, kind, _, _ in events if kind == "on"), 1.0)
        with patch("audio_to_midi.ui.time.monotonic", return_value=101.1):
            self.assertAlmostEqual(window._now(), 0.5)
        window._stop()

    def test_tapping_uses_normal_speed_without_changing_selected_speed(self):
        window = self.window
        played = []
        window.preview = SimpleNamespace(
            play_audio=lambda stereo, rate: played.append(stereo),
            stop=lambda: None, close_port=lambda: None,
        )
        window.speed_choice.setCurrentIndex(3)
        with patch.object(ProjectWindow, "tapping", new_callable=unittest.mock.PropertyMock, return_value=True):
            window._update_actions()
            self.assertFalse(window.speed_choice.isEnabled())
            window._play()
        self.assertEqual(len(played[-1]), 16000)
        self.assertEqual(window._clock[3], 1.0)
        self.assertEqual(window.playback_speed, 0.5)
        window._stop()
        window._update_actions()
        self.assertTrue(window.speed_choice.isEnabled())

    def test_audio_synth_balance_slider_sets_gains_persists_and_replays_while_playing(self):
        from PySide6.QtCore import QSettings

        window = self.window
        window.settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        window.sound_device = None
        window._add_note(F(1), 60, F(2))
        slider = window.balance_slider
        self.assertEqual((slider.minimum(), slider.maximum(), slider.value()), (-100, 100, 0))
        played, mixed = [], []
        window.preview = type("FakePreview", (), {
            "play_audio": lambda _, stereo, rate: played.append(stereo),
            "stop": lambda _: None, "close_port": lambda _: None,
        })()
        import audio_to_midi.ui as ui_module

        real_mix = ui_module.mix

        def spy(audio, notes=None, audio_gain=1.0, note_gain=1.0):
            mixed.append((audio_gain, note_gain))
            return real_mix(audio, notes, audio_gain, note_gain)

        with patch("audio_to_midi.ui.mix", side_effect=spy):
            window._play()
            slider.setValue(-100)
            self.assertTrue(window.rebalance.isActive(), "moving the slider while playing re-renders")
            with patch.object(window, "_now", return_value=0.25):
                window.rebalance.timeout.emit()
            window._stop()
            slider.setValue(100)
            self.assertFalse(window.rebalance.isActive())
            window._play()
            window._stop()
        self.assertEqual(mixed, [(1.0, 1.0), (1.0, 0.0), (0.0, 1.0)])
        self.assertEqual(len(played[1]), len(played[0]) - 2000)  # replayed from 0.25 s at 8 kHz
        self.assertEqual(np.abs(played[1][:, 0].astype(int)).max(), 0, "audio only: no synth on the left")
        self.assertEqual(int(window.settings.value("preview/balance")), 100)
        slider.mouseDoubleClickEvent(None)
        self.assertEqual((slider.value(), window.balance), (0, 0))


if __name__ == "__main__":
    unittest.main()
