from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction as F
import json
import os
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from audio_to_midi.application import add_stem
from audio_to_midi.domain import Note, Project
from audio_to_midi.feedback import FeedbackError, FeedbackJournal
from audio_to_midi.song_feedback import diagnose, features
from audio_to_midi.timebase import Grid


@pytest.fixture
def capture(tmp_path):
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(16000), 8000)
    project = Project.create("Not exported", Grid())
    track = add_stem(project, audio, "piano")
    track.model = "basic_pitch"
    return FeedbackJournal(tmp_path / "journal"), project, track


def confirm(journal, project, track, proposal):
    context = journal.context(project, track)
    state = (list(track.notes.authored), list(track.notes.rejections))
    track.notes.author(proposal.start, proposal.end, proposal.pitch, proposal.velocity)
    event = journal.record(project, track, "confirm", context, [proposal], state)
    return event, context


def test_events_survive_reopening_and_export_has_no_media_paths_or_lyrics(capture, tmp_path):
    journal, project, track = capture
    proposal = Note("proposal", F(0), F(1), 60, confidence=.8, lyric="private text")
    track.notes.generated = [proposal]
    _, context = confirm(journal, project, track, proposal)
    reopened = FeedbackJournal(journal.root)
    events = reopened.events(project.id, track.id)
    assert events[0]["before"][0]["proposal"]["confidence"] == .8
    assert len(reopened.examples(project.id, track.id, context["identity_sha256"])) == 1
    destination = tmp_path / "export.jsonl"
    assert reopened.export(project.id, destination) == 1
    exported = destination.read_text()
    assert "private text" not in exported and str(tmp_path) not in exported
    assert "Not exported" not in exported
    assert json.loads(exported)["context"]["identity"]["audio"]["sha256"]


def test_added_low_confidence_note_links_actual_proposal_without_labeling_untouched_notes(capture):
    journal, project, track = capture
    track.notes.generated = [Note("hidden", F(0), F(1), 60, confidence=.2),
                             Note("unknown", F(1), F(2), 64, confidence=.8)]
    context = journal.context(project, track)
    track.notes.author(F(0), F(1), 60)
    journal.record(project, track, "add", context, [], ([], []))
    examples = journal.examples(project.id, track.id, context["identity_sha256"])
    assert [(e["id"], e["confidence"], e["label"]) for e in examples] == [("hidden", .2, 1)]


def test_missing_added_note_is_captured_without_fabricating_model_confidence(capture):
    journal, project, track = capture
    context = journal.context(project, track)
    track.notes.author(F(0), F(1), 60)
    journal.record(project, track, "add", context, [], ([], []))
    event = journal.events(project.id)[0]
    assert event["after"][0]["features"] is None
    assert event["after"][0]["feature_status"] == "no_matching_prediction_confidence"
    assert journal.examples(project.id, track.id, context["identity_sha256"]) == []


def test_undo_redo_rest_and_clear_replay_without_turning_regions_into_pitch_labels(capture):
    journal, project, track = capture
    proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
    track.notes.generated = [proposal]
    event, context = confirm(journal, project, track, proposal)
    state = (list(track.notes.authored), list(track.notes.rejections))
    journal.record(project, track, "undo", context, [], state, target=event)
    assert not journal.examples(project.id, track.id, context["identity_sha256"])
    journal.record(project, track, "redo", context, [], state, target=event)
    assert len(journal.examples(project.id, track.id, context["identity_sha256"])) == 1
    rest = journal.record(project, track, "rest", context, [], state, region=(F(0), F(1)))
    assert not journal.examples(project.id, track.id, context["identity_sha256"])
    journal.record(project, track, "undo", context, [], state, target=rest)
    assert len(journal.examples(project.id, track.id, context["identity_sha256"])) == 1
    journal.record(project, track, "clear", context, [], state)
    assert not journal.examples(project.id, track.id, context["identity_sha256"])


def test_audio_decoder_and_capture_epochs_partition_training_examples(capture):
    journal, project, track = capture
    first = journal.context(project, track)["identity_sha256"]
    track.settings["decoder_parameters"] = {"onset_threshold": .4}
    assert journal.context(project, track)["identity_sha256"] != first
    track.settings.pop("decoder_parameters")
    stat = os.stat(track.audio_path)
    sf.write(track.audio_path, np.ones(16000) * .1, 8000)
    os.utime(track.audio_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    second = journal.context(project, track)["identity_sha256"]
    assert second != first
    journal.new_epoch()
    assert journal.context(project, track)["identity_sha256"] != second


def test_concurrent_writers_do_not_lose_events(capture):
    journal, project, track = capture
    context = journal.context(project, track)
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: journal.record(project, track, "rest", context, [], ([], []),
                                                   region=(F(0), F(1))), range(12)))
    assert len(set(ids)) == len(journal.events(project.id)) == 12


def test_unknown_database_schema_and_failed_export_are_explicit(capture, tmp_path):
    journal, project, track = capture
    proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
    track.notes.generated = [proposal]
    confirm(journal, project, track, proposal)
    destination = tmp_path / "existing.jsonl"
    destination.write_text("previous")
    with patch("audio_to_midi.feedback.os.replace", side_effect=PermissionError("blocked")):
        with pytest.raises(FeedbackError, match="Cannot export"):
            journal.export(project.id, destination)
    assert destination.read_text() == "previous"
    assert not list(tmp_path.glob(".feedback-*.pending"))
    with sqlite3.connect(journal.path) as connection:
        connection.execute("PRAGMA user_version=99")
    with pytest.raises(FeedbackError, match="Unsupported feedback"):
        journal.events(project.id)


def test_contextual_diagnostic_separates_equal_scores_and_does_not_mutate_inputs():
    notes = np.asarray([[float(t), float(t) + .2, pitch, .6]
                        for t in range(1, 11) for pitch in (60, 72)])
    X = features(notes, notes)
    examples = [dict(start_seconds=n[0], end_seconds=n[1], pitch=n[2], confidence=n[3],
                     features=x.tolist(), label=int(n[2] == 60)) for n, x in zip(notes, X)]
    query = np.array([[22., 22.2, 60, .6], [23., 23.2, 72, .6]])
    original_notes, original_examples = query.copy(), deepcopy(examples)
    result = diagnose(query, examples, .5)
    assert result["baseline_kept"] == 2 and result["shadow_kept"] == 1
    assert result["different_suggestions"] == 1 and not result["published"]
    assert np.array_equal(query, original_notes) and examples == original_examples


def test_diagnostic_optimizer_failure_is_explicit():
    from types import SimpleNamespace

    notes = np.array([[float(t), float(t) + .2, 60, .6] for t in range(6)])
    X = features(notes, notes)
    examples = [dict(start_seconds=n[0], end_seconds=n[1], pitch=n[2], confidence=n[3],
                     features=x.tolist(), label=i % 2) for i, (n, x) in enumerate(zip(notes, X))]
    with patch("audio_to_midi.song_feedback.minimize", return_value=SimpleNamespace(
            success=False, message="did not converge")):
        with pytest.raises(RuntimeError, match="did not converge"):
            diagnose(notes, examples, .5)


def test_rest_removes_feedback_lineage_after_a_timing_only_edit(capture):
    journal, project, track = capture
    proposal = Note("proposal", F(0), F(1), 60, confidence=.8)
    track.notes.generated = [proposal]
    _, context = confirm(journal, project, track, proposal)
    original = track.notes.authored[0]
    edited = Note("edited", F(2), F(3), 60, source=original.source)
    state = (list(track.notes.authored), [])
    track.notes.authored = [edited]
    journal.record(project, track, "edit", context, [original], state, fields=("start", "end"))
    assert journal.examples(project.id, track.id, context["identity_sha256"])[0]["label"] == 1
    track.notes.authored = []
    journal.record(project, track, "rest", context, [], ([edited], []), region=(F(2), F(3)))
    assert not journal.examples(project.id, track.id, context["identity_sha256"])


def test_rejecting_a_split_fragment_does_not_reject_the_original_full_proposal(capture):
    journal, project, track = capture
    proposal = Note("proposal", F(0), F(4), 60, confidence=.8)
    track.notes.generated = [proposal]
    _, context = confirm(journal, project, track, proposal)
    original = track.notes.authored[0]
    first = Note("first", F(0), F(2), 60, source=original.source)
    second = Note("second", F(2), F(4), 60, source=original.source)
    track.notes.authored = [first, second]
    journal.record(project, track, "split", context, [original], ([original], []))
    track.notes.authored = [second]
    journal.record(project, track, "reject", context, [first], ([first, second], []))
    assert not journal.examples(project.id, track.id, context["identity_sha256"])


@pytest.mark.parametrize("bad", [
    [[0., 1., 60.5, .6]], [[0., 1., 128., .6]], [[0., 1., 60., 1.2]],
    [[0., 0., 60., .6]], [[-1., 1., 60., .6]], [[0., 1., 60., np.nan]],
    [0., 1., 60., .6],
])
def test_invalid_proposals_are_rejected_even_when_scored_notes_are_valid(bad):
    with pytest.raises(ValueError, match="Invalid song-feedback"):
        features(np.array([[0., 1., 60., .6]]), np.asarray(bad))


def test_fewer_than_five_reviews_keep_baseline_but_still_validate_labels():
    notes = np.array([[0., 1., 60., .6]])
    example = dict(start_seconds=0., end_seconds=1., pitch=60, confidence=.6,
                   features=features(notes, notes)[0].tolist(), label=0)
    result = diagnose(notes, [example], .5)
    assert not result["updated"] and result["different_suggestions"] == 0
    with pytest.raises(ValueError, match="Invalid captured feedback"):
        diagnose(notes, [dict(example, label=-1)], .5)
