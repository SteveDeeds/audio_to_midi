from fractions import Fraction as F
from unittest.mock import patch

import numpy as np
import pytest

from audio_to_midi import application as app
from audio_to_midi.domain import Note, Project, Track
from audio_to_midi.evidence_providers import EvidencePolyTranscriber
from audio_to_midi.timebase import Grid
from core.spectral_support import SpectralSupport, generic_dictionary, learned_dictionary


def test_reviewed_dictionary_keeps_actual_midi_pitch_without_octave_compensation():
    generic = generic_dictionary()
    times = np.arange(30) * .01
    spectrum = np.repeat(generic[:, [48 - 21]], len(times), axis=1)
    _, labels = learned_dictionary(spectrum, times, ((0, .3, 48),), generic, lambda: None)
    assert labels[-1] == 48
    assert len(labels) == 89


def test_strict_candidates_are_filtered_by_support_and_continuations_do_not_retrigger(tmp_path):
    provider = EvidencePolyTranscriber(np.ones(16000), 8000, tmp_path / "bass.wav", {})
    provider.set_calibration(())
    events = [(0, 1.8, 40, .9, .9), (0, 1.8, 52, .9, .9)]
    with patch.object(provider.support, "prepare"), \
            patch.object(provider.support, "score", side_effect=lambda onset, pitch: .81 if pitch == 40 else .1), \
            patch("audio_to_midi.evidence_providers.file_evidence", return_value={}), \
            patch("audio_to_midi.evidence_providers.replay_poly", return_value=events) as replay:
        provider.prepare(0, 1, "bass", "precision_pitch")
        provider.prepare(1, 2, "bass", "precision_pitch")
    assert replay.call_args.args[0] == "basic_pitch"
    assert replay.call_args.args[3] == dict(onset_threshold=.7, frame_threshold=.45)
    np.testing.assert_array_equal(provider.onset_times("bass", "precision_pitch"), [0])
    answers = provider.block_notes(1, 1.5, "bass", "precision_pitch", .01)
    assert len(answers) == 1 and answers[0].midi == 40 and answers[0].continues
    assert answers[0].confidence == pytest.approx(.81)
    provider.set_calibration(((0, .8, 40),))
    assert not provider.covers(0, 2, "bass", "precision_pitch")


def test_spectral_support_uses_reviewed_events_and_recomputes_after_undo():
    support = SpectralSupport(np.ones(100), 22050)
    times = np.arange(40) * .01
    generic = generic_dictionary()
    magnitude = np.repeat(generic[:, [48 - 21]], len(times), axis=1)
    support._base = times, magnitude, generic
    support.set_calibration(((0, .3, 48),))
    with patch("core.spectral_support.learned_dictionary", wraps=learned_dictionary) as fit:
        support.prepare(lambda: None, lambda message: None)
        assert fit.call_args.args[2] == ((0, .3, 48),)
        assert support.score(.1, 48) > .9
        support.set_calibration(())
        support.prepare(lambda: None, lambda message: None)
        assert fit.call_count == 1
        assert support.score(.1, 48) > .9


def test_silent_stem_is_explicit_and_never_gives_pitch_support():
    support = SpectralSupport(np.zeros(22050), 22050)
    messages = []
    with patch("core.spectral_support.librosa.cqt", return_value=np.zeros((288, 10))):
        support.prepare(lambda: None, messages.append)
    assert support.score(0, 40) == 0
    assert any("Stem is silent" in message for message in messages)


def test_authored_calibration_invalidates_coverage_but_slider_does_not(tmp_path):
    import soundfile as sf

    path = tmp_path / "bass.wav"
    sf.write(path, np.ones(8000), 8000)
    project = Project.create("test", Grid())
    track = app.add_stem(project, path, "bass")
    before = app.identity(project, track)
    track.notes.generated = [Note("generated", F(0), F(1), 48)]
    assert app.identity(project, track) == before
    track.notes.authored = [Note("reviewed", F(0), F(1), 48, source="user")]
    assert app.identity(project, track) != before
    calibrated = app.identity(project, track)
    track.notes.detection_level = 25
    assert app.identity(project, track) == calibrated


def test_backend_calibrates_from_authored_notes_not_generated_predictions(tmp_path):
    import soundfile as sf
    from audio_to_midi.adapters import TrackBackend

    path = tmp_path / "bass.wav"
    sf.write(path, np.ones(8000), 8000)
    track = Track("bass", "bass", str(path), 1, 8000, "precision_pitch")
    track.notes.authored = [Note("reviewed", F(0), F(1), 48, source="user")]
    track.notes.generated = [Note("unreviewed", F(1), F(2), 60)]
    project = Project.create("test", Grid())
    project.tracks.append(track)
    backend = TrackBackend.create(track, project)
    backend._check_provider()
    with patch.object(backend.provider, "set_calibration") as calibration, \
            patch.object(backend.provider, "prepare", return_value=False):
        from audio_to_midi.adapters import Cancelled
        with pytest.raises(Cancelled):
            backend.predict(track, F(0), F(2), lambda: False)
    assert calibration.call_args.args[0] == ((0, .5, 48),)
