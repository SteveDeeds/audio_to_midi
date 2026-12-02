# Audio to MIDI

A machine-learning-assisted audio-to-MIDI project editor. Import a mix, count
bars with pinned downbeats (the audio is never stretched), separate stems,
correct notes and chords, then export MIDI or a MuseScore-ready MusicXML score.

The refactored project editor is now the default and only supported app.
Both `python app.py` and `python -m audio_to_midi` open it.
See [Getting started](docs/getting-started.md) for installation and the user
manual. The former single-stem app has been retired; shared transcription
providers and compatible onset-profile import remain.

Fundamental constraint: models must remain lightweight enough to learn from
each user edit and update the visible notes interactively. Whole-file analysis
can run in the background.

Transcription is automatic: bass, piano and guitar use strict Basic Pitch
candidates with spectral dictionary support. Confirmed/authored notes teach the
dictionary their actual MIDI pitches; without reviews it uses generic atoms.
There is no automatic octave transposition. The model/source selectors and
low-level vocal tuning controls have been removed; the confidence slider remains.
See the [transcription workflow](docs/getting-started.md#5-transcribe-and-correct-notes)
for calibration, caching and compatibility with saved projects.
Projects save in schema 5 (including edited note lyrics) and can still open
schema 3 and 4 projects.
The AI-notes slider filters saved predictions without rerunning inference;
native backend threshold replay remains separate from this display filter.
