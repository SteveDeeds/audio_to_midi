# Getting started with Audio to MIDI

Audio to MIDI turns a song into editable MIDI. You work through stages, each
shown in the strip at the top right of the window:

**Mix → Count bars → Stems → Notes → Chords → Export**

1. Import the full mix, or import stems and let the app make a reference mix.
2. Find its bars and beats (detect, then fix with pins or tapped downbeats).
3. Separate or import stems.
4. Transcribe and correct notes per stem.
5. Detect and correct a lead-sheet chord track.
6. Export MIDI and/or a MusicXML lead sheet.

The audio is never time-stretched. Your pinned downbeats define a tempo map
that places every moment of the original recording at an exact bar, beat and
sub-beat, even when the band speeds up or slows down.

Menu items that are not available yet are grayed out; hover over them to see
what is missing.

## 1. Install and launch

Open PowerShell in the repository folder. For a new isolated installation,
use Python 3.12 and run:

```powershell
.\install.ps1
.\.env\Scripts\python.exe -X utf8 -m audio_to_midi
```

The base installation supports the editor, MIDI import/export, the `pyin`
vocal model, and mix preparation. Everything else installs itself the first
time you use it: when you pick a model (CREPE, Basic Pitch, Piano-HR, ADTOF, YourMT3+) or
run **Separate stems**, the app asks once, then pip-installs the packages into
the Python it is running on and downloads the weights to their usual cache. You
never choose a Python or a model folder. This needs an internet connection the
first time; the status bar shows progress, and **Cancel** stops it. ADTOF needs
`git` on PATH. ADTOF drum weights are non-commercial; review the piano-HR
checkpoint terms before relying on it.

YourMT3+ uses a separate, automatically created environment at
`~/.audio_to_midi/yourmt3` with the validated `mt3-infer==0.2.0` adapter and
`transformers==4.45.1` runtime.
Its MoE multi-track no-pitch-shift checkpoint (the bake-off's YourMT3+ variant)
is downloaded once to `~/.cache/mt3-infer/yourmt3`. GPU inference is used when
available, with supported CPU fallback. `ATM_DEVICE=auto|cpu|cuda` controls
device selection; explicitly requesting unavailable CUDA reports an error.
App inference/separation workers coordinate exclusive GPU ownership. Faster
models fall back to CPU while the YourMT3+ worker uses GPU, rather than queueing
behind it. External programs/benchmark processes do not participate in this lock.
Advanced deployments can set `ATM_YOURMT3_PYTHON` and
`ATM_YOURMT3_CHECKPOINT`; checkpoint bytes remain part of cache identity.

The optional `madmom_cnn` and `madmom_brnn` vocal models also install on first
use. Their onset weights are **CC BY-NC-SA 4.0 (non-commercial)**; the app asks
for a separate acknowledgement even if CREPE is already installed. A fresh
madmom build needs `git`, Cython/setuptools (installed by the app), and a C++
compiler; on Windows use Microsoft C++ Build Tools.

To install all the transcription models ahead of time instead (for example
before going offline):

```powershell
.\install.ps1 -Models
```

If your existing environment is already installed, keep using its Python.
For the repository's default environment, either launch command opens the same
project editor:

```powershell
.\.env\Scripts\python.exe -X utf8 -m audio_to_midi
.\.env\Scripts\python.exe -X utf8 app.py
```

The former single-stem application is retired and its unused engine, window,
workers, and chord-analysis pipeline have been removed. Chord symbols, voicings,
and template recognition now live in `audio_to_midi.chords`; the shared
key-to-scale helper remains in `core.chord_analysis`.
This does not delete or migrate any projects,
audio, MIDI, profiles, logs, or model caches. The current project format is
**schema 6**, including track names/colors and edited note lyrics; schema 3, 4
and 5 projects still open with their track IDs and edits preserved.
Schema 3 detections have unknown note confidence.
Older schemas and unsupported model aliases are rejected. Preferences keep their current settings location. Compatible
onset examples can still be imported from older profiles; legacy session state
is not converted automatically.

Malformed candidate-profile rows, unknown model features, invalid key-analysis
inputs, and invalid tempo curves now raise errors instead of being skipped or
replaced by defaults. Spectrogram-reference failures appear in the status bar
and are not cached as successful measurements. Valid legacy onset-feature
formats remain supported.

The unversioned installer uses `.env` by default (matching `activate.ps1`).
Use `.\install.ps1 -Environment .venv-v2` to update an existing preview
environment, or `-Environment .venv` for another environment. The old
`install-v2.ps1` command is a deprecated forwarding wrapper that keeps its
`.venv-v2` default; the versioned requirements files are compatibility aliases.

For historical access to the retired app, revision
`0a571a3fdcb703465c89b0b266f01daaa12ab07f` is the last pre-cutover snapshot.
Open it in a separate checkout and use that revision's own dependencies and
`python app.py`; do not mix its modules with the current editor.

## 2. Create a project and import the mix

1. **File > New project...** asks for a name, then a parent folder. The project
   is saved in a new folder named after the project; the copied mix and
   separated stems are stored there as well.
2. **File > Import mix...** and choose the full song (WAV or FLAC works best).
   Alternatively, choose **File > Import audio tracks...** in an empty project to make
   a reference mix from the stems. The mix is the timing reference for everything else.
3. The app immediately runs **Edit > Detect tempo, meter, and key** on the mix
   or generated reference.

The imported mix is copied into the project's `audio` folder, so the project
keeps working if you move or delete the original; the whole project folder can
also be moved or renamed. Projects made by earlier versions that still point at
an outside file get a copy the next time you open them (as long as the original
is still there). Save regularly with **File > Save** (Ctrl+S). Save writes directly
to the current project folder without a dialog; it asks for a folder only if
one has not been chosen yet. Closing the window, opening another project, or
creating a new one warns only when there are changes since the last successful
save (including analysis results). A failed or canceled save leaves those
changes unsaved. An asterisk (`*`) after the project name in the window title
marks unsaved changes and disappears after saving or undoing back to the saved
content. Qt manages this marker through the window's modified state. Merely
viewing a project does not trigger the discard warning.

## 3. Count the bars (Mix view)

Choose **Mix** in the **Track** selector. A whole-song CQT overview
above the main amplitude lane has a box marking the visible time range.
Click the overview to center that section in the main view at the current
zoom level. The box follows scrolling and zooming. The overview and amplitude
lane have the same height; the spectrum and note rows below share the remaining space.
The main lane shows the mix amplitude with a line for every detected beat;
the area below is a constant-Q
spectrogram of the mix. The line under the menus summarizes the timing, for
example `120 BPM · 4/4 · Bar 1: 0.350 s · Key: D major`; click **Edit...** to
type values yourself.

Beat colors:

| Color | Meaning |
|---|---|
| Gray | Detected beat, not yet counted into bars |
| Blue | Counted beat |
| Orange | Downbeat (beat 1 of a bar) |
| Yellow | A downbeat you pinned |

Detection usually guesses the tempo but cannot know where bar 1 is, and it
often locks onto eighth notes or half notes. Fix that with **pins**: tell the
app which beats are downbeats, and it counts every other beat from them.

- **Click** a beat to select it. **D** pins it as a downbeat of the bar the app
  suggests, **U** unpins it, **Delete** removes a false beat.
- **Right-click** a beat for *Downbeat of bar N*, *Downbeat of bar...* (type
  the number), *Unpin* and *Remove this beat*. Right-click between beats to
  *Add a beat here*, or to *Clear all pins*.
- **Edit > Clear all pins** also resets downbeat pins without removing beat
  candidates. It is available when pins exist.
- Pin two downbeats several bars apart; the tempo comes from your pins, not
  from the detector's guess. Add more pins where the count drifts.
- The pins and counted beats form the song's tempo map. Bar lines and the
  "Bar N" labels follow it, so a downbeat pinned to bar N sits exactly on the
  Bar N line. If the music speeds up or slows down, the bars get narrower or
  wider instead of drifting away from the pins. A bar that looks squeezed or
  stretched usually means an extra or missed tap, or a pin set to the wrong
  bar. A steady song gets one constant tempo; a drifting one shows "avg" in
  the timing summary. Typing a tempo or bar 1 in **Edit...** replaces the tempo
  map with one constant tempo.
- Exported MIDI carries the tempo map as tempo changes, so it lines up with
  the original recording in a DAW.

You can also count bars while listening to **any stem** (drums, bass, vocals,
or another part). Choose that track to see the same colored
beat markers over its audio and notes. Right-click in the waveform,
spectrogram, or note lanes for the timing menu. A pin uses **exactly where you
right-clicked**, not the nearest detected beat or the note's start; click the
attack you hear or see. If there is no beat there, choosing a downbeat adds
and pins one. Pins are shared by all tracks and the Mix view, not per-stem.
Left-click a beat in the upper lane to select it for **D** / **U**.
Near a beat marker, *Unpin nearby beat* and *Remove nearby beat* let you
manage that marker; downbeat pinning still uses the exact click position.

**Tap downbeats instead.** Check **Edit > Tap downbeats**. The mix plays from
the current window, and you press **Space** on the "one" of every bar. Your
taps appear as markers on the initial keypress; holding Space does not add
repeated taps. Uncheck the item when done (tap at least four bars in
a clear section). The app asks which bar your first tap was, snaps each tap to
the nearest detected beat, pins them, and infers the meter from the beats
between taps. The status line reports how many bars were counted and how late
you tapped on average.

**If the tap arrows consistently land late or early**, use **Edit > Calibrate
tapping...**. It plays a 100 BPM, 4/4 **TICK tock tock tock** pattern. Listen to
one count-in bar, then press **Space on the accented TICK** for eight bars.
Save the measured correction when the run finishes (or use **Finish** after at
least six steady taps). Inconsistent runs ask you to retry.

The correction measures audio-output, keyboard, and your own tapping delay
together; it is not a sound-card-only measurement. It is saved on this machine,
not in the song, and shifts **new** taps and their arrows before snapping.
Existing pins, audio, notes, and the playback cursor are unchanged. Recalibrate
after changing speakers/headphones or audio settings. **Use automatic correction**
in the calibration dialog removes the saved correction and restores the previous
song-based lag estimate. Calibrated taps are not automatically lag-corrected a
second time. This is separate from external MIDI latency in Playback settings.
To check your raw timing without either calibration or the automatic estimate,
choose **Use taps as pressed (no correction)** in that dialog. Automatic correction
runs only after tapping ends; it does not delay live arrow display.

When you are not tapping, **Space** plays and stops. **View > Metronome click**
adds clicks (high on downbeats) so you can hear whether the count lines up.

The stage strip shows **Count bars ✓** once the bars are counted.

## 4. Get stems

Either:

- **Edit > Separate stems...** runs Demucs `htdemucs_6s` on the original mix in
  the background (a few minutes for a full song on a CPU). The first time, the
  app installs Demucs and downloads its model (about 80 MB) automatically.
  Re-running separation updates only tracks linked to the previous separation;
  imported and recorded tracks are never replaced by matching their type.
  Older projects without separation links get new separated tracks on their
  first run in this version. Or:
- **File > Import audio tracks...** accepts WAV, FLAC, AIFF, or AIF files, with or
  without an existing mix. Review the files together in one table: confirm or
  change each detected part type, set its offset if needed, then select **OK**.
  Offsets start at zero; positive moves the audio later, negative earlier.
  Give each track a name. Each file creates a new independent track, even if
  several files have the same part type. The app resamples to the
  reference rate and pads or trims to its length; it never stretches the
  performance. Originals are untouched. When no mix exists, the app creates a
  mono reference by averaging the prepared stems, using the first stem's sample
  rate and the longest aligned duration. It is labeled **Mix (generated reference)**
  in the track selector. The reference is a fixed snapshot: it
  does not automatically change when a stem is replaced or recorded.

Equal lengths alone do not guarantee synchronization. Select a stem and use
**File > Audition stem with mix** from the play cursor: the stem is mostly left
and the mix mostly right. Pause with Space. If alignment needs correction,
use **Track > Replace selected track's audio...** with a different offset.
Explicit replacement keeps
authored note edits at their existing bar/beat positions but clears detected
notes; check the edits after changing alignment.

The types are `mix`, `bass`, `vocals`, `piano`, `guitar`, `drums`, and `other`.
There is no fixed track-count limit: three bass tracks or two other tracks are
allowed. All types support transcription; mix-type tracks use generic pitched
transcription. Every track owns its notes, model settings, and edits.
All piano/guitar/other tracks contribute harmonic context, with all bass and
vocal tracks included in their respective roles.

### Tracks overview and track management

Choose **Tracks** beside the track selector (or **View > Tracks overview**) to
see compact CQT lanes for the timing reference and your audio tracks. The lanes
share the editor's bars, zoom, horizontal position, and playhead. Use the
existing Previous/Next and zoom controls, the horizontal scrollbar, or Ctrl+wheel;
scroll vertically for additional tracks. Click a row to select it, click its CQT
to seek, and double-click the CQT to open that location in **Editor**.
Playback auditions the selected track, not a sum of all tracks.

Previews are loaded in the background with one CQT job at a time and bounded
image caches. Only visible lanes request previews. Errors appear in the status
bar and affected lanes; **View > Retry failed CQT previews** retries them.
Each Tracks-view CQT column covers an **eighth note** (half a quarter note),
aligned to the project Grid rather than a fixed image width. Pinned tempo
changes and bar-1 offsets are respected; partial cells cover the audio's
beginning and end. Each cell retains the strongest energy per pitch bin, so
brief attacks remain visible. Editing timing invalidates the track preview;
changing zoom does not change its musical resolution.

These small previews are for navigation; the Editor retains its detailed CQT
and its existing whole-song overview. Both previews share one full-resolution
CQT computation. Eighth-note pooling does not avoid that computation or reduce
its peak memory use. Longer/faster songs can need more than the former 800
columns. See the [feature plan and measurements](ui-redesign-plan.md#eighth-note-cqt-measurements)
for the measured cache and loading-time tradeoffs. The shared transport below
works in Tracks, Editor, and Chords; synchronized multitrack mixing remains planned.

The **Track** menu renames, colors, reorders, or removes the selected track.
Names and order are saved; MIDI and MusicXML exports use the track names and
project order. Removing a track asks for confirmation, keeps its audio files,
and cannot be undone.

The project still has exactly one timing reference, selected as **Mix**.
Additional mix-type tracks imported through **Import audio tracks** do not
replace it or reset timing. All audio stays on the shared timeline, with one
aligned source per track; this is not a clip arranger or multitrack mixer.

A single MIDI export has 15 independent pitched channels plus the drum channel.
For larger projects, use **File > Export individual MIDI files...** to create a
new folder with one MIDI per selected track (and a separate chord MIDI if chosen).
This avoids channel exhaustion and keeps overlapping parts independent.
Headless commands accept track IDs or unique names/types; use `info` to list IDs.
An ambiguous type or name is rejected instead of choosing an arbitrary track.

### Record a stem over a backing track

Import a backing mix first, or create a reference from stems. For a
Band-in-a-Box song, render a WAV in Band-in-a-Box and import that WAV; direct
MGU import is not supported. Set the play cursor where the performance should
start, then choose **File > Record new track over mix...** and select its type.

Choose a mono input and stereo output on compatible audio devices. Use
headphones to avoid recording the backing through the microphone. The horizontal
input meter works before and during recording: green is below -12 dBFS, yellow
is -12 to -6 dBFS, and red is above -6 dBFS. Adjust the device gain to avoid
clipping. Opening the recording window opens the selected input for metering;
the meter does not save audio.

The **Metronome click** checkbox shares its state with **View > Metronome
click**. When enabled it plays during the one-bar count-in and the backing;
when disabled the one-bar count-in is silent. The app captures only the first
input channel, not the backing or clicks, and does not provide live microphone
monitoring; use your interface's direct monitoring if needed. Stop to finish
early, or record to the end of the backing. If clipping is reported, lower the
input level and retry.

**Calibrate latency...** measures the selected input/output round trip. Turn
off direct input monitoring and lower the output level; connect the selected
line/headphone output to the input with a suitable cable, then run the test.
Never connect a powered speaker output to an input. Alternatively, place a
microphone near a speaker; this also measures sound travel time. The app plays
a short tone and updates **Latency correction** only if it detects the tone
clearly. Reconnect your instrument afterward. The setting is remembered even
if you cancel the recording window; recalibrate after changing devices or
buffer settings. This is separate from MIDI and tapping latency.

**Audition with backing** plays the take from the chosen start. Fine-tune
**Latency correction** if necessary: positive values move the take earlier.
**Record** retries, **Keep take** adds it as a full-length, padded
project stem, and **Cancel** discards it. Save the project after keeping it.
Keeping a take creates a new track even if that type already exists. To replace
one specific track instead, select it and use **Track > Record into selected
track...**; replacing its audio requires confirmation and preserves authored
notes while clearing detected notes.

The devices must support simultaneous input and output at the mix sample rate.
Device errors or dropped buffers are reported; choose compatible devices or
resample the backing externally if necessary. Recording stops at the backing's
end and does not extend the project.

## 5. Transcribe and correct notes

Choose a stem in **Track**. The app chooses its transcription method; there
are no model/source selectors or low-level vocal tuning controls. Use the
**AI notes: None -- All** confidence slider to control which proposals are shown.

Bass, piano and guitar automatically use strict Basic Pitch candidates
(onset 0.7, frame 0.45) with spectral dictionary support, following the tested
precision-first route. The dictionary learns from authored/confirmed notes at
their actual MIDI pitches, never from unreviewed generated proposals. Add or
confirm complete notes, including chord voices where applicable, to teach the
instrument's sound. Before any eligible reviews, generic harmonic atoms provide
the explicit control. There is no bass octave compensation or automatic MIDI
transposition.

The app refits after reviewed note changes, including undo, while retaining
reusable neural evidence and preserving authored notes. Unlike the controlled
benchmark's four fully reviewed bars, interactive calibration uses the notes
the user has actually authored/confirmed; incomplete chord reviews can give
less reliable templates. The tested per-instrument support cutoffs remain fixed.
Spectral support indicates a sounding pitch, not proof of a fresh attack;
this integration does not add a sidechain-compression or Demucs-dropout decoder.

New drums, vocals and other tracks retain their automatic ADTOF, pYIN and Basic
Pitch defaults. Saved legacy backend settings remain readable. Bass/piano/guitar
switch to the new route on their next GUI analysis, retaining authored notes and
the confidence position; previously generated notes are replaced only as the
requested analysis regions publish. CLI backend options remain for reproducibility.

### YourMT3+ background results and provenance

YourMT3+ inference runs in its own worker/subprocess, independent of the
ordinary analysis lane. Other model results, editing and navigation do not
wait for it. A separate status field reports queueing, model loading, segment
progress, decoding, cancellation and failures. Duplicate requests for the same
track/input are not launched twice. Changing its model or source cancels that
track's job; changing/opening projects or importing a new mix cancels all jobs.
Publication tokens reject results after audio, grid, model, source or edits change.
Esc/Cancel also terminates the inference subprocess, including during loading.

Legacy projects and the CLI can retain **Stem-derived** or **Full-mix-derived** YourMT3+ output.
Both outputs are cached separately; no source is silently substituted.
Full-mix evidence retains all decoded instruments; piano/guitar track proposals
select GM program families 0-7/24-31, and drums select drum flags. Stem-derived
pitched proposals keep all non-drum predictions, including instrument
misclassifications. The full-mix option is especially useful for piano:
reviewed mix F1 was 0.810 versus 0.722 on the piano stem. These are historical
scores, not retuned defaults. Visible-bar analysis publishes only its requested
interval, even though the reusable inference covers the whole input.
CLI: `transcribe <project> piano --source mix` (select `yourmt3` on that track first).

### Disposable evidence cache and threshold replay

Inference evidence lives under the app's **`cache/inference/v1`** folder
(`ATM_CACHE_DIR` overrides the cache root), not in project manifests or benchmark
evidence directories. Reopening, switching models and changing decoding
thresholds reuse it. Deleting the cache folder is safe: missing evidence is
regenerated when needed without cache-missing warnings or dialogs.
Actual invalid/corrupt entries report an explicit error naming the entry to
delete; they are not silently discarded or overwritten.

Keys include content hashes, mix/stem role provenance, model/package and
checkpoint identity, inference parameters and evidence schema version.
Writes are atomic, arrays are validated/checksummed, and per-key OS locks avoid
duplicate inference. The two compatible madmom combinations share CREPE-full
evidence for matching audio crops. Instrumental CREPE/madmom, Basic Pitch and
Piano HR inference now use bounded crops with overlapping context;
file-based crop keys also include their time bounds, separate from older
whole-file archives. Completed crops survive navigation and can be reused after
reopening a project. Preserved evidence includes Basic Pitch onset/frame/contour matrices;
Piano HR continuous onset/offset/frame/velocity and pedal planes; untouched
CREPE pitch-bin activations, unmasked F0, periodicity and smoothed periodicity;
pYIN unmasked F0, voiced flags/probabilities; madmom onset curves; ADTOF class
activations/novelty; and YourMT3+ decoded note times, pitches, programs,
velocities and drum flags. Neural vocal windows retain their existing bounds.
Threshold-dependent grid notes and feedback are replayed separately from
these inference archives, not treated as reusable neural evidence.

The **AI notes: None -- All** slider filters existing predictions using their
model-specific evidence scores; it does not change decoder thresholds or rerun
inference. Saved legacy vocal parameters remain readable, but their UI controls
have been removed. The backend
`decoder_parameters` API supports native onset/frame thresholds for Basic
Pitch/Piano HR, onset/voicing thresholds for instrumental madmom, novelty
thresholds for ADTOF, and voicing thresholds for legacy CREPE/pYIN. These are
not a shared calibrated confidence scale. Zero does not create every possible
note: local maxima, frequency ranges, voicing/energy, duration, grid and
structural decoding policies still apply.

**YourMT3+ does not support faithful confidence replay.** Inspection of the
validated adapter's `forward`/`decode`, vendored `inference_file`, and
`t5mod_helper` generation confirms that token logits are reduced to argmax
IDs and not returned/retained; teacher-forced loss is absent without reference
tokens. Decode returns MIDI notes/programs/drum flags/velocities, not note
probabilities. Retaining autoregressive token scores and defining a defensible
token-to-note confidence would require a materially different interface and
semantics. Velocity is never used as confidence. Threshold requests for this
backend are explicitly rejected. YourMT3+ notes have unknown confidence: they appear at **All** and
are hidden at lower slider positions, without treating velocity as confidence.

Validation covers the app's model choices/project schema, worker cancellation
and stale publication, disk-cache reuse/invalidation/corruption, and native
threshold replay. Opt-in real-checkpoint smoke tests exercise all 19 exposed
role/model/source combinations, reopen the project, and forbid neural inference
while replaying cached evidence (including thresholds 0, 0.8 and 1).
Run these opt-in tests with both GPU/auto and CPU settings; benchmark scores/references are not
changed. To repeat the real-model check in a provisioned environment:

```powershell
$env:ATM_RUN_MODEL_TESTS = "1"
$env:ATM_DEVICE = "auto" # repeat with "cpu"
python -m unittest tests.test_models_live
```

### Choosing how many AI notes to keep

Each instrument track has an **AI notes: None -- All** slider. At the far left,
all AI-generated notes are hidden so you can start from scratch; move slightly
right to keep only notes with the strongest detection evidence. At the far
right, all notes returned by the detector are included, even low-confidence
ones. Manual edits and imported MIDI remain visible at every position.

The filter applies to the whole track, playback, MIDI, and MusicXML export.
It does not delete predictions, train the model, or rerun detection. Moving it
back restores filtered notes, except notes you explicitly deleted. The position
is saved per track and supports Undo/Redo.

Evidence scores are model-specific, not calibrated probabilities: Basic Pitch
uses its note activation, Piano-HR uses pitch-frame activation (not key velocity),
drums use hit strength, and monophonic models use pitch-frame agreement.
The automatic dictionary route uses normalized pitch support over the first
200 ms of each candidate, not note velocity or a calibrated probability.
Older saved detections have unknown scores and appear only at **All**; analyze
again to obtain scores. **All** includes the detector's returned candidates,
not notes excluded by its internal decoder thresholds or pitch range.
New saves use project schema 6; schema 3, 4 and 5 projects still open, but older app
versions cannot read new saves.

### Running detection

With **Transcription > Reanalyze after edits** checked (the default), the visible bars
are analyzed first, then nearby undisplayed bars and the rest of the active
track in the background. **Transcription > Analyze visible bars** only processes the
displayed range; **Analyze whole track** also starts with the visible range.
The first visible chunk is one meter beat, then chunks finish the current bar
and continue one bar at a time. Notes appear after each completed chunk rather
than waiting for the song. Status messages identify visible/background work,
the bar, track coverage and CREPE frame progress/device. Initial model loading
and note-dynamics preparation can take longer than later chunks on a CPU.

**Cancel analysis** (Esc, or the button in the status bar) stops it. Unchecking
**Reanalyze after edits** stops automatic analysis and its background continuation.
Neural syllable-aware vocal models remain visible-only, with their existing
window semantics; they no longer impose a process-wide four-thread PyTorch cap.
CREPE uses small interruptible CPU frame batches, then decodes the full crop
together to preserve pitch continuity. `ATM_CREPE_BATCH_SIZE` overrides the
batch size if explicit tuning is needed; the model capacity is unchanged.
YourMT3+ retains its separate whole-file worker. ADTOF keeps its shared
whole-stem evidence and drum-velocity normalization, but publishes requested
chunks separately after that evidence is ready.
Learned onset features use padded local chroma windows; imported legacy onset
profiles retain their whole-stem features for compatibility. Harmonic note
velocity still uses the same whole-stem loudness reference.
Background activity messages clear when the task finishes or stops after cancellation.
Errors and result summaries remain visible.
Status messages stay on one line without resizing the piano roll; hover over
the status text to read the full message, including any original line breaks.

**Navigate** with **Previous** / **Next** (Left / Right arrow, or PgUp / PgDn);
each step scrolls half a screen. The label between them
shows the visible bars. **|<<** in the navigation row (also **Home** or **View > Rewind to start**)
stops playback and moves the green play cursor to the start of the screen.
Press Home again there to return to the beginning of the song.
Holding an arrow key does not queue every bar: automatic analysis waits for
navigation to settle, cancels obsolete work, and keeps at most one pending
request in the ordinary analysis lane, replacing older requests with the latest.
Holding Left at bar 1 leaves that window's analysis running.
YourMT3+ uses its separate lane with at most one pending retry per track;
unchanged input is not queued again.
**Zoom out (-)** / **Zoom in (+)** next to the navigation buttons (also
Ctrl + mouse wheel, View > Zoom, Ctrl+- / Ctrl+=) show 1, 2, 4, 8 or 16 bars per
screen; the readout beside the buttons shows the current setting. **Up / Down arrows**
shift the piano-roll view up / down one octave without transposing notes, stopping
at MIDI pitches 0 and 127. The plain mouse wheel scrolls pitch; **Ctrl + Shift + wheel**
zooms pitch (not in the drums view). **Grid** sets the editing step (1/4 to 1/32, including
triplets).

Vertical roll lines come only from the musical grid: white bar lines, muted
orange-gray beat lines, and darker blue-gray subdivision lines set by **Grid**.
Onset and detected-beat markers stay in the upper lane without adding or
recoloring lines through the roll.

The piano roll shows the stem's spectrogram behind the notes: a sustained
pitch is a bright horizontal band. Brightness is measured against the loudest
moment of the whole stem, so bars where the instrument is silent stay dark
(the spectrum appears a moment after a stem is first shown, once that level is
measured). The chords view's pitch-class strip is scaled to the whole song the
same way, on a 40 dB log scale so weaker chord tones still show. Notes are hollow
rectangles so the spectrum remains visible underneath. Dashed outlines are AI
proposals; solid outlines are confirmed, manually drawn, or imported notes.
Unselected outlines are 2 logical pixels wide and slightly translucent; selected
outlines are 3 logical pixels wide and opaque, keeping their dashed or solid
pattern. AI outlines use long 8-pixel dashes with 4-pixel gaps. These dimensions
scale with the display's pixel density. Dark themes use white outlines
and light themes use dark outlines, with a subtle contrasting halo for visibility
over the spectrum. A small accent-colored top-left corner marks out-of-key notes.
**Hover over a note** to see its name, the bar and beat it starts
on, its length and velocity.

**Left-click a dashed note to confirm it.** Its outline becomes solid,
keeping its pitch, timing, and velocity, and stays visible even with **AI notes**
set to **None**. Confirmation is saved and supports Undo/Redo; clicking a solid
note just selects it. A click on the release edge also confirms; dragging the
edge still resizes. Right-click and choose **Info...** to open the note dialog
without confirming merely by opening it.

### Local feedback collection

**Transcription > Feedback > Capture local edit feedback** is enabled by default.
Confirmations, additions, deletions, pitch/timing/velocity/lyric edits, splits,
joins, rests, onset edits, clears and Undo/Redo are recorded immediately, even
before the project has been saved. In the staff view, use the note's context
menu **Confirm note**; selecting or auditioning a staff note does not confirm it.
The piano roll's dashed-note click confirmation is unchanged.

The versioned journal is separate from the project and disposable inference
cache. On Windows it lives at
`%LOCALAPPDATA%\audio-to-midi\feedback\feedback.sqlite3`, outside OneDrive.
Set `ATM_FEEDBACK_DIR` before launching to choose another local folder.
It records note values, original proposal confidence when available, audio
content hashes, grid/decoder configuration, installed package versions and an
application code fingerprint. It does **not** copy audio, lyrics, project names,
absolute media paths, or upload anything. Provenance describes the configuration
at the edit, not a guaranteed historical checkpoint identity for older proposals.

**Export this project's feedback...** writes a local JSON-lines file for later
analysis. Keep the associated project/audio separately if you want to reproduce
the musical context. Exports contain musical note data; review sharing and source
rights before sending them elsewhere.

Capture failures are shown explicitly and roll back the affected note edit or
Undo/Redo, rather than silently losing its training data. You can disable capture
to keep editing without a journal. Re-enabling starts a new diagnostic epoch so
unrecorded edits cannot silently leave stale training decisions active.

**Song feedback diagnostics...** runs a small, read-only contextual fit from
captured, scored confirmations/rejections and matched user additions. It uses a
raw-confidence prior, not the offline-trained benchmark prior, a diagnostic
cutoff of 0.5 and at least five eligible reviews. It shows how many proposals
would differ; it never changes generated notes, authored notes, or the AI slider,
and these counts are not accuracy measurements. Missing additions without
matching model confidence are retained in the journal but not fitted by this
diagnostic. Timing/velocity/lyric/structural edits are not blindly turned into
wrong-pitch labels; undo/redo reverses the original decisions. Actual automatic
song-specific reranking remains disabled pending real-stem validation.

Velocity comes from how loud the note is in its stem: the power at the note's
pitch and its first harmonics over the note's first 200 ms, compared with the
loudest notes of the whole stem (General MIDI curve, so 12 dB quieter is about
half the velocity). This applies to bass, legacy vocals and Basic Pitch; the piano_hr
model predicts piano key velocities itself. Drum velocity is the RMS level at
each hit in that kit piece's band (kick 30-150 Hz, snare 150 Hz-5 kHz, toms
60-600 Hz, hi-hat 6-16 kHz, cymbals 4-16 kHz), so a kick and a hi-hat on the
same beat are measured separately; each piece is scaled to its own loudest
hits. YourMT3+ preserves its decoded velocities, without interpreting them as
confidence. Notes you draw start at 100.

### Syllable-aware vocals

New vocal tracks use pYIN automatically. Saved projects using MADMoM + CREPE
or FCPE retain their syllable-aware behavior and saved parameters; model and
tuning selectors are no longer exposed. MADMoM's non-commercial checkpoint
terms still require acknowledgement when applicable.

Separate syllables, including repeats of the same pitch, leave **half the
selected grid cell** between notes. Pitch changes within one syllable have
**exactly touching** note ends/starts, with continuous built-in synth playback.
For example, Grid **1/4** is a quarter-note cell, so its articulation gap is
an eighth note. These are musical-time gaps that follow tempo pins, not fixed
millisecond silences. Natural phrase rests can be longer. A coarse grid merges
nearby proposals; use a finer grid if syllables or slur notes disappear.

These models analyze and replace notes/onset markers **only in the displayed
bars**. Moving or zooming the view cancels pending work and prevents an old
window's result being published. Saved settings reuse that crop's neural
evidence, without updating hidden notes. Existing notes that cross a window
edge keep their outside fragments; those protected edges are not rewritten to
force an articulation gap. Whole-track analysis is disabled for these models.
Review successive windows to build coverage; export can explicitly export
partial coverage but never silently transcribes the rest.

The project key gently corrects an out-of-key pitch by at most one semitone.
Velocity uses the visible crop's RMS energy rather than whole-stem harmonic
power. Direct onset additions/removals and corrected held notes still guide
boundaries, and authored notes remain protected. Legacy learned onset-feature
profiles are retained for legacy models, but are not used/imported by these
neural models; their saved neural threshold sets acceptance instead.

#### Local lyrics and word timing

Pitch, musical attacks, and words are separate evidence. MADMoM proposes
acoustic attacks, not linguistic syllables. The optional **Whisper + stable-ts**
workflow recognizes words or aligns a supplied UTF-8 lyric file to a vocal
stem. In the main app, select a vocals track and choose **Transcription > Detect vocal
words...**. The app automatically uses **small.en**.
This processes the full vocal stem in the background, independently of the
selected pitch/attack model. Optional packages and weights install/download on
first use after confirmation. **Cancel analysis** discards unfinished results;
cancellation is checked between Whisper windows, not during a model download.

To use existing results, choose **Transcription > Import vocal word timings...** and
select a JSON file produced by the command below. If it contains both analyses,
choose **Detected words** for actual recognition, or explicitly choose
**Supplied lyrics (alignment only)**. The source audio checksum must match the
active stem; a transcript from a different mix or stem is rejected.

Words are centered horizontally and vertically **inside their matching
piano-roll notes**. Each positive-duration word is assigned to the note with
the greatest time overlap (ties prefer the closest attack); a word spanning
several pitches is shown only once. Multiple words on one note share a label.
Notes and note boundaries are never changed by word detection. Short notes
clip long labels: zoom in, or hover for the complete text. Words with no
overlapping note remain saved for later note generation; zero-duration words
are retained but not displayed.

If detection reports **0 notes labeled**, check its explanation. There may be
no musical notes yet, the AI notes slider/edits may hide them, or the analyzed
notes may not overlap the detected words. The status shows the first timed
word's audio time and bar number, and the existing notes' time span when they
do not overlap. Whisper can skip a spoken or sung intro: analyzing bars 1-2
does not label those notes if recognition starts later. Navigate to the
reported bar and **Analyze visible bars**; saved words match newly generated
notes automatically. Note publication also reports its word-label count.
Do not shift the bar-1 offset merely to force labels onto unrelated notes.

Word timestamps stay in audio seconds and are matched again after note edits,
model changes, or tempo-map changes. Analyzing another view does not erase
words elsewhere. Save the project to preserve annotations; word import and
detection support Undo/Redo. Replacing the vocal stem clears its old words.
MusicXML score export includes the displayed vocal lyrics below their matching
notes, including manual edits and explicit clears. MIDI export does not include
lyrics.

```powershell
python -m pip install "stable-ts>=2.19,<3"
python -m audio_to_midi lyrics ".\vocals.wav" ".\words.json" --lyrics ".\lyrics.txt" --transcribe --model small.en
```

Omit `--lyrics` for automatic recognition only. With `--lyrics`, the default
is known-text alignment; add `--transcribe` to also run independent recognition
**without** feeding the supplied lyrics as a prompt. Standalone section
headings such as `Verse 1`, `[Chorus]`, and `Outro` are removed; parenthesized
sung words are preserved. Expand repeats explicitly in the lyric file.

The default `base.en` checkpoint is a smaller CPU-friendly starting point;
`small.en` is slower and often more accurate. Use a multilingual Whisper
checkpoint and `--language` for other languages. Model weights download on
first use; inference stays local. Audio is decoded with soundfile and passed
as a 16 kHz waveform, without an external FFmpeg requirement. Whisper and
stable-ts are MIT projects; stable-ts upstream development is currently paused.

Output JSON records word start/end seconds, model word probabilities (not
calibrated singing confidence), provenance hashes, and warnings. Existing
output files are never overwritten. Zero-duration words are retained and
flagged as unaligned rather than hidden. Known-text alignment **does not**
verify that supplied words were sung. Review both text and timing: Whisper
can hallucinate words, miss singing, or confuse backing voices. Word timings
are **not syllable/phoneme timings** and must not automatically split every
word into a single MIDI note; sustained melismas can span several pitches.

Two openly reusable reference recordings with sung words:

- [Twinkle Twinkle Little Star, sung by Dcoetzee (CC0)](https://commons.wikimedia.org/wiki/File:Twinkle_Twinkle_Little_Star_-_sung_with_full_lyrics.ogg):
  solo a cappella; useful for monophonic pitch and words.
- [Angels We Have Heard on High, U.S. Army Band chorus (public domain)](https://commons.wikimedia.org/wiki/File:U.S._Army_Band_-_Angels_We_Have_Heard_on_High.ogg):
  choral a cappella; a stress case for melismas/overlapping voices, **not**
  monophonic pitch ground truth. Review the recording's licensing page for
  your jurisdiction.

Demucs isolates vocals from instruments, not individual singers. Keep the
original recordings and licensing/source information alongside locally
generated stems. Neither these recordings nor supplied lyrics are bundled
with the application.

There are no editing modes: left-click adds or selects; right-click opens
a context menu with note information and timing controls.

### Extract an instrument from a stem (experimental)

Select **any stem track** with resolved MIDI notes, including **vocals, drums,
bass, piano, guitar and other**, then choose
**File > Extract instrument from stem (experimental)...**. Choose an output
parent outside the source project/media. The app creates a new timestamped
folder, without changing the project, source audio or existing exports.
The extraction snapshots the current Grid and resolved notes, including
unsaved edits and the detection-level filter; it does not retranscribe.

**Every resolved note across the full stem is considered**: no first-three-bar
restriction, six-example cap or most-frequent-pitch shortlist. Individual
measured note trajectories contribute to the tensor rather than being collapsed
into just a few consensus samples. Pitch-aware onsets and adaptive complete
post-attack spectral windows support long and short notes. Unusable notes are
explicitly listed with their IDs and reasons in the audit and completion summary.
Overlaps are included as mixed observations with reduced fitting weight; the
feature cannot certify isolation of chord tones or simultaneous drum voices.
Release fits are measured when possible; unsupported releases are explicitly
labeled provisional at 150 ms.
A mixed-instrument stem is not guaranteed to produce one isolated instrument.
No usable material, missing media and invalid audio fail explicitly. Vocal
presets retain sampled articulation/vowels, not controllable lyrics or an
independent singing-voice model.

The worker builds new full-bin sustain extensions and a tensor with a fixed
20% generated-observation fitting budget per pitched note. Training extensions use
64 projection passes with the equivalent compiled full-bin transforms; final
pitched samples use four fast passes.
The app owns its DSP and preset helpers in `audio_to_midi/sampler`; extraction
does not import or require the local `experimental` tools or listening reports.
One worker/native thread limits memory pressure. Bass has E0-E3 roots, playable
C0-B3; Other has E3-E6 roots, playable C3-B6, extended if the observed range
exceeds those defaults. Other pitched roles derive octave roots from their
observed range. Pitched instruments have modeled velocities
40/80/120, overlapping pitch/velocity zones with linear blends, and long loops
with one baked 120 ms crossfade. Crossfades are on by default: velocity blends
use per-voice modulation, so a new note does not change held notes; pitch blends
use fixed per-key gains. The weights sum to one, avoiding an overlap gain boost.
These presets require **Decent Sampler 1.14.2 or newer**.
Loud layers target **-12 dBFS sustain RMS**, 6 dB above the earlier app default,
with one shared gain per root to preserve layer dynamics. A **-1 dBFS WAV peak
ceiling** can prevent transient-heavy roots from reaching that target.
Preset volume adds 5.3 dB to compensate Decent Sampler's documented default
output attenuation; this is not a polyphonic output-peak guarantee. Adjust the
sampler's master volume for your mix. No compression is baked into the WAVs.
Extrapolated pitches/velocities are predictions, not newly recorded samples.
**Drums** use categorical GM note identities, not harmonic retuning. Each usable
detected drum key has three one-shot layers with no sustain extension or loop;
`ampEnvEnabled=false` lets hits finish after note-off, and peak calibration
preserves relative layer dynamics. Their velocity layers crossfade too, but
different GM keys never blend. No invented octave drum mapping is used.

Full-stem tensor regression uses all included observations in bounded blocks,
instead of constructing the small experiment's dense quadratic Gaussian-process
covariance matrix. The pitch-relative tensor grid has up to 2049 bins (257
native-frequency bins for drums); the synthesis carrier still retains every
native FFT bin. This is weighted spectral kernel regression, not a calibrated
Gaussian-process posterior. Only a representative attack/carrier per pitch is
retained for export; that does **not** reduce the notes contributing training
observations. Sample counts vary with the pitch range or detected drum keys.

Progress appears in the status bar. **Cancel** stops the subprocess, including
long native processing stages. Completed unscaled renders survive in the
output parent's `.instrument-render-cache`; retrying with the same stem/notes
reuses valid entries. Changed inputs or synthesis code invalidate those entries.
Only a validated successful export is published; cancelled/failed staging
files are removed. The cache is outside the source project and can be removed
when no extraction is running if disk space is needed.
Extraction requires at least 1 GiB free disk space and rejects inputs requiring
more than 512 MiB of decoded source audio. Long stems may need shorter sources.

Open `Instrument/<StemRole>.dspreset` in Decent Sampler;
leave `Samples` beside the preset. The completion dialog can open the output
folder. A ZIP, source/sample audit, newly generated tensor arrays, timings and
a listening report are also provided. Preview release rendering approximates
the sampler; native Decent Sampler playback is not automatically validated.
The earlier small bass experiment took about 45 seconds; full-note training
does more work: the verified 117-note full bass extraction took about **9 minutes
23 seconds**, including all notes with no exclusions. Timings exclude separation and
transcription and are not a guarantee for other material.

### Time-aligned standard notation

Track views show an editable staff below the CQT, initially just tall enough
for one staff and its toolbar. Maximizing gives extra height to the CQT.
Drag the divider to resize
or collapse it. Piano uses a grand staff; drums use the exported percussion
positions and noteheads, including kit pieces hidden in the five-lane roll.
Scroll over the staff to see lower staves; Ctrl+wheel changes the shared
visible bar window.

The staff and CQT share an audio-linear horizontal axis, including counted
tempo changes. A notehead is centered directly under its original CQT note
attack, even when that attack is off the export grid. Tied continuations
appear at their score boundaries. **Export rhythm** controls the notation
quantization and is also the default in **File > Export score (MusicXML)**.
Changing that export selection updates the staff as well.

Note values, rests, ties, beams, clefs, octave conventions, drum mappings,
chord symbols and lyrics come from the same full-score generator as MusicXML
export. Displaying a window does not regenerate its rhythm in isolation.
The active track shows its part of the full score; chord symbols appear on
the top pitched part, as in the full-score export. A differently scoped export
can place chord symbols on a different part.
When a sustained duration fits a single dotted note within a measure, both
the staff and export prefer that dot over equivalent tied fragments, including
offbeat attacks. Ties remain where necessary, especially across bar lines.
This does not create dotted notes just to absorb silence.

Export cleanup can extend a short release or snap an onset without changing
project notes. Consequently, the displayed note value can differ from the
CQT rectangle's exact length; hover a notehead to see its source timing and
exported fragment value. Conventional notation programs use engraved spacing,
so MuseScore will show the same musical notation, not this audio-linear layout.
At wide zooms symbols may overlap rather than shifting noteheads away from
their true attack positions; zoom in to inspect them.

Click a notehead to select and audition its source note. A click alone does
not confirm an AI detection. Drag a notehead left/right to move its start on
the editor grid, or up/down to change pitch by staff lines/spaces, following
the key signature. Hold Shift while dragging vertically to move chromatically,
one semitone per staff step. Bass/guitar written octaves are converted back
to sounding MIDI pitches; piano uses the destination clef and conventional
treble/bass split. Drum heads move between exported kit positions; horizontal
drags retain the original GM hit, including open hi-hats.

Both views preview the move without changing project notes. Releasing applies
one undoable correction and refreshes the CQT, notation and export source.
Moving a tied continuation moves the entire source note, not just that
fragment. Duration, velocity and lyric are retained; release is clipped at
the audio end or next same-pitch attack, as in CQT editing. Pure vertical
drags retain an unsnapped original onset. Esc cancels a drag. Changing tracks
or navigating cancels it too; a score update during dragging reports that
the drag was cancelled rather than editing a stale note.

Right-click a notehead for the existing note menu, including **Info...** to
edit duration and other properties, plus delete/join/split and vocal lyric
actions. **Delete** and Undo/Redo work through the shared editor. Clicking
blank staff space seeks the shared playback cursor. CQT edits update notation
and staff edits update the CQT; there is no separate editable score.

Use **View > CQT / notation theme > Dark / Light** to change both displays.
Each submenu contains four palettes: Dark has **Classic**, **Yellow to blue**,
**Green to magenta**, and **Blue to amber**; Light has **Saved gradient** plus
the same three hue paths, each covering approximately half the hue spectrum
(180 degrees). The saved light gradient runs through cream,
yellow-green, green, blue and black. The HSL light palettes increase saturation
and darken with energy; their dark counterparts increase saturation and brighten.
Staff ink, note colors, grid lines, selection and playback indicators match the
chosen light or dark appearance. The choice is remembered between launches.

Every display theme uses three CQT bins per half step (36 per octave) by default.
Theme switching recolors the cached spectrum without recomputing it. Model and
chord-analysis CQT inputs retain their existing resolution.
There is no extra sharpness/suppression filter. Theme changes do not rerun
transcription, modify project notes, or change MIDI/MusicXML exports.

Hover over the CQT to show a short, thin white line at the cursor's exact pitch
and gray lines at the first five overtones (2x through 6x its frequency).
These guides follow the cursor's time position, helping distinguish harmonics
from chord notes. Guides outside the displayed spectrum are clipped, and all
guides disappear when the pointer leaves the CQT.

Music glyphs are bundled locally from
[Steinberg's Bravura](https://github.com/steinbergmedia/bravura), revision
`37b194378b710cc40e406ab6c4b07608bb9548ae`, under the
[SIL Open Font License](../audio_to_midi/assets/OFL.txt). Rendering needs no
browser, extra dependency, network connection or installed music font.
Notation text uses bundled
[Adobe Source Sans 3](https://github.com/adobe-fonts/source-sans), revision
`87b37a2daaed80fcb8e8ccb0085c4d72ddade12e`, also under the
[SIL Open Font License](../audio_to_midi/assets/SourceSans3-OFL.txt), so lyrics
and labels remain readable on systems without available desktop fonts.

### CQT note editing

| Action | Result |
|---|---|
| Click an empty cell | Add a note using the **New note** dropdown length |
| Drag from an empty cell | Add a note and set its length, with the end snapping to half-grid intervals |
| Left-click a note | Select it; confirm a dashed AI note as a solid authored note |
| Left-click and drag a note's body | Move its start on the selected grid and change its pitch (or drum lane), with a live preview; release to apply one undoable edit |
| Drag a note's right edge | Change its length, snapping the end to half-grid intervals |
| **Delete** | Reject the selected note (that pitch stays silent there) |
| Right-click a note | Select it and open **Delete**, **Info...**, **Join with next note**, **Split note**; vocals also offer **Edit lyric...** |
| Right-click empty space | *Rest for this beat* / *Rest for this bar* (silence all pitches), plus timing controls |
| Click the onset lane | Select a detected beat, or add an onset (note-attack boundary) away from beat markers |
| Right-click the onset lane | Open timing controls and **Remove onset here** |

Note starts stay on the selected grid; dragged note ends can land halfway
between grid lines, with a minimum length of half a grid cell. Extend a note
to the next note's start for connected (legato) playback, or leave a half-grid
gap for a separate articulation. **New note** offers 1/16 through 1 whole
note in sixteenth-note increments, displayed as reduced fractions
(1/16, 1/8, 3/16, 1/4, and so on), independently of the grid and
meter. It defaults to 1/4 (a quarter note) and remembers your selection
between launches. Dragging from an empty cell overrides this click length.
Notes still stop at the audio end or the next note of the same pitch.

**Accept all on screen**, beside the **AI notes** slider (also in **Edit**),
confirms all displayed AI notes in the active track's current bar window,
at all pitches. It respects the slider and existing edits, leaves other
tracks and notes outside the window unchanged, and keeps each note's full
length even if it crosses the window boundary. Already authored notes are
unchanged. The whole batch supports one Undo/Redo step; save the project
to retain the confirmations.

Moving keeps the note's length, velocity and lyric, but clips its release at
the audio end or the next note of the same pitch, as other note edits do.
Dragging left cannot move a note before beat zero. A click without dragging
still selects/confirms the note; **Info...** in its context menu opens note details.

Opening a note menu does not confirm or delete the note. **Info...** opens
the existing note editor. **Join with next note** combines the selected note
with the next later attack (preferring its pitch for simultaneous candidates),
including any gap, and keeps the selected note's pitch and velocity.
Simultaneous chord tones are not joined. The action is disabled on the last
note; a join that would overwrite another same-pitch note is rejected.
**Split note** divides at the right-click position, snapped to the selected
grid, and is disabled if that position is not inside the note. Both results
become solid-outline authored notes and retain the original pitch and velocity.
These operations support Undo/Redo.

On vocals, **Edit lyric...** starts with the note's detected or edited text.
It can also add text without running recognition. A changed lyric confirms
the note, stays centered on it, and follows subsequent note edits. Empty text
explicitly clears the label, rather than restoring automatic recognition.
Splitting keeps an edited lyric on the first half only; joining combines the
two displayed lyrics when either has been edited. Without manual edits,
recognized words continue to match by their audio times. Save the project to
keep edits (schema 6; older schema 3/4/5 projects remain readable).

Onset markers follow the resolved note starts: simultaneous notes share one
marker, and a marker disappears when its last note is removed or moved.
Detected candidates with no note are not shown as onsets. Clicking the onset
lane away from a detected beat still teaches an attack boundary for reanalysis, but it only shows a
marker once a note actually starts there.

**Info...** in the note context menu opens a small editor with its bar, beat,
length in beats, pitch and velocity, plus **Delete note**. Beats accept
`2 1/2`, `5/2` or `2.5`; pitches accept `Eb4` or `63`.
The context menu also offers shared beat/downbeat controls at the exact
clicked audio position. Detect beats first to enable timing actions.
The upper lane shows counted beats and pins alongside note onsets.
Starts must fit the selected grid; note ends can use half-grid intervals,
just like dragging.

**Drums** have their own view: the spectrogram fills the top half, and below it
are drum lanes instead of piano keys. New tracks start with five lanes:
Cymbal, Hi-hat, Tom, Snare and Kick (MIDI notes 49, 42, 47, 38 and 36).
Other pitches already in the track get their own rows automatically: open
hi-hat 46 stays separate from closed hi-hat 42, and toms, ride/crash, and unusual
percussion are not hidden or silently collapsed. Simultaneous hits stay
independently editable. Scroll the mouse wheel over the drum roll, or use its
vertical scrollbar, when there are more rows than fit on screen.
Rows stay at their compact 20-pixel height even when the window is maximized.
Drag a lane name up or down to reorder it. Right-click a lane name for
**Add lane above** or **Add lane below**; the new lane uses an unused drum output.
Click a lane name to choose a drum from the dropdown (the small arrow appears
on hover). This updates its name and remaps existing and future hits; outputs
already assigned to other lanes are excluded. Reordering, insertion, and drum
selection are saved with the track and support Undo/Redo.

Choose **Transcription > Drum lanes...** to rename a lane or select its MIDI output
from 0-127; standard GM notes include instrument names. **Add lane** creates
another row. For a new lane, choose its **Learning type** explicitly if its
custom output number does not describe the sound under General MIDI (for
example, a tom routed to MIDI 80). Automatic uses the new lane's GM note.
Existing lanes keep their original learning type when their output changes.
The starter Tom lane remains broad ADTOF tom evidence, not a claim that every
native hit is a correctly classified mid tom.

**Apply remaps existing and future hits in the changed lane**, including
authored/generated notes and pitch-specific rejections/feedback. Timing,
velocity and simultaneous notes on other lanes are preserved. Duplicate output
assignments are rejected rather than silently merging rows. Lane settings are
saved per track, support Undo/Redo, and refresh pending analysis safely.
Playback, MIDI export (percussion channel 10) and MusicXML use the chosen output.
Changing only a lane's name does not transpose its hits.

With **ADTOF**, confirming or adding a hit also teaches positive acoustic
fingerprints for this song. Up to ten overlapping micro-clusters per drum
family match different mixtures: a tom with a snare or cymbal wash can still
teach that tom independently, without turning other simultaneous drums off.
Prior cymbal wash is context, not a new cymbal onset label.
Review anywhere and in any order; there is no four-bar or 50-hit limit.
With automatic analysis enabled, each correction refreshes proposals through
the existing background worker. Otherwise, request analysis to apply edits.

Deleted hits remain rejected at their edited positions and still teach ADTOF's
threshold/relabel logic. Acoustic negative propagation is deliberately disabled;
untouched notes and absent classes are unknown, not negative examples.
Authored notes and rejections retain precedence over generated proposals.
Undo/Redo and saved projects replay the current corrections rather than
accumulating stale positive fingerprints.

Acoustic features and clusters are built lazily after the first positive
correction, on one CPU thread in the analysis worker. Subsequent corrections
reuse them and cached ADTOF activations, without rerunning the neural network.
Only derived caches are disposable; edits stay in the project.
Older ADTOF proposal coverage is invalidated once for the new postprocessing
policy; cached neural evidence is still reusable.
Fingerprint proposals use acoustic similarity for the **AI notes** filter,
not a calibrated model probability; native ADTOF proposals retain hit strength.
Kit pieces outside ADTOF's five families use generic acoustic features and
broadband hit loudness, and remain preserved in export.
This ports the positive-only experimental approach, not its fixed review
window: clusters fit unlabelled candidate hits and new user additions are
transformed into those fixed clusters. The three-song benchmark percentages
are not a new accuracy guarantee for this unrestricted app workflow.

With **ADTOF**, confirming or adding a hit also teaches positive acoustic
fingerprints for this song. Up to ten overlapping micro-clusters per drum
family match different mixtures: a tom with a snare or cymbal wash can still
teach that tom independently, without turning other simultaneous drums off.
Prior cymbal wash is context, not a new cymbal onset label.
Review anywhere and in any order; there is no four-bar or 50-hit limit.
With automatic analysis enabled, each correction refreshes proposals through
the existing background worker. Otherwise, request analysis to apply edits.

Deleted hits remain rejected at their edited positions and still teach ADTOF's
threshold/relabel logic. Acoustic negative propagation is deliberately disabled;
untouched notes and absent classes are unknown, not negative examples.
Authored notes and rejections retain precedence over generated proposals.
Undo/Redo and saved projects replay the current corrections rather than
accumulating stale positive fingerprints.

Acoustic features and clusters are built lazily after the first positive
correction, on one CPU thread in the analysis worker. Subsequent corrections
reuse them and cached ADTOF activations, without rerunning the neural network.
Only derived caches are disposable; edits stay in the project.
Older ADTOF proposal coverage is invalidated once for the new postprocessing
policy; cached neural evidence is still reusable.
Fingerprint proposals use acoustic similarity for the **AI notes** filter,
not a calibrated model probability; native ADTOF proposals retain hit strength.
Kit pieces outside ADTOF's five families use generic acoustic features and
broadband hit loudness, and remain preserved in export.
This ports the positive-only experimental approach, not its fixed review
window: clusters fit unlabelled candidate hits and new user additions are
transformed into those fixed clusters. The three-song benchmark percentages
are not a new accuracy guarantee for this unrestricted app workflow.

**Edit > Undo / Redo** (Ctrl+Z / Ctrl+Y) work per track. **Edit > Clear
track** and **Clear all** remove notes and corrections (undoable per track).
**File > Import MIDI into track...** loads existing notes into the selected
track.

Your corrections teach lightweight onset logic for the project; they do not
retrain the large pitch models.

For **legacy vocals**, corrected note starts teach where attacks belong, and the
interior of each corrected note teaches where there must not be another
attack. You can lengthen a sustained note without removing all its old onset
markers: the note takes precedence over stale markers inside it when the
region is transcribed again. Separate corrected notes on the same pitch still
teach separate syllables. Note ends are not automatically treated as attacks,
and untouched regions are not assumed to be correct or silent.

This evidence is derived from the current edits, so undo/redo also changes
what the vocal onset model learns. With held-note corrections, vocal onset
acceptance uses a more sensitive threshold (0.25 rather than 0.5) to avoid
losing quieter syllables as the negative examples accumulate. Pitch-change
evidence is retained outside corrected held notes. Other instruments keep
their existing onset policy. Older saved vocal analysis is refreshed with
this policy; corrected notes remain protected.

## 6. Chords

Choose **Chords** in the **Track** selector. From the top down, the view shows
the mix amplitude, the chord lane, and a 12-row chroma (one row per pitch
class, bright where that note sounds). The chord's tones are outlined in the
chroma, and bar/beat lines run through every lane.

- **Edit > Detect chords** proposes chords on the beat grid
  (triads, sevenths, suspended and slash chords). It requires a mix.
  Suspended chords are named as sus4: the notes of Csus2 show as `Gsus4/C`,
  and a typed `Csus2` becomes `Gsus4/C`.
  Separate stems first for the best results: with current stems, chords come
  from piano + guitar + other + bass, the slash bass comes from the bass stem
  alone, drums are ignored, and vocals (slides, vibrato, melody passing tones)
  only help detect the key unless the instruments are silent. Without current
  stems the app offers to separate them first (then detects chords
  automatically) or to use the full mix, where kick drums and vocals can add
  wrong notes. The chroma lane shows the same audio the detector reads.
  The key is judged from piano + guitar + other plus half-level vocals, without
  bass or drums: a loud bass sitting on the IV chord otherwise pulls the key
  there. When stems exist and you have not set the key yourself, **Detect
  chords** re-detects the key from the stems (the first detection used the
  mix) and the status line reports any change.
  Key and chord detection use the same spectral preprocessing. The project key
  gently favors chords in that scale when the audio is ambiguous; clear borrowed
  chords can still win. Set or correct the key with **Edit...**, then rerun
  **Detect chords** to apply it to the chord proposals. The built-in detector
  is a baseline, not a definitive transcription.
- **Detect chords** uses **Built-in templates** by default, with no model
  selector. Existing installations with a saved BTC preference retain
  **BTC transformer (deep learning)**, the
  MIT-licensed Bi-directional Transformer for Chord recognition (Park et al.,
  ISMIR 2019) trained on lead sheets with a 170-chord vocabulary. BTC is much
  steadier from beat to beat and works well on the full mix, so it does not
  ask to separate stems (it still uses current stems when present). The first
  use installs PyTorch if needed and downloads the ~12 MB model once. Sixth
  chords are shown as their triads, and an inversion slash is added only when
  the bass stem plays a chord tone other than the root. The key still comes
  from the key detector. From the command line: `chords --model btc`.
- Chord, chroma-row and note names are spelled for the project key: `G#m`,
  not `Abm`, in B major; `Bb`, not `A#`, in F major. Common chromatic notes use
  the usual altered degree (`Eb` as the flat 3rd in C, `G#` as the leading tone
  in A minor). Changing the key respells existing chords without redetecting,
  and MusicXML export writes the matching key signature. Detected keys use the
  simpler enharmonic (`Db`, not `C#`).
- **View > Show key CQT...** plots seven bins per half step (84
  bins per octave), folded over octaves, as overlaid traces: Low (A0-B2), Mid
  (C3-B4), High (C5-C8) and All. Bins are 14.3 cents apart; note labels mark
  concert pitch, with three bins on either side (up to +/-42.9 cents), so
  sharp/flat tuning and displaced overtones remain visible. Automatic key
  detection uses this finer CQT too, summing each note's seven bins into its
  12-note key profile; chord detection keeps its semitone CQT. In the chart,
  the bands add up to All; the legend shows each band's share of the energy and
  the key it alone would give. **Compare shapes** scales each trace to 100% so
  quiet registers can be compared. Choose the audio: the key detection input,
  the full mix, or any stem.
- **Double-click** a chord to type a symbol (`Am7`, `C/E`, `F#m7b5`, `N.C.`).
- **Right-click** for *Alternatives*, *Split at this beat*, *Merge with next
  chord* and *No chord*.
- **Drag** the boundary between two chords to move the change.
- **Click** a note row in the 12-note grid under a chord to add that note;
  **right-click** a row to remove it. The chord is renamed to the symbol with
  exactly those notes (adding A to C gives `Am7/C`, the notes of C6), or to
  the closest symbol in the vocabulary if none matches exactly. The outlined
  rows show the result.
- **File > Import chord MIDI...** turns a MIDI file of block chords into
  symbols.

Undo and redo work in the Chords view too. Playback adds voiced chords.

## 7. Listen

The play cursor is a vertical green line with an upward-pointing triangle on
the bar-labeled x-axis. Click that axis to position it without snapping to the
note grid. **Play** (or Space) plays from the cursor; the button becomes **Pause**.
Space again pauses at the current position; Play/Space resumes there.
**Stop** (**Shift+Space**) stops and returns to where the playback run began,
even after pausing, seeking, or changing speed/balance. Clicking the time axis
during playback continues from the clicked position; seeking to the audio end
stops there. While stopped, moving to another
section with the arrow keys, navigation buttons, or song overview moves the
cursor to the start of the new screen. During playback, screen changes never
seek or restart the audio; the view follows the playing cursor.
**Home** moves to the start of the screen; a second Home, or Home
when already there, moves to the beginning of the song.

The shared transport is available in **Tracks**, **Editor**, and **Chords**.
**|<** (**Ctrl+Home**) stops and returns directly to audio time zero, including
any pickup before bar 1. **<<** / **>>** (**Alt+Left** / **Alt+Right**) moves the
cursor one bar backward/forward using the project tempo map, continuing to play
if already playing. The readout shows **bar:beat** (fractional meter beats) and
**minutes:seconds.milliseconds** of source audio, independent of playback speed.
**Record...** (**R**) opens the existing role selection and new-track recording
dialog; it does not immediately record or overwrite a track. The **Click**
button toggles the metronome.

To repeat a region, position the cursor and press **In** (**I**), then move
later and press **Out** (**O**). **Loop** (**L**) enables repeat; the adjacent
readout shows its bar/beat boundaries. Markers do not snap to the editing grid
and are stored as exact musical positions following the tempo map.
Out must follow In by at least 0.1 seconds, and the region must fit inside the
selected source. Starting outside the region begins at In; starting or seeking
inside it plays from that position, wraps from Out to In, and keeps repeating.
Source audio, synthesized notes/chords, clicks, and external MIDI repeat together
at the selected speed. Audio is prepared once per playback/settings change, not
reloaded each pass. External MIDI notes are released at loop boundaries and on
pause/stop. Disabling Loop continues beyond Out; **View > Clear loop** removes
the markers. Loop markers are not saved and clear when opening/creating a project.
Downbeat tapping temporarily bypasses looping and disables the transport's
editing/record controls; Space continues to mark downbeats.

Use **[** to scrub left and **]** to scrub right. Each press moves the cursor
by one CQT time bin (256 samples at 22,050 Hz, about 11.6 ms), but previews
the **80 ms ending at the cursor**, in normal forward audio order. Short
3 ms fades prevent clicks at the preview edges. The preview never includes
audio after the cursor: when locating a word's onset, step forward until the
word first becomes audible, then fine-tune with individual presses.

Hold either bracket key to jog through overlapping preview windows on the
same audio channel. Release it to stop moving; the last preview finishes.
Space, Home, or leaving the grid also ends held-key jogging.
Scrubbing always uses **100% speed**, with no synthesized notes or metronome,
regardless of the Speed and Audio/Synth settings. Near the start of the audio,
the preview is clipped to the available preceding audio. Scrubbing is
unavailable during downbeat tapping.

In a stem view you hear the stem mostly
on the right and the notes mostly on the left; in the Chords view you hear the
mix with the chords.

The **Speed** selector beside **Play** offers **100%**, **90%**, **75%**, and
**50%** playback without changing pitch. Notes, chords, metronome clicks,
external MIDI, and the playhead follow the selected speed. Changing speed while
playing restarts from the current playhead; preparing slowed audio may take a
moment. Source files, the tempo map, and exports are unchanged. Speed starts at
100% when the app opens. Downbeat tapping always uses 100% playback (the speed
selector is disabled while tapping), so tap-latency calibration remains valid.

The **Audio ↔ Synth** slider next to **Play** sets the balance: all the way
left plays only the audio, all the way right only the synth (notes, chords and
metronome clicks), and the center plays both at full level. The other side
fades evenly in loudness: a quarter of the way is about 10 dB quieter, half way
20 dB, and it is silent at the end. Double-click it to
center. Moving it during playback restarts the sound from the playhead with the
new balance. With **MIDI out**, it also sets the synthesizer's channel volume.
The setting is remembered.
**File > Playback settings...** chooses how notes sound:

- **Built-in tones** (default) are rendered into the same buffer as the audio,
  so they are sample-aligned. Use them to judge timing.
- **MIDI out** sends notes to a synthesizer. Windows delays MIDI differently
  from audio; use **MIDI sync test** and adjust **MIDI latency** until the click
  and the wood block sound together. The setting is stored on this computer.

## 8. Export

- **File > Export MIDI...** (Ctrl+E): choose all tracks plus chords, a single
  role, or chords only. If tracks are not fully analyzed, the app asks before
  writing a partial file.
- **File > Export score (MusicXML)...** writes a MuseScore-ready score with
  the transcribed tracks and the chord symbols on the top staff. Bass and drums
  are named **Electric Bass** and **Drum Kit**. The first drum instrument is also
  named **Drum Kit** so MuseScore selects full-kit playback rather than a single
  percussion instrument; individual GM drum pitches are unchanged. MuseScore's
  own MusicXML re-export can replace that name with **Bass Drum**, causing wrong
  sounds on reimport. Keep the native `.mscz` file after editing, or use a fresh
  app export.
  Scores and chord-only lead sheets
  have one opening tempo: total quarter-note beats divided by elapsed time
  between the first and last timing anchors (or the set BPM without a timing
  map). No later tempo changes are exported, even for playback. MIDI retains
  the original tempo map to stay aligned with the audio.
  Score export asks for **Quantization**, defaulting to **1/16** notes independently
  of the editor grid. Triplets are only used when explicitly selected (available
  in meters with quarter-note notation beats). Pitched parts absorb successive
  notated rests shorter than a quarter note into the preceding note within the
  measure only when they complete clean undotted values. Think in quarter-note
  blocks first, then eighth-note blocks, and sixteenths where needed. Keeping
  those blocks is more important than eliminating every rest: do not create a
  dotted note merely to absorb silence. This includes dotted-eighth rests when
  they complete an undotted note, but stops at complete quarter-note rests and
  longer pauses, independent of export quantization.
  A short rest at the start of a longer silence is still absorbed: an eighth
  note followed by an eighth rest and a quarter rest becomes a quarter note
  followed by a quarter rest. If another eighth rest follows instead, keep it:
  show a quarter note, eighth rest, then the next attack rather than extending
  the quarter into a dotted quarter. The same rule applies to a track's final
  note and the final segment of a tied note, including across a barline.
  Note attacks never move beyond the selected quantization, and extensions do
  not add slurs. Originally touching notes receive a slur. Dots remain when
  required by the attacks or meter; explicit triplet rhythms and drum-hit
  durations keep their existing notation.
  These changes affect only the exported score, not project notes or MIDI.
  Vocal lyrics use the same word-to-note matching as the piano roll, before
  export quantization. Edited lyrics override detected words; cleared lyrics
  stay cleared. Each label appears once, on the first segment of a tied note.
  Multiple words assigned to one note remain together; export does not invent
  syllables or hyphenation. Unmatched and zero-duration words are not exported.
  For command-line score export, use `--quantization` in quarter-note units:
  `1/4` means sixteenths (default), `1/8` means thirty-seconds, and `1/6`
  means sixteenth triplets.

## Troubleshooting

| Symptom | What to check |
|---|---|
| A menu item is grayed out | Hover over it: the tooltip says which stage is missing (mix or counted bars). |
| The count is at double or half speed | Pin two downbeats several bars apart; the count follows your pins. |
| Tapping did not count bars | Tap the first beat of each bar (not every beat), for at least four bars, in a section with clear drums or bass. Or pin downbeats by hand. |
| Clicks drift late in the song | Pin another downbeat near the drift; the tempo map follows it. |
| No notes appear | Check the AI notes slider, then Transcription > Analyze visible bars and the status bar for errors. |
| Model install fails | First-use installs need an internet connection and write access to the app's Python environment (use a virtual environment rather than a system-wide Python). ADTOF also needs `git`. Or pre-install with `.\install.ps1 -Models`. For a base-only trial, use vocals with `pyin`. |
| Notes sound late with a MIDI device | Run **MIDI sync test** in **File > Playback settings** and raise the latency. |
| Reopening reports missing media | Restore referenced files to their expected locations; projects do not embed the original mix. |

For an environment report, run:

```powershell
.\.env\Scripts\python.exe -X utf8 -m audio_to_midi doctor
```

For architecture and validation notes, see the
[execution plan](execution-plan.md); for the interface design, see the
[UI redesign plan](ui-redesign-plan.md).
## Notes from similar bars (SSM)

In a track's editor, choose **Model > Suggest notes from similar bars...** after
correcting or confirming notes in that track. The app compares complete bars in
the current window with corrected bars anywhere in the same stem. Analysis runs
in the background; extracted features are kept in the disposable evidence cache.

The preview lists source bar, target bar, MIDI pitch, quarter-note position and
length, and acoustic similarity. Uncheck unwanted suggestions and choose
**Accept selected**, or cancel without changing notes. Acceptance is one
Undo/Redo operation and survives project save/reload. Accepted notes keep their
source bar/note provenance and are not used as new repeat donors.

This first version only adds missing notes to bars with **no user edits or
rejections**, including onset feedback. It does not copy whole bars, rests, lyrics, notes crossing barlines,
or notes off the sixteenth-note analysis grid. It never replaces an existing
same-pitch note; bass/vocal proposals also avoid overlapping other generated
voices. Conflicting corrected donors are withheld.

Both the downbeat-aligned CQT and Mel SSM scores, and the matching local note
intervals, must reach **0.98**. Silence supplies no similarity evidence. These
scores are heuristic spectral matches, not calibrated probabilities or proof of
identical notation. The app does not transpose or time-warp repeats. At least
four complete bars of audio are required; timing anchors control slice boundaries.
