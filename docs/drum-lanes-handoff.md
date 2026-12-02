# Handoff: expanded drum lanes and user-selected MIDI notes

Date: 2026-12-01

## Implementation update

Implemented in this session after the user asked to proceed here. Confirmed UX:
keep five starter lanes, allow additional lanes, and make MIDI reassignment an
undoable remap of existing and future hits. Use **Transcription > Drum lanes...**.
Other pitches get separate visible rows, outputs are unique, and acoustic
learning families remain independent of output numbers.
See [Getting started](getting-started.md) and
[drum_lanes.py](../audio_to_midi/drum_lanes.py).
The sections below retain the original design/handoff context; their open
behavioral questions have been resolved as described in this update.

## Request and scope

The user asked:

> I would like to break out the drums like we talked about and allow the user
> to select the drum midi note for each lane. Also allow the user to add new lanes.

Implement this in the main `audio_to_midi` app, not the neighboring benchmark
project. This document is a handoff, not an implementation of configurable lanes.
The user will handle committing and syncing.

Confirmed decisions from the preceding integration:

- Use sequential ADTOF feedback plus **positive-only acoustic fingerprints**.
- Deleted notes remain locked out and still feed ADTOF threshold/relabel feedback.
- Do **not** enable acoustic negative propagation.
- Review is unrestricted: anywhere in the song, in any order, without a
  four-bar or 50-hit limit.
- Preserve simultaneous drums. Learning one label must not make all other
  labels at that onset negative.

## Workspace safety

The worktree already contains both staged and unstaged work, including another
agent's feedback/UI changes and an independent pitched-instrument experiment.
Inspect current status and integrate existing changes; do not reset, overwrite,
stage, or commit them without permission.

Another CPU/GPU experiment was running during this work. Do not stop or change
it, run new model timing benchmarks, or launch heavy neural/GPU inference without
the user's approval. Small single-threaded cached/synthetic tests are appropriate.
The shared browser status page belongs to that other experiment, not this work.

## What is already implemented

The following changes are present locally and were not committed by this session:

- [drum_features.py](../audio_to_midi/drum_features.py):
  32 kHz acoustic descriptors, tom pitch/decay, snare and cymbal features,
  MFCCs, and continuous high-band background/attack context.
- [drum_fingerprints.py](../audio_to_midi/drum_fingerprints.py):
  up to ten overlapping micro-clusters per broad family; independent
  positive fingerprints for exact MIDI pitches, including generic percussion.
  Multiple mixture fingerprints can teach the same drum label.
- [adapters.py](../audio_to_midi/adapters.py), `TrackBackend.predict`:
  replays current drum feedback against cached ADTOF activations and merges
  positive acoustic proposals without suppressing other classes.
  Positive examples must also match current authored notes.
  Features/clusters are built lazily in the analysis worker and reused.
- [application.py](../audio_to_midi/application.py):
  existing `record_drum`, cache/publication use cases, and a
  `drum_fingerprint_policy` identity revision for refreshing old proposal coverage.
- [velocity.py](../audio_to_midi/velocity.py):
  existing band-specific dynamics plus broadband loudness for generic percussion.
- [provision.py](../audio_to_midi/provision.py) and
  [requirements-models.txt](../requirements-models.txt):
  ADTOF provisioning includes scikit-learn/threadpoolctl.
- [feedback.py](../audio_to_midi/feedback.py):
  provenance now includes the acoustic implementation and relevant packages.
  Preserve the pre-existing local feedback journal and its rollback semantics.
- [test_drum_fingerprints.py](../tests/test_drum_fingerprints.py):
  cached-evidence integration, simultaneous labels, generic percussion,
  deletion overlays, saved feedback replay, revocation/reapplication,
  cymbal-wash context, and cancellation tests.
- [getting-started.md](getting-started.md): current unrestricted workflow.

Existing UI confirm/add/edit/delete controls already record drum feedback and
queue refresh through the ordinary analysis worker when automatic analysis is on.
There is no new review wizard or CNN. Small pretrained classifiers and a tiny
multi-label CNN were discussed but have **not** been implemented or trained.

### Accuracy context, not a product guarantee

The neighboring `atm_training_Set` experiment simulated reviewing the first
50 confirmed/added grid notes on each of three clean Slakh test drum stems.
It started at audio/network activity, completed simultaneous-hit cells, and
scored only the untouched suffix after the final reviewed cell:

| System | Five-class F1 | Fine-class F1 |
|---|---:|---:|
| Native ADTOF | 73.8% | 59.5% |
| Sequential ADTOF | 80.5% | 60.1% |
| Positive-only micro-clusters | 80.6% | 62.0% |
| Positive/negative micro-clusters | 75.8% | 59.1% |
| Cached MR-MT3 variant | 92.7% | 89.8% |

Acoustic negative propagation reduced recall; that is why it is disabled.
Positive-only still retains locked deletions and backbone feedback.
These are exploratory three-song results, not fresh CPU timings or full-mix
accuracy claims. The app fits unlabelled candidate hits with unrestricted
feedback, rather than reproducing the benchmark's fixed review window.
See the [comparison report](../../atm_training_Set/drum_row_exp/outputs/first-50-hits-20261201/summary.md)
and [experiment documentation](../../atm_training_Set/drum_row_exp/README.md).

## Current limitation to replace

[timeline.py](../audio_to_midi/timeline.py) hardcodes five `DRUM_LANES`:
Cymbal, Hi-hat, Tom, Snare, Kick. `drum_lane` groups MIDI pitches by ADTOF
family and `drum_lane_pitch` chooses a fixed representative pitch.

Consequences:

- Open and closed hats share a row; tom pitches share a row; ride and crash
  share a row; snare, side stick, and clap share a row.
- Generic percussion is hidden in the roll, although retained in export.
- Row count, painting, hit-testing, note creation, hover text, and drag
  targeting all assume the fixed five-row mapping.
- `NoteInfoDialog.pitch_value` intentionally preserves a pitch when it stays
  in the same **broad** lane. Merely adding more choices will not allow all
  intended subtype changes while that logic remains.

## Desired lane workflow

Required:

1. Distinct, readable lanes for the drum types the user is correcting.
   Do not collapse all fine labels back into ADTOF's five display families.
2. Let the user select each lane's output drum MIDI note, showing both its
   numeric value and a friendly GM name where known. The domain supports 0-127;
   do not restrict custom kits to ADTOF's five pitches.
3. Let the user add a lane, choose its name/MIDI note, and immediately place
   hits in it. Store the configuration per drum track/project.
4. Update drawing, hover text, click-to-add, hit-testing, horizontal/vertical
   dragging, and the note dialog to use the same lane configuration.
5. Keep simultaneous hits on different lanes independently editable.
6. Preserve existing imported/generated/authored pitches unless the user
   explicitly requests a remap. Encountered unmapped percussion must remain
   accessible, not disappear or silently become another drum.
7. Save/reopen lane choices, and support Undo/Redo for lane edits and any
   associated musical changes. Do not lose existing corrections.
8. Retain the current spectrum, pinned timing, playback, and export behavior.
   Many lanes need usable scrolling or row sizing, not arbitrarily tiny rows.

A possible starting preset, **not an agreed immutable default**:
Kick 36; Snare 38; Side stick 37; Clap 39; Low tom 43; Mid tom 47;
High tom 50; Closed hi-hat 42; Open hi-hat 46; Pedal hi-hat 44;
Crash 49; Ride 51. Existing alternative GM pitches should remain intact and
visible. Friendly lane labels may differ from the literal GM instrument names.

### Confirm these behavioral choices before implementation

- Does changing a lane's MIDI assignment affect only future hits, all existing
  hits in that lane, or export routing only? Do not silently rewrite the song.
  Recommended UX: make the scope explicit and any remap undoable.
- Should new projects start with an expanded preset, lanes discovered from
  actual pitches, or a small preset plus automatic discovery?
- For duplicate MIDI assignments, either reject the collision clearly or
  explicitly merge lanes. Do not make notes ambiguous between two rows.
- How should broad/unresolved ADTOF proposals be presented? Native ADTOF's
  MIDI 47 means broad tom evidence, **not reliable mid-tom identification**.
  Expanded lanes alone do not add fine-class recognition. Avoid claiming all
  native toms are accurately classified just because they occupy a named row.

Lane deletion/reordering and kit-preset import/export are not required by the
request; do not expand scope unnecessarily.

## Architecture and integration cautions

Use one shared, validated track-level lane representation rather than copying
lists into the timeline, dialogs, decoder, and exporters. Stable lane IDs are
recommended; labels and display order should not be musical identity.
`Track.settings` already round-trips JSON-safe metadata, so determine whether it
can hold the configuration without a project-schema change. Validate malformed
settings explicitly and supply compatible defaults for older projects.

**Keep acoustic identity separate from output routing.** Today
`core.adtof_drums.drum_class(pitch)` maps the numeric pitch to a broad learning
family. Letting a tom lane output an arbitrary MIDI number must not accidentally
turn its acoustic model into that number's unrelated GM family. Decide whether
the lane needs a stable source/learning-family field or whether remapping is an
explicit musical relabel. Do not rewrite ADTOF's fixed five network channels.

If assignment changes existing pitches, handle authored notes, generated
proposals, pitch-specific rejections, saved drum training, and future proposals
consistently. Otherwise a rejected old pitch can reappear under a new number,
or a remapped lane can undo itself after the next analysis pass. Preserve the
audio time, velocity, and independent simultaneous labels.

Positive-only fingerprints currently add exact-pitch proposals and retain
baseline proposals; they do not enforce a mutually exclusive fine class.
Do not silently remove sibling drums as part of a display refactor.

Important integration points:

| Area | Files / mechanisms |
|---|---|
| Lane geometry and gestures | [timeline.py](../audio_to_midi/timeline.py): `DRUM_LANES`, `drum_lane`, `drum_lane_pitch`, `note_summary`, `_row_height`, `_y`, `_pitch`, `_visible`, `_same_row`, paint/drag paths |
| Note properties | [dialogs.py](../audio_to_midi/dialogs.py): `NoteInfoDialog`, especially `pitch_value` |
| State and persistence | [domain.py](../audio_to_midi/domain.py): `Track`, `Note`, `NoteStore`; [storage.py](../audio_to_midi/storage.py): schema 5, reads 3/4 |
| Undo and capture | [ui.py](../audio_to_midi/ui.py): `_edit_state`, `_apply_edit_state`, `_checkpoint`, `_feedback_edit`, `_edited` |
| Inference and invalidation | [application.py](../audio_to_midi/application.py): `identity`, `token`, `publish`, `TranscriptionService`, `record_drum`; [adapters.py](../audio_to_midi/adapters.py): drum branch |
| Acoustic learning | [drum_fingerprints.py](../audio_to_midi/drum_fingerprints.py), [drum_features.py](../audio_to_midi/drum_features.py), [adtof_drums.py](../core/adtof_drums.py) |
| Playback and export | [staff.py](../audio_to_midi/staff.py), [midi.py](../audio_to_midi/midi.py), [musicxml.py](../audio_to_midi/musicxml.py), [velocity.py](../audio_to_midi/velocity.py) |

The UI undo snapshot currently saves selected settings, **not the whole settings
dictionary**. Adding lane metadata alone will not make it undoable: update the
snapshot/restore path intentionally, without restoring stale inference coverage.
If lane edits become new journal action types, update
[feedback.py](../audio_to_midi/feedback.py) validation/replay and rollback too.

Lane changes affecting interpretation must invalidate relevant coverage,
worker snapshots, and cached suggestions. `DrumFingerprints` is worker-owned;
its current suggestion cache keys only the positive `(beat, pitch)` set.
Include new lane/family routing in the appropriate identity/cache key if needed.
Preserve stale-publication rejection during concurrent edits.

Preview and MIDI export must use the chosen output notes. Keep percussion on
GM channel 10 in exported MIDI. MusicXML should preserve the selected unpitched
MIDI value and handle unknown kit pieces without crashing or substituting a
different audible note. Do not make staff layout depend on piano-roll row order.

## Acceptance tests and validation

Add a few focused cases in existing suites where practical:

- Separate hats/toms/ride/crash at one onset are visible, independently hit-tested,
  and independently editable.
- Add a custom lane, place a note, choose a MIDI assignment, save/reopen, and
  verify the visible row plus actual preview/export pitch.
- Test the agreed existing-note remap scope and Undo/Redo. Pitch-specific
  rejections and positive learning must survive remap and regeneration.
- A lane label/output reassignment does not accidentally change acoustic family.
- Preserve an older project and imported unusual percussion without pitch loss;
  handle duplicate assignments and malformed settings explicitly.
- Many lanes remain usable; horizontal-only dragging preserves exact pitch.
- Pending inference cannot overwrite a newer lane configuration or corrections.
- Preserve cached-evidence reuse and keep acoustic negatives disabled.

Relevant suites: [test_drum_fingerprints.py](../tests/test_drum_fingerprints.py),
[test_adtof_drums.py](../tests/test_adtof_drums.py),
[test_v2_timeline.py](../tests/test_v2_timeline.py),
[test_v2_ui.py](../tests/test_v2_ui.py),
[test_v2_workflow.py](../tests/test_v2_workflow.py),
[test_feedback.py](../tests/test_feedback.py),
[test_model_evidence.py](../tests/test_model_evidence.py), plus directly affected
domain/storage/export tests.

Run from the main app root with its `.venv`:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv\Scripts\python.exe -m pytest tests\test_drum_fingerprints.py tests\test_adtof_drums.py tests\test_v2_timeline.py tests\test_v2_workflow.py tests\test_feedback.py tests\test_model_evidence.py -q
& .\.venv\Scripts\python.exe -m pytest tests\test_v2_ui.py -q -k 'drum or feedback'
```

Previous integration validation had 228 passing tests plus 67 passing subtests.
Two unrelated UI failures were reproduced against pre-integration staged modules
without altering working files:

- `test_tap_downbeats_in_mix_view_pins_bars_and_sets_meter`: expected no playhead,
  found `0.1`.
- `test_held_scrub_keys_jog_and_stop_repeating_on_release_or_focus_loss`:
  timer did not repeat within the test's wait in the wider suite; passed alone.

Do not fix these incidentally or mistake them for new drum-lane regressions.
Update [getting-started.md](getting-started.md) to describe the implemented lane
and MIDI-assignment semantics. Leave commits/sync to the user.
