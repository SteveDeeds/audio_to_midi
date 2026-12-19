# Experimental tools

## Bass sample extraction / offline HTML report

This standalone experiment uses one project's bass stem and **resolved, visible
MIDI notes**, including user edits. It does not transcribe again, edit the project,
or change the app. Run with the app's existing environment:

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_extraction "C:\Users\steve\Music\2026-11-15 Glowing Glass Project\Flux Dark" --output ".\experimental\outputs\bass-sample-review"
Start-Process ".\experimental\outputs\bass-sample-review\report.html"
```

The output directory must be new and outside the source project. The default
automatically ranks saved notes, selecting up to six duration-comparable examples
for each of the three most frequent eligible pitches. This is heuristic selection,
not AI inference. Repeat `--pitch 28` to select pitches, or repeat
`--note-id "<visible note ID>"` to use explicit examples from the report's note
table (at least three eligible notes per pitch). `--examples 8` changes the
automatic group limit.

The self-contained HTML embeds playable WAV audio, downloadable samples,
waveforms, attack/MIDI markers, shared-scale logarithmic STFT plots, and the
attenuation mask. Expand each example's source context to check the attack estimate
against the surrounding, unnormalized stem audio. Compare the original reference, filtered version, and sequential
A/B at **one shared playback gain** per pitch. Individual source examples are
sustain-level-matched; those gains are shown. WAVs and `analysis.json` retain
source hashes, IDs, exclusions, timing, and settings.

Processing downmixes to mono at 24 kHz, estimates attacks from local RMS rises,
and computes a 4096-sample STFT with 128-sample hop. Across-example median
magnitudes guide an attenuation-only mask on the best reference's complex STFT.
The reference's first 100 ms after attack and its unshared tail are bypassed,
with 50 ms crossfades. No phases are averaged; no time stretching, cross-pitch
reconstruction, looping, or instrument playback integration is attempted.
Exported clips have 5 ms endpoint fades to avoid cut-boundary clicks.
The tail is capped at 200 ms beyond MIDI note-off or before the next note, not
a measured full release. Shared bleed and separation artifacts remain; median
filtering may also remove genuine articulation differences. This is a listening
experiment, **not a demonstrated fidelity improvement**.

Focused validation:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_sample_extraction
```

### Looped playback / shared sampler package

Build a follow-up report from an existing consensus review (the original review
and source stem remain untouched):

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_playback ".\experimental\outputs\bass-sample-review" --output ".\experimental\outputs\bass-playable-review"
```

The new HTML report has **180 ms staccato** and **3-second held** examples for
each sampled pitch, loop-boundary waveforms, and measured source-release curves.
The ZIP contains one shared set of mono 24 kHz / 24-bit PCM WAVs, an SFZ mapping,
a Decent Sampler preset, and Kontakt WAV-import instructions. WAV `smpl` chunks
carry root MIDI pitch and forward loop points. Kontakt amplitude-envelope setup
is manual; no NKI is generated. Only the three sampled keys are mapped, at one
velocity layer. These are local reference renders, not sampler-engine bounces.

Loop search uses matching rising-zero-crossing neighborhoods entirely inside
the consensus-filtered sustain, after attack protection. A 30 ms linear crossfade
is baked into the WAV; the loop continues during release. Internal/JSON loop ends
are exclusive; WAV, SFZ and Decent Sampler endpoints are inclusive.

Release fits use original source tails with at least 150 ms of space before the
next MIDI note. Fit the observed -5 to -22 dB decline above the noise floor,
reject poor fits, and use the median extrapolated time to -60 dB from at least
three notes per pitch. Individual fits and exclusions are retained in
`mapping.json`. This models the amplitude decline; it does not replay a recorded
release or reproduce engine-specific envelope curves. Staccato is an earlier
note-off of the same sample, not a separately recorded muted articulation.
Shared bleed and loop repetition may remain; listening is still necessary.

### Sustain alternatives / partial-envelope prediction

Compare the earlier short loop with a longer source loop, phase-aligned varied
source grains, and real-attack/additive-sustain hybrids (static or evolving
partial levels):

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_sustain ".\experimental\outputs\bass-sample-review" ".\experimental\outputs\bass-playable-review" --output ".\experimental\outputs\bass-sustain-review"
```

The new report contains five same-gain three-second versions per pitch, measured
attack/decay/sustain RMS plots from aligned source notes, retained release plots,
and a selectable measured-versus-predicted envelope for each harmonic partial.
The previous report and three-format sampler package remain unchanged.

Estimate fundamental tuning within +/-2% of the MIDI pitch, then use
Gaussian-smoothed complex demodulation to track up to 32 partials below 4 kHz.
Reject partials below -40 dB of the strongest or with unstable phase drift.
Fit independent bounded asymptotic exponential amplitudes over the last 150 ms; unsupported trends
remain constant. Preserve the first 150 ms of real audio and crossfade to
additive synthesis by 250 ms. Extend phase drift from the last 120 ms and anchor
each predicted amplitude to its last measured value. Smoothly damp forecast
time toward a 250 ms horizon, rather than projecting a momentary dip or rise
across the full held note. Unmodeled noise/texture is
not synthesized. The static-additive control holds partial levels steady after
the measured boundary, distinguishing amplitude prediction from simply removing
waveform loops.

Train on at most the first 70% of sustain frames; leave a gap of twice the
Gaussian kernel's support radius before withheld validation, so training and
validation do not share raw audio samples. Short notes need a smaller training
fraction to leave that gap. Compare against holding the last observed partial
levels. This is a **short
within-recording check**, not evidence for a correct three-second continuation.
Final audition models fit the last 150 ms of the complete observed interval. The report exposes parameters,
exclusions, waveform reconstruction error and source hashes in `analysis.json`.
ADS curves are measured, not forced to fit a conventional ADSR shape. Model
predictions are explicitly dashed and labeled; listen for missing texture,
unnatural decay and phase warble, not just repetitive joins.

### Full-bin STFT sustain / retain off-harmonic texture

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_spectral ".\experimental\outputs\bass-sample-review" ".\experimental\outputs\bass-sustain-review" --output ".\experimental\outputs\bass-spectral-review"
```

Compare the preferred source grains and previous partial synthesis against
three full-spectrum extensions: bounded per-bin log-magnitude trends, correlated
per-bin autoregressive texture, and phase-locked spectral-frame grains. Every
one of the **2049 complex STFT bins**, including DC/Nyquist, is retained; no
harmonic-only selection or 4 kHz synthesis cutoff is used. This is a matched
24 kHz mono comparison with the earlier consensus WAV, not reconstruction of
the original stereo/48 kHz band discarded by earlier processing.

Use complete clean-sustain Hann windows (4096 samples, 128-sample hop) and
double-precision transforms. Mean phase velocity is estimated from observed
wrapped residuals around each bin's expected advance. Modeled texture samples
whole measured innovation vectors to retain frequency correlations; spectral
grains additionally lock coherent neighboring-bin phase to local spectral
peaks. Per-bin magnitudes are bounded to the observed range plus/minus 3 dB.
All bins remain present, including diffuse/noisy ones. Sixty-four constrained
inverse/forward-STFT projection passes refine magnitude consistency while
retaining observed complex frames.

The offline report has five matched-gain audition versions, full-band
spectrograms, an inspector for **any bin**, source ADS/release plots, processing
diagnostics, and downloadable complex128 source/target/realized NPZ arrays.
The unchanged-source inverse-STFT error checks reconstruction, not future
sound accuracy. The magnitude-target error measures realization of proposed
spectra, not a ground-truth held note. Noise is stochastic and longer musical
evolution is still unknown; listen for phase smear, metallic resonances and
retained bleed. Prior reports, source media/MIDI and sampler exports stay intact.

## Other-stem short-note sampling / first three bars

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_other "C:\Users\steve\Music\2026-11-15 Glowing Glass Project\Flux Dark" --output ".\experimental\outputs\other-spectral-review"
```

This separate, read-only experiment uses the saved **resolved** notes of the
`other` track whose onsets are in bars 1-3. The source interval comes from the
project's exact meter, offset and timing anchors; samples and training data never
come from later bars. The bass reports and sampler package are not overwritten.
The output directory must be new and outside the source project/media.

Short notes need **1024-sample Hann windows and 32-sample hops** at 24 kHz
(42.7 ms windows, 513 bins through 12 kHz). These preserve all available frequency
bins but trade frequency resolution for uncontaminated temporal support.
Mono/downsampled analysis does not retain native stereo or the >12 kHz band.
Every training window lies wholly after 30 ms and before the selected body end.
Original audio is retained through 30 ms and blended to the extension by 60 ms.
The grain and three full-bin algorithms, precision and 64 projection passes
match the bass experiments; their original defaults remain unchanged.

For each pitch, rank timing-eligible examples by harmonic ratio, then duration.
Use consensus only with at least three same-pitch examples long enough for its
boundary blend and complete analysis windows. Protect the first 20 ms with 5 ms
blends and the existing 0.2 attenuation floor. Unsupported pitches use the raw
reference, explicitly labeled; no pitch-transposed donors or silent filtering
fallbacks are introduced. All source examples, exclusions, saved note IDs/beats,
source hashes, original three-bar audio, envelopes, spectrograms and full-precision
STFT arrays remain inspectable. The actual short source replaces the bass
harmonic-only control because its envelope-validation assumptions do not fit
these shorter, higher notes.

The **150 ms release is a user-approved provisional audition setting, NOT a
measured instrument release**. Recorded tail observations and release-fit
exclusions are shown separately; the dashed envelope is the provisional setting.
Bleed, beating, attack refinement and coarse spectral resolution limit prediction.
No steady sustain or authentic future waveform can be certified from this material.

## Attack-separated sustain auditions

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_attack_sustain ".\experimental\outputs\other-spectral-review" --tensor ".\experimental\outputs\other-tensor-review" --output ".\experimental\outputs\other-attack-sustain-review"
```

Six methods for E4, F-sharp4 and D5: unchanged modeled-texture and tensor
references; late-body modeled texture; consecutive eight-frame, phase-locked
texture; late-body waveform grains; and extend-first sustain tensor.
All new methods preserve the same pitch-aligned source attack and exclude it
from the reusable sustain bank. The boundary is at least 55 ms, or 25 ms after
the first-40-ms smoothed power peak, whichever is later. Complete 1024-point
windows must fit wholly after that boundary. Notes without twelve such windows
are explicitly excluded rather than borrowing the attack.

The extend-first model uses measured late-body frames plus individually
extended texture tails. Each original note keeps a fixed total fitting weight:
80% measured, 20% generated, regardless of tail length. Generated frames are
marked in the NPZ; they are predictions, not additional recordings.
Plots show observed power, the guarded boundary and the complete-window region.
The 150 ms release remains provisional. No per-method peak normalization or
generalization claim is made; source projects, media and earlier reports remain
read-only. Frozen references retain their original onset/consensus differences.

### Bass comparison

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_attack_sustain ".\experimental\outputs\bass-sample-review" --bass-spectral ".\experimental\outputs\bass-spectral-review" --output ".\experimental\outputs\bass-attack-sustain-review"
```

The same six-method comparison for E1, F-sharp1 and G1 uses frozen texture and
waveform grains as its two references: there is no earlier bass tensor.
Keep 4096-point / 128-hop full-spectrum analysis (2049 bins through 12 kHz).
Protect at least 200 ms, or three fundamental cycles after the first-150-ms
smoothed power peak, whichever is later. Use a 100 ms attack/body crossfade.
Complete post-boundary windows remain mandatory; no attack is reused as sustain.
The bass grain audition opts into source precision so gain restoration cannot
quantize its protected attack differently from the spectral methods. Existing
grain renders retain their float32 default.

Use three consensus-filtered trajectories from the earlier 18 recorded notes,
not the bleed-prone individual examples. Remove the recorded playback gain for
loudness inference, then restore the same per-pitch comparison gain for every
new render. One safety attenuation, based on the loudest of all six versions,
applies equally per pitch: it is baked into new WAVs and matched through browser
volume on the unchanged reference WAVs. Reference downloads retain their
original levels. No method receives separate normalization.
These three aggregate trajectories do not establish velocity-layer
coverage. The generated-tail fitting budget remains 20% per trajectory.
The bass tensor uses a bounded 350 ms future horizon so it actually reaches
generated-tail observations beyond the longer STFT window.

Reuse each pitch's earlier source-derived release estimate (about 137-150 ms),
not the other stem's provisional fixed release. Preserve all earlier WAV bytes.
Record local sample-step checks at attack/blend/extension/release transitions;
they detect click-like discontinuities, not perceptual smoothness or authentic
future evolution. Listening remains necessary, especially for F-sharp beating.

## Decent Sampler octave / velocity generalization presets

App exports enable linear pitch/velocity crossfades by default (GM drum keys
stay separate), target -12 dBFS loud-layer sustain RMS with -1 dBFS WAV peak
protection, and add 5.3 dB preset output compensation. They require Decent Sampler
1.14.2+. The standalone reference exports below retain their discrete mappings
and earlier calibration.

The main app now exposes **File > Extract instrument from stem (experimental)...**
for all stem tracks, including vocals and drums. Its isolated worker reuses these DSP helpers
but rebuilds source observations directly from a current project-note snapshot,
without depending on the earlier listening reports or restricting training to
the small experiment's note/pitch/bar selections. Full-note app tensors use
bounded-memory weighted kernel regression, while the original listening
experiments retain their dense Gaussian-process fit. See the
[app guide](../docs/getting-started.md#extract-an-instrument-from-a-stem-experimental)
for scope, cancellation, resumable render caching and output layout.

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_presets --bass ".\experimental\outputs\bass-attack-sustain-review" --other ".\experimental\outputs\other-attack-sustain-review" --output ".\experimental\outputs\extend-first-fast-calibrated" --mode fast --cache ".\experimental\outputs\extend-first-render-cache"
```

Export two portable presets with 24 shared-folder WAV assets: E0-E3 bass roots
and E3-E6 other-stem roots, each at modelled velocities 40/80/120. Map full
octaves C0-B3 and C3-B6 with nearest roots and non-overlapping velocity zones.
Three discrete recorded/modelled levels control loudness; `ampVelTrack=0`
prevents additional MIDI gain from doubling the rendered velocity scaling.
New exports calibrate each root's loudest layer to **-18 dBFS sustain RMS**
over 3.8-6.0 seconds, with **-1 dBFS peak protection across all its layers**.
All three layers share that root's gain: attacks, envelopes and velocity
differences remain intact, without compression or limiting. Peak protection can
prevent reaching the RMS target; the report identifies these roots. Preset
volume is 1, with no extra attenuation. These are practical chosen levels, not
an instrument-sampling industry standard. `--rms-dbfs` and `--peak-dbfs` change
calibration without changing cached raw audio. Existing approved exports remain
unchanged. RMS calibration is not equal perceived loudness across widely
different pitches.

**Fast is an explicit quality experiment:** four phase-consistency projection
passes instead of 64. Compiled full-bin texture recurrence preserves the
reference's paired stochastic innovations, clipping and phase evolution;
normalized complex phases avoid unnecessary angle/exponential conversions.
An equivalent centered, periodic-Hann SciPy FFT/compiled overlap-add path
avoids importing/JIT-compiling the much broader librosa spectrum stack on a cold
fast export. Forward/inverse transforms are checked against librosa at adaptive
FFT sizes. Reference mode continues to use librosa.
Fast transforms process bounded frame blocks (at most 8 MiB of real FFT input)
and reuse the projection buffer instead of allocating full temporary transforms.
All bins, adaptive FFT resolution and dense FFT/32 overlap remain. `--mode
reference` retains the original NumPy recurrence and 64-pass reconstruction.
Two workers by default use one native BLAS thread each (`--workers 1`, `2`, or `3`).
Three simultaneous full-bin renders need more memory; use one worker on
memory-constrained machines.
No app integration or native Decent Sampler validation is implied.

An optional `--cache` stores unscaled, crossfade-baked renders atomically per
sample. Input/model/code hashes, dependency versions and synthesis parameters
identify entries; mismatched inputs or synthesis settings generate different
keys. Existing invalid entries fail explicitly rather than silently returning
audio. Completed entries survive an interrupted export. Use a **new output
directory** on each run, reusing the same cache to resume or recalibrate.
Cache hits skip synthesis/loop search but still check and prepare approved
inputs. `timings.json` records complete-builder wall time and cache hits;
cached per-sample stage timings describe their original generation. Python
startup/imports are excluded from builder timing and must be included in an
external cold CLI benchmark. Inputs are saved approved models: this benchmark
does not include producing those upstream observation arrays.

Refit the saved, approved extend-first observation arrays without inventing
new training observations. Adaptive full-band STFT sizes preserve comparable
pitch-relative resolution after retuning donors. Unsupported canonical bands
explicitly retain the retuned donor spectrum; they are not zero-filled evidence.
Mark out-of-range pitch/loudness predictions in the report and sample audit.
Bass has only three aggregate consensus trajectories, not real velocity coverage.

Generate eight-second bodies, then search all late zero-crossing candidates
for late loops of at least 2.5 seconds. Batched correlations and cached window
energies retain the same normalized squared-difference score and 0.25 acceptance
threshold without capping candidates. Bake one 120 ms linear loop crossfade.
WAV `smpl` and DSP bounds share inclusive ends; DSP `loopCrossfade=0` prevents
double crossfading. Preserve retuned attacks except a 2 ms boundary fade.
Do not bake the audition's note-off release into a playable sample: DSP envelopes
apply the earlier bass release estimates / provisional other-stem release.
Fourteen-second reference previews traverse multiple loop wraps. Their envelope
is a reference approximation, not a claim of native Decent Sampler rendering.

Extract the ZIP and load either preset while keeping Samples beside it.
All source projects, media, saved model arrays and earlier reports stay read-only.

## Sparse velocity / pitch / time spectral tensor

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_tensor ".\experimental\outputs\other-spectral-review" --output ".\experimental\outputs\other-tensor-review"
```

Keep **all-bin modeled texture** as the frozen listening baseline. Its WAV bytes
are copied unchanged, not regenerated. This follow-up uses the same saved
first-three-bar note snapshot and stem; it does not retranscribe or edit the
project. A new output directory outside the source and prior report is required.

Onsets use positive spectral contrast at the intended pitch and up to 24
harmonics, measured against nearby off-harmonic bands. This prevents a louder
low-frequency bleed rise from automatically winning a broadband RMS search.
Weak pitch contrast explicitly retains the saved onset with low weight; source
boundary limitations and notes without complete analysis windows are reported.
The enlarged onset inspector shows saved/RMS/pitch-aware positions, pitch-band
and broadband envelopes, and source spectra with harmonic guides.

Velocity is a **relative perceived-loudness proxy**: A-weighted spectral power
over the first 80 ms, mapped with the existing General MIDI gain curve in
`audio_to_midi.velocity.velocity`. It is not calibrated SPL or known strike
velocity. Regression uses unrounded loudness dB rather than rounded MIDI values.
Frequency-warp the complete magnitude spectrum to a common pitch-relative axis
before pooling, so interpolating pitch does not mix unrelated fundamental peaks.
Bins beyond a donor's Nyquist support are missing, not zero-filled observations.

The sparse 3D grid has loudness, pitch and onset-relative time coordinates; each
cell is a whole spectral vector. Stored arrays therefore also have a frequency
axis. Gaussian-kernel regression uses 6 dB / 4 semitone / 25 ms length scales,
ridge regularization, median/MAD winsorization, and bounded output ranges.
Nearly equal velocities are treated as nearby noisy observations, never as
endpoints of an unconstrained line. Source notes contribute balanced numbers of
frames, weighted by onset contrast. Entire-note holdouts report conditional
spectral error and frequency coverage without leaking held-out frames into fit.

Model all **18 semitones D4-G5 at three loudness-quantile velocity layers**.
Render ten original-reference comparisons and nine representative soft/middle/
loud examples at D4, A-sharp4 and G5. The model predicts magnitude trajectories;
carrier-backed correlated phase/magnitude innovations retain the preferred
modeled-texture method. Unrelated complex phases are not averaged. Carrier
attacks and any pitch transposition are explicit. The 50 ms bounded effective
time horizon and 64 constrained STFT projections are modeling assumptions.
No per-cell normalization erases velocity differences. The earlier approved
150 ms release remains **provisional, not measured**.

The report includes an interactive time-sliced pitch/velocity support map,
spectral-slice inspector, enlarged onset plots, baseline/new-method players,
and downloadable full-precision dense tensor, sparse observations/masks and
complex STFT audition arrays. Relative latent variance is not calibrated
confidence; holdout magnitude error is not fidelity to an unknown held note.

### Five-pitch listening focus

```powershell
.\.venv\Scripts\python.exe -m experimental.sample_tensor ".\experimental\outputs\other-spectral-review" --focus --tensor ".\experimental\outputs\other-tensor-review" --output ".\experimental\outputs\other-five-pitch-review"
```

Select the five pitches with the most included tensor-training notes, breaking
ties by lower MIDI pitch. Compare the existing tensor matched-reference render,
frozen modeled-texture baseline, and time-domain grains. All 15 WAVs are copied
byte-for-byte; source hashes and copied hashes are recorded. This is a lightweight
listening view, not a refit to five pitches, new synthesis, or loudness matching.
The earlier onset differences and provisional 150 ms release remain explicit.

## Light-theme gradient and sharpness lab

Run from the repository root with the app's environment (no additional dependencies):

```powershell
.\.venv\Scripts\python.exe -m experimental.gradient_lab "C:\Users\steve\Music\2026-11-15 Glowing Glass Project\Flux Dark"
```

The default is the **guitar part, bar 48**. The tool loads the project read-only,
uses its exact tempo/offset/anchor mapping, and computes the whole-song CQT
brightness reference just like the app. Initial analysis can take a little time.
Use `--bar 49` or `--role bass` to inspect another bar or part.

- Compare the main app's light theme (your saved gradient, three CQT bins per half
  step, no extra suppression) on the left with your experiment on the right.
- Choose **Yellow to blue**, **Green to magenta**, or **Blue to amber** in the
  gradient selector. Each follows a continuous 180-degree hue path (half the
  spectrum), increasing saturation
  and decreasing lightness. Their near-black endpoints stay saturated rather
  than ending at neutral black. **HSL interpolation** preserves this trajectory
  between stops; RGB interpolation remains available for existing/custom presets.
  Loadable presets are in [gradients](gradients/).
- Click any of the five color buttons to edit a gradient color. Move the three
  interior stop positions (0-1) to control where colors transition; endpoints stay
  at 0 and 1. Positions use 0.001 increments. The strip runs from weakest to
  strongest CQT energy.
- **Vertical sharpness** (0-3) compares each CQT bin with the bins exactly one
  half step above and below it. Strong pitches become stronger and suppress their
  weaker half-step neighbors. It never mixes time columns or sharpens attacks
  horizontally. The slider uses 0.01 increments; zero is off. Larger amounts can
  exaggerate noise or harmonics; this is not pitch detection or an audio filter.
- Toggle **3 CQT bins per half step** to switch the right preview between 12 and
  36 bins per octave. These are separately computed CQT transforms, not interpolated
  pixels. The fine bins are centered at each pitch and one-third of a half step
  above/below it, keeping the same piano-key/note alignment. Each resolution uses
  its own whole-song peak reference. Both sides start at 3 bins; the right can
  switch to 1 bin for comparison.
- Uncheck **Show note boxes** to inspect the spectral shapes without overlays.
- **Save/Load preset** persists colors, positions, sharpness, resolution and
  interpolation as JSON. Older presets retain their saved settings and RGB
  interpolation; schema-1 presets use 1 bin per half step.
  `--preset "gradient.json"` restores a saved preset at launch.
- **Export comparison PNG** saves both previews and the current control values.
  **Reset to current light theme** exactly restores the app's current inverted
  saved gradient with suppression off and 3 bins per half step.

Changes stay in this standalone experiment. It never saves the source project,
edits notes, or changes the production theme from its controls. The saved gradient
has been adopted in the main app's light theme. All three alternatives are also
available under **View > CQT / notation theme > Light**, with matching palettes
under **Dark**. Every main-app display theme uses three bins per half step.
Close the window to stop the tool.

## Vocal audio-to-MIDI experiment

### Interactive parameter GUI
## Branch and worktree separation

Keep application work on `main` and benchmark research on
`experiment/correction-heads`, using separate worktrees. On this machine,
`audio_to_midi-main` is the application worktree and `audio_to_midi` is the
experimental worktree.

Update each branch with `git pull --ff-only` from its own worktree. To bring
application updates into the experiments, first commit the research changes
(excluding environments, datasets and generated outputs), then run
`git merge main` from the experimental worktree after updating `main`.
Do not merge the entire experimental branch back into `main`; promote only
reviewed application changes with their focused tests.

## Stem self-similarity report

Render all WAV stems against the saved project's sixteenth-note grid:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.stem_similarity `
  --stems "C:\Users\steve\Downloads\peanut butter\preparation\ff0e0f8850894afba735b342d6eb04df\demucs" `
  --project "C:\Users\steve\Downloads\peanut butter\project.json"
Start-Process ".\experimental\outputs\stem_similarity\index.html"
```

The local HTML report includes CQT and Mel spectrograms, sixteenth-note SSMs,
1-bar SSMs, and 4-bar SSMs for every stem, plus all-stem overview images.
Images link to full-resolution PNGs; NPZ downloads contain exact features,
slice boundaries, RMS levels, normalized vectors, all three matrices, and
the four-bar window start bars.
`metadata.json` records timing, dimensions, and analysis settings.

Features average short-time spectral power within each sixteenth note, apply
`log1p(1000 * power / stem_peak_power)`, then normalize each slice for cosine
similarity. CQT uses 96 semitones from C1, fixed tuning; Mel uses 128 bins from
30 Hz to 11025 Hz. Both use 22050 Hz mono audio and a 256-sample hop.
The 1-bar and 4-bar windows compare **corresponding sixteenth-note positions**,
averaging their cosine scores. Four-bar windows advance one bar at a time
(bars 1-4, 2-5, 3-6, and so on); the axes show the window's starting bar.
Neither view pools a bar into one spectrum or ignores slice order.
There is no chroma folding or time warping.

The project grid supplies meter, downbeat, tempo, and optional timing anchors;
the saved display subdivision does not override the sixteenth-note spacing.
Pickup audio before the first nonnegative downbeat and incomplete trailing
slices/blocks are excluded. Silence below -60 dB RMS relative to each stem's
peak contributes zero, including silence against itself. This deliberately
keeps silence from looking like a repeated musical phrase; partly silent block
diagonals may be below one. All SSM panels share a fixed 0-1 color scale.
Generated reports stay under ignored `experimental/outputs/`, not on `main`.

The report links to a standalone **Bass repeat visualizer** with separate
start-match and extension sliders (initially 0.950 and 0.850). It highlights
contiguous diagonal runs of bar pairs at or above the extension threshold,
provided at least one pair meets the start threshold. The main diagonal is
ignored. Runs whose two ranges overlap are hidden by default and can be shown
for inspection. Click a colored cell or a candidate to inspect the bar scores.
The bass CQT viewport is four bars wide and covers C1 through B3. Click the
match rectangles below it to enable or disable aligned passages. Overlay
distinguishes the original from the strongest match at each bin; Average and
Median combine the original with the enabled matches per sixteenth note and
pitch bin in linear power before applying the fixed log display scale. With
only one enabled counterpart the average and median are the same.
To rebuild just the visualizer from saved matrices, run
`.\experimental\.venv\Scripts\python.exe -m experimental.bass_repeat_viewer`.

## Interactive parameter GUI

From the repository root:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.tuner_server
Start-Process "http://127.0.0.1:8765"
```

The GUI uses the corrected **39.0-65.6 second** region. It binds only to localhost.
The first launch builds a local analysis cache if needed; subsequent launches
reuse it. Use `--port 8766` if the default port is occupied. Stop a manually
launched server with Ctrl+C.

The GUI defaults to **madmom CNN in syllable mode**, with sustained-pitch
splitting and key correction **Off**. **Original baseline** disables syllable
mode and extra pitch splitting
and restores the original thresholds. It reproduces all five reviewed candidates
on the cached evidence. **Tuning defaults** restores the enhanced starting preset.
These GUI defaults do not change the original command-line experiment's defaults.

There are **five visible numeric controls**, plus model/key selectors:

| Control | Start | Suggested range | Effect |
|---|---:|---:|---|
| Neural onset threshold | 0.30 | 0.20-0.60 | Lower detects weaker syllable attacks; higher rejects weak proposals. |
| Voice energy gate | -35 dB | -45 to -25 dB | Raise to shorten quiet tails/remove quiet regions; -40 to -35 is a plateau on this clip. |
| Minimum syllable spacing | 0.12 s | 0.10-0.16 s | Raise to suppress closely spaced attack duplicates; does not impose this spacing on pitch-only slurs. |
| Slur pitch-change hold | 0.09 s | 0.06-0.12 s | Lower accepts shorter sustained pitch changes; raise toward 0.16 s if brief vibrato/slide excursions split too often. |
| Minimum split length | 0.08 s | 0.05-0.10 s | Lower accepts shorter syllable/pitch segments; raise to remove tiny fragments. It does not invent syllables. |

For librosa/SuperFlux/pitch-aware selections, **Flux onset threshold** (start
0.12) replaces the neural slider, so there are still five visible controls.
Suggested ranges above were measured on the corrected vocal region, not
calibrated across singers. Wider slider bounds remain available and preserve
existing valid presets.

Starting defaults fix pitch hysteresis at 0.75 semitone, CREPE periodicity at
0.35, note voiced-fraction/agreement rejection at zero, phrase gap at 60 ms and
optional key correction at one semitone. Hidden internal settings remain
validated and are preserved by preset loading/saving, tuning, preview and export.
An imported legacy preset retains legacy semantics; **Tuning defaults** restores
syllable mode. No manual split/edit action is added; the production app already
has that workflow.

The underlying neural network weights and spectral preprocessing are not changed
by these controls: this GUI tunes peak picking and note construction.

### Syllables versus slurs

Syllable mode uses neural/spectral attacks as **syllable proxies**, not a phonetic
or lyric transcription. A detected attack retriggers even at the same pitch.
A sustained pitch change away from an attack splits a vowel into exactly
connected/slurred notes. Attacks take priority over nearby pitch-change proposals.
Same-pitch legato splits, including ones collapsed by key correction, are merged
and their pitch/quality evidence is remeasured. Same-pitch syllable attacks are
**not** merged.

Acoustic pre-attack gaps/dips still determine earlier releases. Where an attack
has no measurable gap, a **10 ms rendering gap** encodes articulation in MIDI and
retriggering in the synth; this is explicitly labeled and is **not measured vocal
silence**. Pitch-only changes do not acquire gaps from energy dips. The original
baseline retains the old acoustic-gap-only tie/slur behavior.

Syllable mode also allows energy-backed SuperFlux retriggers if the primary
detector missed them: a 6 dB fall and recovery, voiced evidence and spacing away
from existing attacks are required. These are separate from pitch-only proposals
and appear in blue and the onset CSV with evidence labels. Sweeping this threshold
from 1 to 12 dB added **zero extra boundaries at default CNN settings**, so it was
not chosen as a primary control. At higher neural thresholds or with other
detectors the fallback can add proposals; it never adds regular time-grid splits.
Syllable mode couples recovery to the internal `energy_valley` value; the separate
`energy_recovery` setting is retained for the legacy hybrid only.
In syllable mode SuperFlux and the pitch-aware selection share the same helper
stack; the original baseline retains the distinct original hybrid.

### Measured sensitivity and example presets

Reproduce **224 one-at-a-time runs** on CNN/BRNN in legacy and syllable modes,
plus **27 joint spacing/hold/minimum-length combinations**:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.parameter_sweep
Start-Process .\experimental\outputs\syllable_parameter_sweep\review.html
```

The [sweep review](outputs/syllable_parameter_sweep/review.html),
[CSV](outputs/syllable_parameter_sweep/sensitivity.csv) and
[full report](outputs/syllable_parameter_sweep/report.json) retain source/cache
provenance, complete settings and measurements. **Load preset** accepts the
generated examples:

| CNN preset | Notes | Syllable starts | Pitch-only starts | Notes under 100 ms |
|---|---:|---:|---:|---:|
| [Balanced](outputs/syllable_parameter_sweep/balanced.json) | 101 | 91 | 10 | 3 |
| [More splits](outputs/syllable_parameter_sweep/more_splits.json) | 114 | 98 | 16 | 16 |
| [Fewer fragments](outputs/syllable_parameter_sweep/fewer_fragments.json) | 95 | 77 | 18 | 0 |

At the balanced settings, changing only minimum length from 50 to 100 ms moves
CNN output from 107 to 99 notes and short fragments from 10 to zero. Pitch hold
from 60 to 200 ms changes accepted pitch-only starts from 14 to 5 while retaining
91 syllable starts. The 90-120 ms hold interval is a plateau here. Spacing
80-160 ms changes syllable starts from 99 to 86 and short fragments from 11 to 3.
Pitch hysteresis 0.50-1.50 semitones changed only two notes, so it remains fixed
instead of using a control slot. Raising periodicity aggressively removes
voiced/pitch material, so it is not a substitute for fixing syllable boundaries.

**These are sensitivity/fragmentation measurements, not accuracy rankings.**
No syllable/onset ground truth is available. A long vowel or fast ornament can be
intentional; more splits increase short fragments and fewer fragments can merge
real syllables. Review the CQT and vocal-left/synth-right audio to choose.

The CQT updates after a short debounce, with raw onsets, measured pitch, extra
pitch-change proposals, and slur/tie/articulation note boxes. Zoom and pan affect
only the view. The note table includes measured voiced fraction, pitch agreement,
raw MIDI pitch and key-correction indicators.

**Render current A+B** produces a fresh full-excerpt vocal-left/synth-right
preview. Changing parameters stops/removes the old preview so it cannot be
mistaken for the new result. Click the CQT to seek after rendering. **Save/Load
preset** stores/restores parameter JSON. **Export** persists the currently
selected model's MIDI, WAV/FLAC, CQT plot, note/onset CSVs and a settings/provenance
JSON under the cache's `tuning_results` directory. Existing reviews are untouched.

Certainty is not an accuracy claim: CREPE periodicity is measured model evidence,
while note agreement is the fraction of voiced frames within half a semitone of
the measured note before key correction. The pitch tracker's original -45 dB
RMS gate remains in place in addition to the adjustable note-region energy gate.
Real passing/chromatic notes can be intentional, so key awareness is opt-in.

### Cache and reproducibility

The cache retains the original reviewed voiced pitch frames and fresh actual
CREPE periodicity. During verification, torchcrepe's frequency conversion was
found to add random SciPy pitch dither, which can change semitone rounding on
repeated runs. Reusing the reviewed contour avoids that comparison confound.
Freshly decoded pitch for previously unvoiced frames uses a fixed NumPy seed when
rebuilding. Source and reviewed-contour hashes plus library versions are checked;
a stale/mismatched cache fails explicitly.

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.tuner_server --rebuild --prepare-only
.\experimental\.venv\Scripts\python.exe -m pytest experimental\test_vocal_midi.py experimental\test_tuning.py -q
```

The first GUI load now also warms librosa/SuperFlux peak picking for the
energy-backed fallback. Initial JIT/import warmup can take noticeably longer
than later updates (especially while tests or other analysis run). The loading
status remains visible until cached results arrive.
Subsequent changes reuse neural activations and pitch evidence rather than
rerunning inference. The original baseline review must exist when rebuilding;
`--baseline` can select the matching reviewed report explicitly.

## Batch experiments

This folder is deliberately separate from the production application. No app
behavior or dependencies are changed. Generated audio, figures, models installed
in the experimental environment, and CSV/MIDI results stay local and are ignored
by Git. The runner reuses the app's existing CREPE pitch function read-only.

## Run

From the repository root, in PowerShell:

```powershell
.\experimental\setup.ps1
.\experimental\.venv\Scripts\python.exe -m pytest experimental\test_vocal_midi.py -q
.\experimental\.venv\Scripts\python.exe -m experimental.vocal_midi
.\experimental\.venv\Scripts\python.exe -m experimental.validate_outputs experimental\outputs\vocals_30s
Start-Process .\experimental\outputs\vocals_30s\review.html
```

Setup requires the app's existing `.venv` and Windows MSVC C++ Build Tools for
madmom. The experimental venv gets its own package installations and searches the
app's site-packages afterward through a `.pth` file; it does not install into or
modify the app's venv. Build prerequisites are installed before compiling the
commit-pinned madmom package. Python/library versions and model weight hashes
are recorded in each run's report.

Optional source/output/duration overrides:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.vocal_midi `
    --source "C:\Users\steve\Music\How We Go On From Here Project\1_How We Go On From Here 150bpm exact core_(Vocals).mp3" `
    --output ".\experimental\outputs\vocals_30s" --seconds 30 --bpm 150
```

Re-running overwrites the files in the chosen output folder. Use a different
`--output` directory to preserve a previous experiment.

### Corrected working region: 39 seconds to the end

The corrected requested region is **39.0-65.6 seconds of the original MP3**,
or **26.6 seconds**. The decoded source ends at sample 2,892,960 at 44,100 Hz;
this selection includes its exact final sample without truncation or padding.
The same five methods and settings are used, with earlier comparisons preserved.

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.vocal_midi `
    --start 39 --seconds 26.6 --output ".\experimental\outputs\vocals_39_to_end"
.\experimental\.venv\Scripts\python.exe -m experimental.validate_outputs experimental\outputs\vocals_39_to_end
Start-Process .\experimental\outputs\vocals_39_to_end\review.html
```

Open [the corrected review](outputs/vocals_39_to_end/review.html) for all five
CQT/pitch/onset/note overlays, MIDI exports, and vocals-left/synth-right players.

### Earlier explicit 10-second excerpts

To repeat the same five models/settings on **25.5-35.5 seconds of the original
MP3**, preserving the first loudest-window comparison:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.vocal_midi `
    --start 25.5 --seconds 10 --output ".\experimental\outputs\vocals_25p5_10s"
.\experimental\.venv\Scripts\python.exe -m experimental.validate_outputs experimental\outputs\vocals_25p5_10s
Start-Process .\experimental\outputs\vocals_25p5_10s\review.html
```

`--start` is an absolute timestamp in the source, **not** a timestamp relative to
the previous 30-second excerpt. It bypasses the loudest-window search. The entire
requested interval must exist; invalid or out-of-range intervals fail explicitly
rather than truncating. The report and review identify it as a selected excerpt.
Omitting `--start` preserves the original loudest-window selection behavior.

For **25.5 seconds on the previous review's playback clock**, the source start
is instead `14.763038548752834 + 25.5 = 40.26303854875283` seconds:

```powershell
.\experimental\.venv\Scripts\python.exe -m experimental.vocal_midi `
    --start 40.26303854875283 --seconds 10 --output ".\experimental\outputs\vocals_review25p5_10s"
.\experimental\.venv\Scripts\python.exe -m experimental.validate_outputs experimental\outputs\vocals_review25p5_10s
Start-Process .\experimental\outputs\vocals_review25p5_10s\review.html
```

Both interpretations have separate results: [original-source timestamp
review](outputs/vocals_25p5_10s/review.html) and [previous-preview timestamp
review](outputs/vocals_review25p5_10s/review.html). Each contains the same five
models, CQT overlays, MIDI, slur/tie/articulation labels, and stereo comparisons.
The latter extends 5.5 seconds beyond the end of the original 30-second excerpt.

## Selection and controlled comparison

The default source is the requested isolated vocal MP3. The runner decodes the
whole source at its original sample rate and chooses the exact maximum-energy
continuous 30-second window, considering **every original-sample-aligned window**.
Energy is the mean channel power, not downmixed power; stereo phase cancellation
cannot make a loud window look silent. It is not a 30-second grid or a peak sample.

The initial measured window is **14.763039-44.763039 seconds**. This is an
unquantized source position, not a beat-aligned edit.

All five candidates use:

- The same CREPE full contour, with one second of analysis context on either side
  where available. No key cleanup or beat-grid correction is applied.
- The same voicing/energy region mask and evidence-based note release policy.
- The same CQT: 36 bins/octave, C2 through just below C6, 22050 Hz analysis.
- The same median pitch assignment after skipping a short attack section.
- The same additive synthesizer with exactly the exported note times.

Onset comparisons:

| Candidate | What actually runs |
|---|---|
| librosa | Standard mel spectral flux, lag 1, no frequency maximum filter |
| SuperFlux | librosa's documented vibrato-suppression recipe, lag 2 and maximum filter size 3, 138 mel bands |
| madmom CNN | Actual pretrained multi-resolution Schlueter/Boeck onset CNN, not an untrained approximation |
| madmom BRNN | Actual eight-model offline bidirectional recurrent ensemble; this is not a second CNN |
| Pitch-aware | Sustained pitch-change hysteresis, voiced phrase entries, and SuperFlux retriggers gated by vowel-energy valley/recovery |

All parameters and raw onset timestamps are exported. Raw detector proposals are
shown even if voice gating/minimum note length prevents them becoming MIDI notes.
Voiced phrase entries can create notes without a raw detector proposal so that
missed attacks do not silently discard an entire sung phrase.

Neural peak picking uses a 0.30 probability threshold and **no smoothing**.
During validation, a 20 ms madmom smoothing kernel was found to reduce even a
0.988 CNN activation below threshold: its two-frame Hamming kernel is not
normalized. A regression test prevents this zero-onset failure.

The custom method specifically addresses legato pitch movement (which may have no
percussive attack), vibrato chatter, and same-pitch syllable rearticulation.
It is independent of the neural models; it does not train on this clip.

## Slurred, tied, and articulated

Each note's `link_to_next` describes its connection **to the next note**:

- **Slurred (S, green):** different pitches with exactly equal end/start times.
- **Tied (T, yellow):** same pitch with exactly equal end/start times.
- **Articulated (A, pink):** previous note ends before the next begins.
- **Phrase end (white):** final note, with no next note to classify.

This follows the requested WIDI timing convention. MIDI is written at 9600 PPQN
and 150 BPM without rhythmic snapping; connected boundaries share the exact
same tick, and note-off precedes note-on at that tick.

Long voicing gaps (60 ms or more) separate phrases. Before a detected internal
boundary, a 20 ms unvoiced interval or a sustained energy valley supports an
earlier release. The energy valley must be at least 6 dB below the preceding body
and 4 dB below the following recovery for 20 ms. Otherwise notes stay connected.
There is no invented fixed articulation gap.

The synth keeps a continuous oscillator/envelope across connected notes
(same-pitch ties have no amplitude retrigger), but restarts after actual gaps.
CSV note tables include the start/end evidence and measured gap in milliseconds.

These are **acoustic estimates, not musical ground truth**. Breath, consonants,
separation artifacts, reverb and overlapping singers can confuse both voicing
and articulation. A detected same-pitch tie can be an unnecessary onset split.
Review those before deciding to merge ties or integrate any policy into the app.

## Review outputs

Open [the review page](outputs/vocals_30s/review.html) after a run. It contains:

- One all-method CQT overview and one detailed three-panel CQT figure per method.
  The 10-second panels are easier to inspect than squeezing 30 seconds into one
  figure. Open the full-resolution images to zoom in.
- Cyan measured pitch, orange dashed raw onsets, and labeled exported-note boxes.
- RMS and onset-activation plots for each method.
- Stereo `*_AB.wav`: mono vocal **left**, additive synth **right**, with no shift,
  padding, or resampling of the final audio sample grid. Use headphones.
- Lossless `*_AB.flac` versions, embedded directly into the review page so
  browser players also work when the integrated preview blocks file-based audio.
  The page needs no web server and sends no audio to an external service.
- MIDI, note CSVs, raw onset CSVs, pitch frames, and the original stereo excerpt.
- `report.json`: source/window provenance, versions, model hashes, parameters,
  durations, descriptive counts, and all note records.
- `validation.json`: independent recomputation of the loudest window, output
  shapes, MIDI boundary/tick checks, and both audio-channel reconstruction errors.

Audio channel levels are peak-limited to 0.85; synth RMS is matched to the vocal
unless its peak limit intervenes. Original stereo vocals are downmixed only for
the left channel of the comparison, while the separate excerpt preserves them.
The synth is a local additive preview, not a rendered third-party soundfont.

No reference note labels exist yet. Counts and duration distributions do **not**
establish which detector is most accurate. Review onset precision, repeated
same-pitch syllables, slurs, and note releases before choosing a winner.

### Initial comparison

| Method | Raw onsets | MIDI notes | Slurred links | Tied links | Articulated links |
|---|---:|---:|---:|---:|---:|
| librosa | 73 | 76 | 20 | 6 | 49 |
| SuperFlux | 57 | 64 | 12 | 5 | 46 |
| madmom CNN | 105 | 104 | 36 | 15 | 52 |
| madmom BRNN | 89 | 92 | 35 | 8 | 48 |
| Pitch-aware | 92 | 91 | 35 | 4 | 51 |

Each candidate also has one final phrase-end note. These descriptive results
are for the requested 30-second excerpt with four PyTorch CPU threads. The
runner limits PyTorch to four threads in its own process to avoid excessive
CPU contention; it does not change the app's process or global environment.

## Sources and integration restrictions

- [librosa SuperFlux example](https://librosa.org/doc/latest/auto_examples/plot_superflux.html).
  This is the librosa recipe, not a claim of bit-identical original SuperFlux code.
- [madmom onset processors](https://madmom.readthedocs.io/en/latest/modules/features/onsets.html).
  CNN: Jan Schlueter and Sebastian Boeck, *Musical Onset Detection with
  Convolutional Neural Networks* (2013). BRNN: the offline model ensemble supplied
  by madmom; architecture and exact model files are recorded in the report.
- [madmom model licensing](https://github.com/CPJKU/madmom_models):
  **CC BY-NC-SA 4.0**. Do not integrate the pretrained weights into a commercial
  product without appropriate permission/licensing. This experiment does not
  redistribute weights or change the app.
