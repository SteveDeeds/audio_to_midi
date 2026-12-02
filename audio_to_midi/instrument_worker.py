"""Raw-stem instrument extraction using production-owned sampler DSP."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
from time import perf_counter
import zipfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
import soundfile as sf
from threadpoolctl import threadpool_limits

from audio_to_midi.domain import Note, Project, Track
from audio_to_midi.instruments import MIN_FREE_BYTES, eligibility
from audio_to_midi.instrument_tensor import fit_tensor, predict_tensor
from audio_to_midi.storage import load_project
from audio_to_midi.sampler.trajectories import (
    SYNTHETIC_BUDGET, expanded_observations, texture_wave,
)
from audio_to_midi.sampler.audio import (
    RATE, Candidate, endpoint_fade, file_hash, refine_attack,
)
from audio_to_midi.sampler.audio import measure_release, render_note, sampler_wav
from audio_to_midi.sampler.presets import (
    PREVIEW_HOLD, ROOTS, VELOCITIES, cached_render, calibrate_roots, render_key,
    render_sample, save_render, write_preset, zones,
)
from audio_to_midi.sampler.fast import istft
from audio_to_midi.sampler.spectral import analyze_bins
from audio_to_midi.sampler.audio import blend_attack, fundamental
from audio_to_midi.sampler.trajectories import REFERENCE_FREQUENCY, observations, pitch_onset, spectral_power

MAX_DECODED_BYTES = 512 * 1024 ** 2


def prepare_note(
    note: Note, index: int, rows: list[tuple[float, float, Note]], audio: np.ndarray, role: str,
) -> tuple[dict, dict]:
    start, end, _ = rows[index]
    duration = len(audio) / RATE
    if not 0 <= start < end or start >= duration:
        raise ValueError("Note onset is outside the stem audio.")
    same_pitch = [s for s, _, n in rows[index + 1:] if n.pitch == note.pitch and s > start]
    following = min(same_pitch, default=duration)
    stop = min(duration, following, max(end, start + .35) if role == "drums" else end)
    if stop - start < .02:
        raise ValueError("Less than 20 ms of source audio.")
    warnings = []
    overlap = any(i != index and s < end and start < e for i, (s, e, _) in enumerate(rows))
    if overlap:
        warnings.append("Overlapping notes contribute mixed stem observations at reduced fitting weight.")
    lower, upper = max(0., start - .045), min(start + .045, stop - .012)
    attack, confidence = start, .1
    if lower <= start <= upper and upper > lower:
        if role == "drums":
            attack, _ = refine_attack(audio, RATE, start, lower, upper)
            confidence = 1.
        else:
            onset = pitch_onset(audio, RATE, note.pitch, start, lower, upper, accelerated=True)
            attack, confidence = onset["onset"], onset["confidence"]
            if onset["status"].startswith("Weak"):
                warnings.append(onset["status"])
    else:
        warnings.append("Too little onset-search context; saved MIDI onset retained.")
    wave = audio[round(attack * RATE):round(stop * RATE)].astype(np.float64)
    clean_end = len(wave) / RATE - .005
    if clean_end <= .01 or not np.isfinite(wave).all() or np.mean(wave ** 2) < 1e-10:
        raise ValueError("No finite, non-silent note body.")
    expected = 440 * 2 ** ((note.pitch - 69) / 12)
    power_curve = gaussian_filter1d(wave ** 2, .005 * RATE)
    peak = int(np.argmax(power_curve[:max(1, round(min(.04, clean_end) * RATE))])) / RATE
    boundary = .005 if role == "drums" else max(.055, peak + .025)
    preferred_fft = 512 if role == "drums" else (4096 if expected < 200 else 1024)
    if role == "bass" and clean_end > .45:
        boundary = max(.2, peak + 3 / expected)
    if clean_end - boundary < .015:
        boundary = min(boundary, clean_end * .25)
        warnings.append("Short note uses a shorter protected attack and adaptive spectral window.")
    fft = preferred_fft
    while fft > 128 and (fft + 12 * (fft // 32)) / RATE > clean_end - boundary:
        fft //= 2
    model = analyze_bins(wave, RATE, clean_end, fft=fft, hop=fft // 32,
                         clean_start=boundary, accelerated=True)
    if role == "drums":
        frequency = REFERENCE_FREQUENCY
    elif clean_end - boundary >= 3 / expected:
        frequency = fundamental(wave, RATE, note.pitch, boundary, clean_end,
                                minimum_seconds=min(.03, (clean_end - boundary) / 2))
    else:
        frequency = expected
        warnings.append("Too few cycles to estimate tuning reliably; saved MIDI pitch supplies tuning.")
    powers = spectral_power(np.abs(model["bank"]), fft=fft)
    power = float(np.mean(powers) if role == "drums" else np.median(powers))
    if power < 1e-12:
        raise ValueError("Post-attack body has insufficient spectral power.")
    trajectory_id = f"{note.id}:{note.start}:{note.end}:{note.pitch}"
    candidate = Candidate(trajectory_id, note.pitch, note.source, start, end, attack, stop, 0., 0., 0.)
    release, measured = .15, None
    if role != "drums":
        next_note = min((s for s, _, _ in rows if s >= end), default=duration)
        try:
            measured = measure_release(audio, RATE, end, min(next_note - .03, end + .35, duration))
            release = measured["seconds_to_minus_60_db"]
        except ValueError as exc:
            warnings.append(f"Provisional 150 ms release: {exc}")
    source = {
        "wave": wave, "candidate": candidate, "clean_end": clean_end, "boundary": boundary,
        "model": model, "frequency": frequency, "power": power,
        "loudness_db": float(10 * np.log10(power)),
        "weight": confidence * (.25 if overlap else 1.), "blend_seconds": .1 if fft == 4096 else .035,
        "release_seconds": release,
    }
    audit = {
        "note_id": note.id, "trajectory_id": trajectory_id, "pitch": note.pitch,
        "saved_beats": {"start": str(note.start), "end": str(note.end)},
        "start_seconds": start, "end_seconds": end, "attack_seconds": attack,
        "fft": fft, "fitting_weight": source["weight"], "warnings": warnings,
        "release_measurement": measured,
    }
    return source, audit


def train_full_stem(project: Project, track: Track, native: np.ndarray, rate: int) -> tuple[list[dict], dict, np.ndarray, dict, tuple]:
    divisor = int(np.gcd(rate, RATE))
    audio = resample_poly(native, RATE // divisor, rate // divisor).astype(np.float32)
    notes = track.notes.resolved()
    rows = sorted([(project.grid.beat_to_seconds(n.start), project.grid.beat_to_seconds(n.end), n)
                   for n in notes], key=lambda row: (row[0], row[2].pitch, row[1]))
    drums = track.role == "drums"
    minimum = min(440 * 2 ** ((n.pitch - 69) / 12) for n in notes)
    maximum = RATE / 2 if drums else RATE / 2 * REFERENCE_FREQUENCY / (minimum * .98)
    canonical = np.linspace(0, maximum, 257 if drums else 2049)
    chunks, donors, audit_rows = [], {}, []
    for index, (_, _, note) in enumerate(rows):
        print(f"Analyzing and extending note {index + 1}/{len(rows)} (MIDI {note.pitch})...", flush=True)
        try:
            source, audit = prepare_note(note, index, rows, audio, track.role)
        except ValueError as exc:
            audit_rows.append({"note_id": note.id, "pitch": note.pitch,
                               "saved_beats": {"start": str(note.start), "end": str(note.end)},
                               "status": "excluded", "reason": str(exc)})
            print(f"Excluded note {note.id}: {exc}", flush=True)
            continue
        if drums:
            coords, logs, valid, weights, ids = observations([source], canonical)
            chunk = (coords, logs, valid, weights, ids, np.zeros(len(coords), dtype=bool))
        else:
            source["extended_wave"], _ = texture_wave(
                source, seconds=source["clean_end"] + .6, accelerated=True,
            )
            protected = round(source["boundary"] * RATE)
            if not np.array_equal(source["extended_wave"][:protected], source["wave"][:protected]):
                raise RuntimeError("Training extension changed its protected attack.")
            chunk = expanded_observations([source], canonical)
            source.pop("extended_wave")
        chunks.append(chunk)
        audit["status"] = "included"
        audit_rows.append(audit)
        if source["clean_end"] > 1.5:
            source["wave"] = source["wave"][:round(1.505 * RATE)].copy()
            source["clean_end"] = 1.5
            source["model"] = analyze_bins(
                source["wave"], RATE, 1.5, fft=source["model"]["fft"], hop=source["model"]["hop"],
                clean_start=source["boundary"], accelerated=True,
            )
        old = donors.get(note.pitch)
        if old is None or (source["weight"], source["clean_end"]) > (old["weight"], old["clean_end"]):
            donors[note.pitch] = source
    if not chunks:
        raise ValueError("No identified notes have usable spectral bodies; see the reported exclusions.")
    coords, logs, valid, weights = [np.concatenate([c[i] for c in chunks]) for i in range(4)]
    ids, synthetic = [np.concatenate([c[i] for c in chunks]) for i in (4, 5)]
    supported_end = np.flatnonzero(valid.any(axis=0))[-1] + 1
    canonical, logs, valid = canonical[:supported_end], logs[:, :supported_end], valid[:, :supported_end]
    if not drums:
        for trajectory in np.unique(ids):
            selected = ids == trajectory
            if not np.isclose(weights[selected & synthetic].sum() / weights[selected].sum(), SYNTHETIC_BUDGET):
                raise RuntimeError("Generated observations exceeded their per-note fitting budget.")
    fitted = fit_tensor(coords, logs, valid, weights, categorical_pitch=drums)
    included = sum(row["status"] == "included" for row in audit_rows)
    audit = {"scope": "All resolved notes across the full stem", "identified_notes": len(rows),
             "training_notes": included, "excluded_notes": len(rows) - included, "notes": audit_rows,
             "regression": "Bounded-memory weighted kernel tensor; not a dense Gaussian-process posterior"}
    print(f"Tensor uses {included}/{len(rows)} notes across the full stem; {len(rows)-included} exclusions.", flush=True)
    return list(donors.values()), fitted, canonical, audit, (coords, logs, valid, weights, ids, synthetic)


def render_drum(pitch: int, velocity: int, velocity_zone: tuple[int, int],
                sources: list[dict], fitted: dict, canonical: np.ndarray) -> dict:
    source = next(s for s in sources if s["candidate"].pitch == pitch)
    model = source["model"]
    power = source["power"] * (velocity / 127) ** 4
    times = np.arange(model["spectrum"].shape[1]) * model["hop"] / RATE
    normalized, _ = predict_tensor(fitted, np.array([[10 * np.log10(power), pitch, t] for t in times]))
    native = np.fft.rfftfreq(model["fft"], 1 / RATE)
    magnitude = np.exp(np.stack([np.interp(native, canonical, row) for row in normalized], axis=1)
                       + .5 * np.log(power))
    spectrum = model["spectrum"]
    phase = np.divide(spectrum, np.abs(spectrum), out=np.ones_like(spectrum), where=np.abs(spectrum) > 0)
    predicted = istft(magnitude * phase, len(source["wave"]), model["fft"], model["hop"])
    wave = blend_attack(source["wave"] * np.sqrt(power / source["power"]), predicted, RATE,
                        start_seconds=source["boundary"], end_seconds=min(source["boundary"] + .015, source["clean_end"]))
    wave = endpoint_fade(wave, seconds=.002)
    return {
        "pitch": pitch, "velocity": velocity, "name": f"GM-{pitch}", "key_zone": (pitch, pitch),
        "velocity_zone": velocity_zone, "wave": wave, "loop": None, "loop_object": None,
        "one_shot": True, "release_seconds": .05, "carrier_note_id": source["candidate"].id,
        "warnings": ["Drum hits can contain simultaneous voices; GM pitches are categorical, not retuned."],
        "cache_hit": False,
    }


def calibrate_drums(records: list[dict]) -> list[dict]:
    calibration = []
    for pitch in sorted({r["pitch"] for r in records}):
        layers = [r for r in records if r["pitch"] == pitch]
        peak = max(float(np.max(np.abs(r["wave"]))) for r in layers)
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError("Cannot calibrate silent or invalid drum samples.")
        gain = 10 ** (-1 / 20) / peak
        for record in layers:
            record["gain"] = gain
        calibration.append({"pitch": pitch, "gain": gain, "peak_dbfs": -1.})
    return calibration


def build_instrument(snapshot: Path, output: Path, cache: Path) -> None:
    started = perf_counter()
    project = load_project(snapshot)
    if len(project.tracks) != 1:
        raise ValueError("Instrument snapshot must contain exactly one selected track.")
    track = project.tracks[0]
    reason = eligibility(track)
    if reason:
        raise ValueError(reason)
    if output.exists():
        raise ValueError("Use a new output directory.")
    source_path = Path(track.audio_path)
    info = sf.info(source_path)
    first, last = 0, info.frames
    if (last - first) * info.channels * 4 > MAX_DECODED_BYTES:
        raise ValueError("Stem requires more than 512 MiB of decoded audio; use a shorter source.")
    if shutil.disk_usage(output.parent).free < MIN_FREE_BYTES:
        raise OSError("Instrument extraction needs at least 1 GiB of free disk space.")
    if output.resolve().is_relative_to(source_path.resolve().parent):
        raise ValueError("Instrument output must be outside the source media directory.")
    hashes = {
        "source_audio": file_hash(source_path), "resolved_snapshot": file_hash(snapshot / "project.json"),
        "extraction_code": file_hash(Path(__file__)),
        "tensor_code": file_hash(Path(__file__).with_name("instrument_tensor.py")),
    }
    output.mkdir()
    cache.mkdir(parents=True, exist_ok=True)
    stages = {}
    previous = started

    def stage(label: str) -> None:
        nonlocal previous
        now = perf_counter()
        stages[label] = now - previous
        previous = now
        print(f"{label}: {stages[label]:.2f}s", flush=True)

    with threadpool_limits(limits=1):
        print("Loading selected stem; source audio and project remain read-only.", flush=True)
        stereo, rate = sf.read(source_path, start=first, stop=last, dtype="float32", always_2d=True)
        if not np.isfinite(stereo).all():
            raise ValueError("Stem contains non-finite audio.")
        native = stereo.mean(axis=1)
        del stereo
        stage("Loading and hashing")
        sources, fitted, canonical, source_audit, training = train_full_stem(project, track, native, rate)
        del native
        stage("Analyzing all notes, extending sustains and fitting full-stem tensor")
        coords, logs, valid, weights, ids, synthetic = training
        np.savez_compressed(
            output / "expanded-tensor.npz", coordinates=coords, normalized_logs=logs, valid=valid,
            weights=weights, note_ids=ids, synthetic=synthetic, canonical_frequencies=canonical,
        )
        stage("Building observations and fitting tensor")
        name = track.role.title()
        metadata = {
            "hashes": hashes, "pitch_span": [int(coords[:, 1].min()), int(coords[:, 1].max())],
            "loudness_span_db": [float(coords[:, 0].min()), float(coords[:, 0].max())],
            "trajectories": source_audit["training_notes"], "fitting_observations": len(coords),
        }
        pitches = sorted(s["candidate"].pitch for s in sources)
        if track.role == "drums":
            roots = tuple(pitches)
            key_zones = [(pitch, pitch) for pitch in roots]
        else:
            roots = ROOTS.get(name, tuple(range(max(0, pitches[0] - 12), min(127, pitches[-1] + 12) + 1, 12)))
            roots = tuple(sorted(set(roots) | {p for p in (pitches[0], pitches[-1]) if p < roots[0] or p > roots[-1]}))
            key_zones = zones(roots, roots[0] // 12 * 12, min(127, roots[-1] // 12 * 12 + 11))
        velocity_zones = zones(VELOCITIES, 1, 127)
        sample_count = len(roots) * len(VELOCITIES)
        reference_power = float(np.percentile([s["power"] for s in sources], 95))
        records = []
        for pitch, key_zone in zip(roots, key_zones):
            for velocity, velocity_zone in zip(VELOCITIES, velocity_zones):
                if shutil.disk_usage(output.parent).free < MIN_FREE_BYTES:
                    raise OSError("Disk space dropped below 1 GiB; completed renders remain in the cache.")
                key = render_key(name, pitch, velocity, hashes, "fast")
                path = cache / f"{key}.npz"
                if path.exists():
                    record = cached_render(path, key)
                    record["key_zone"], record["velocity_zone"] = key_zone, velocity_zone
                    print(f"Reusing completed sample {len(records) + 1}/{sample_count}.", flush=True)
                else:
                    print(f"Rendering sample {len(records) + 1}/{sample_count}...", flush=True)
                    if track.role == "drums":
                        record = render_drum(pitch, velocity, velocity_zone, sources, fitted, canonical)
                    else:
                        record = render_sample(name, pitch, velocity, key_zone, velocity_zone,
                                               sources, fitted, canonical, metadata, reference_power, "fast",
                                               predictor=predict_tensor)
                        record["mean_kernel_support_uncertainty"] = record.pop("mean_latent_variance")
                    save_render(path, key, record)
                records.append(record)
        calibration = (calibrate_drums(records) if track.role == "drums"
                       else calibrate_roots(records, target_dbfs=-12.))
        stage("Rendering, looping and calibration (4 fast passes)")

    package = output / "Instrument"
    folder = package / "Samples"
    folder.mkdir(parents=True)
    previews = []
    for record in records:
        wave = record.pop("wave") * record["gain"]
        loop = record.pop("loop_object")
        path = folder / f'{name}_{record["name"]}_v{record["velocity"]:03d}.wav'
        if loop is None:
            sf.write(path, wave, RATE, subtype="PCM_24")
        else:
            path.write_bytes(sampler_wav(wave, RATE, record["pitch"], loop))
        record["file"] = f"Samples/{path.name}"
        record["sha256"] = file_hash(path)
        record["frames"] = len(wave)
        preview = output / f'preview-{record["pitch"]}-{record["velocity"]}.wav'
        preview_wave = wave if loop is None else render_note(wave, loop, RATE, PREVIEW_HOLD, record["release_seconds"])
        sf.write(preview, preview_wave,
                 RATE, subtype="PCM_16")
        previews.append(
            f'<p>{html.escape(record["name"])} / velocity {record["velocity"]}</p>'
            f'<audio controls preload="none" src="{preview.name}"></audio>'
        )
        decoded, actual_rate = sf.read(path, dtype="float64")
        if (actual_rate != RATE or not np.isfinite(decoded).all()
                or np.max(np.abs(decoded)) > 10 ** (-1 / 20) + 1e-6
                or (loop is not None and (loop.end != len(decoded) or (loop.end - loop.start) / RATE < 2.5))):
            raise RuntimeError(f"Exported WAV failed validation: {path.name}")
    write_preset(package / f"{name}.dspreset", records, volume=10 ** (5.3 / 20), crossfade=True)
    audit = {
        "role": track.role, "source": str(source_path), "input_sha256": hashes,
        "source_frame_interval": [first, last], "source_analysis": source_audit,
        "training_trajectories": source_audit["training_notes"],
        "generated_fitting_weight": 0. if track.role == "drums" else SYNTHETIC_BUDGET,
        "calibration": calibration, "samples": records,
        "playback": {"velocity_crossfade": "linear", "pitch_crossfade": track.role != "drums",
                     "sampler_volume_db": 5.3, "minimum_sampler_version": "1.14.2"},
    }
    (package / "analysis.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    (package / "README.txt").write_text(
        f"Experimental {name} instrument. Open {name}.dspreset; keep Samples alongside it.\n"
        f"Full-stem tensor; 24 kHz mono; {len(records)} modeled pitch/velocity samples.\n"
        f"All {source_audit['identified_notes']} resolved notes considered; "
        f"{source_audit['training_notes']} included, {source_audit['excluded_notes']} explicit exclusions.\n"
        "Weighted kernel regression uses all included observations without a dense covariance matrix.\n"
        "Pitched training extensions: 64 projection passes. Final sustains: 4 fast passes; one worker.\n"
        "Long loops have one baked 120 ms crossfade; sampler applies note-off release.\n"
        "Unavailable release fits are explicitly provisional (150 ms). Drum voices are unlooped GM one-shots.\n"
        "Decent Sampler 1.14.2+ required. Velocity layers blend linearly between 40/80/120.\n"
        "Pitched roots blend linearly across keys; drum keys remain categorical. Blend gains sum to one.\n"
        "Out-of-range pitch/velocity synthesis is a prediction; bleed and artifacts can remain.\n"
        "Pitched root loud layers target -12 dBFS sustain RMS; all WAVs have -1 dBFS peak protection.\n"
        "Preset volume adds 5.3 dB to compensate the default sampler output attenuation.\n"
        "Vocal presets retain sampled articulation/vowels; they are not lyric or singing synthesis.\n"
        "Browser previews are reference renders, not native Decent Sampler validation.\n",
        encoding="utf-8",
    )
    archive = output / f"{name}-Instrument.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(output))
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:
            raise RuntimeError("Instrument ZIP failed validation.")
    if file_hash(source_path) != hashes["source_audio"]:
        raise RuntimeError("Source audio changed during extraction; export not published.")
    (output / "report.html").write_text(
        f'<!doctype html><html><meta charset="utf-8"><title>{name} instrument</title>'
        f'<h1>Experimental {name} instrument</h1><p><a href="Instrument/{name}.dspreset">'
        f'Open {name}.dspreset in Decent Sampler</a> | <a href="{archive.name}">Download ZIP</a></p>'
        '<p>Keep Samples beside the preset. Modeled layers and pitch extrapolations may contain artifacts. '
        'Previews use a reference release renderer, not the native sampler. '
        f'{source_audit["training_notes"]}/{source_audit["identified_notes"]} notes trained; '
        f'{source_audit["excluded_notes"]} exclusions are listed in Instrument/analysis.json. '
        'Unmeasurable releases are provisional (150 ms). Vocals retain sampled vowels/articulation.</p>'
        + "".join(previews) + "</html>",
        encoding="utf-8",
    )
    stage("Exporting and validating WAVs, preset and ZIP")
    timings = {
        "builder_seconds": perf_counter() - started, "stages_seconds": stages,
        "samples": len(records), "cache_hits": sum(r["cache_hit"] for r in records),
        "training_notes": source_audit["training_notes"], "excluded_notes": source_audit["excluded_notes"],
        "mode": "fast", "workers": 1, "training_projection_iterations": 64,
        "export_projection_iterations": 4,
    }
    (output / "timings.json").write_text(json.dumps(timings, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Validated {name} preset: {timings['builder_seconds']:.1f}s; "
          f"{timings['cache_hits']}/{len(records)} cached samples.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    build_instrument(args.snapshot, args.output, args.cache)


if __name__ == "__main__":
    main()
