"""Playable instrument mapping, calibration, rendering and atomic sample caches."""
from __future__ import annotations
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Callable
import xml.etree.ElementTree as ET
import librosa
import numpy as np
from scipy.signal import resample_poly
from audio_to_midi.instrument_tensor import predict_tensor
from audio_to_midi.sampler.audio import RATE, SustainLoop, bake_loop, endpoint_fade, file_hash, find_loop
from audio_to_midi.sampler.spectral import analyze_bins
from audio_to_midi.sampler.trajectories import conditional_curve, spectral_power, texture_wave

VELOCITIES = (40, 80, 120)
ROOTS = {"Bass": (16, 28, 40, 52), "Other": (52, 64, 76, 88)}
HOLD = 8.
PREVIEW_HOLD = 14.


def zones(centers: tuple[int, ...], low: int, high: int) -> list[tuple[int, int]]:
    if (not centers or not 0 <= low <= centers[0] <= centers[-1] <= high <= 127
            or any(b <= a for a, b in zip(centers, centers[1:]))):
        raise ValueError("Mapping centers must increase inside the requested MIDI range.")
    edges = [low, *((a + b + 1) // 2 for a, b in zip(centers, centers[1:])), high + 1]
    return [(a, b - 1) for a, b in zip(edges, edges[1:])]


def retuned_source(source: dict, pitch: int, velocity: int, reference_power: float, *,
                   accelerated: bool = False) -> dict:
    if not 1 <= velocity <= 127 or reference_power <= 0:
        raise ValueError("Preset rendering needs a valid velocity and positive reference power.")
    expected = float(librosa.midi_to_hz(pitch))
    factor = Fraction(source["frequency"] / expected).limit_denominator(4096)
    ratio = factor.denominator / factor.numerator
    wave = resample_poly(source["wave"], factor.numerator, factor.denominator)
    fft = max(128, 32 * round(source["model"]["fft"] / ratio / 32))
    hop = fft // 32
    boundary, clean_end = source["boundary"] / ratio, source["clean_end"] / ratio
    model = analyze_bins(wave, RATE, clean_end, fft=fft, hop=hop, clean_start=boundary, accelerated=accelerated)
    power = float(np.median(spectral_power(np.abs(model["bank"]), fft=fft)))
    target_power = reference_power * (velocity / 127) ** 4
    if power < 1e-12:
        raise ValueError("Retuned donor body has insufficient perceived loudness.")
    wave *= np.sqrt(target_power / power)
    model = analyze_bins(wave, RATE, clean_end, fft=fft, hop=hop, clean_start=boundary, accelerated=accelerated)
    return {**source, "wave": wave, "model": model, "boundary": boundary, "clean_end": clean_end,
            "candidate": replace(source["candidate"], pitch=pitch), "ratio": ratio,
            "frequency": source["frequency"] * ratio, "loudness_db": float(10 * np.log10(target_power)),
            "blend_seconds": source.get("blend_seconds", .035) / ratio}


def blend_weights(centers: tuple[int, ...], low: int, high: int) -> np.ndarray:
    zones(centers, low, high)
    values = np.arange(low, high + 1)
    return np.stack([
        np.interp(values, centers, np.arange(len(centers)) == index)
        for index in range(len(centers))
    ])


def write_preset(path: Path, records: list[dict], *, volume: float = .5,
                 crossfade: bool = False) -> None:
    root = ET.Element("DecentSampler", {"minVersion": "1.14.2" if crossfade else "1.0.0"})
    groups = ET.SubElement(root, "groups", {"volume": str(volume)})
    if crossfade:
        velocities = tuple(sorted({r["velocity"] for r in records}))
        velocity_weights = blend_weights(velocities, 1, 127)
        roots = tuple(sorted({r["pitch"] for r in records if r["loop"] is not None}))
        if roots:
            low = min(r["key_zone"][0] for r in records if r["loop"] is not None)
            high = max(r["key_zone"][1] for r in records if r["loop"] is not None)
            key_weights = blend_weights(roots, low, high)
        modulators = ET.SubElement(root, "modulators")
        velocity_modulator = ET.SubElement(modulators, "midiVelocity", {
            "scope": "voice", "modAmount": "1.0",
        })
    for group_index, record in enumerate(records):
        group = ET.SubElement(groups, "group", {
            "name": f'{record["name"]} v{record["velocity"]}', "ampVelTrack": "0",
            "attack": "0", "decay": "0", "sustain": "1",
            "release": f'{record["release_seconds"]:.6f}', "releaseCurve": "100",
        })
        attributes = {
            "path": record["file"], "rootNote": str(record["pitch"]),
            "loNote": str(record["key_zone"][0]), "hiNote": str(record["key_zone"][1]),
            "loVel": str(record["velocity_zone"][0]), "hiVel": str(record["velocity_zone"][1]),
        }
        if record["loop"] is None:
            group.set("ampEnvEnabled", "false")
            group.set("pitchKeyTrack", "0")
            attributes["loopEnabled"] = "false"
        else:
            attributes.update({
                "loopEnabled": "true", "loopStart": str(record["loop"]["start"]),
                "loopEnd": str(record["loop"]["end"] - 1), "loopCrossfade": "0",
            })
        if not crossfade:
            ET.SubElement(group, "sample", attributes)
            continue
        weights = velocity_weights[velocities.index(record["velocity"])]
        active = np.flatnonzero(weights > 0) + 1
        attributes.update({"loVel": str(active[0]), "hiVel": str(active[-1])})
        knots = sorted({0, *velocities, 127})
        ET.SubElement(velocity_modulator, "binding", {
            "type": "amp", "level": "group", "groupIndex": str(group_index),
            "parameter": "AMP_VOLUME", "modBehavior": "multiply", "translation": "table",
            "translationTable": ";".join(
                f"{value / 127:.12f},{weights[max(1, value) - 1]:.12f}" for value in knots
            ),
        })
        if record["loop"] is None:
            ET.SubElement(group, "sample", attributes)
        else:
            # Static per-key gains avoid global MIDI bindings changing already held notes.
            for pitch, weight in enumerate(key_weights[roots.index(record["pitch"])], start=low):
                if weight > 0:
                    ET.SubElement(group, "sample", {
                        **attributes, "loNote": str(pitch), "hiNote": str(pitch),
                        "volume": f"{weight:.12f}",
                    })
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def calibrate_roots(records: list[dict], *, target_dbfs: float = -18., peak_dbfs: float = -1.) -> list[dict]:
    if not records:
        raise ValueError("Calibration needs at least one sample root.")
    if not np.isfinite([target_dbfs, peak_dbfs]).all() or not target_dbfs < peak_dbfs <= 0:
        raise ValueError("Sustain RMS must be below a finite, nonpositive peak ceiling.")
    start, end = round(3.8 * RATE), round(6. * RATE)
    calibration = []
    for pitch in sorted({r["pitch"] for r in records}):
        layers = [r for r in records if r["pitch"] == pitch]
        if any(r["wave"].ndim != 1 or len(r["wave"]) < end
               or not np.isfinite(r["wave"]).all() for r in layers):
            raise ValueError("Calibration needs finite mono samples covering the late sustain window.")
        loud = max(layers, key=lambda r: r["velocity"])
        rms = float(np.sqrt(np.mean(loud["wave"][start:end] ** 2)))
        peak = max(float(np.max(np.abs(r["wave"]))) for r in layers)
        if rms <= 0 or peak <= 0:
            raise ValueError("Cannot calibrate a silent sustain or root.")
        requested, ceiling = 10 ** (target_dbfs / 20) / rms, 10 ** (peak_dbfs / 20) / peak
        gain = min(requested, ceiling)
        for record in layers:
            record["gain"] = gain
        calibration.append({"pitch": pitch, "gain": gain, "gain_db": float(20 * np.log10(gain)),
                            "sustain_window_seconds": [3.8, 6.], "target_rms_dbfs": target_dbfs,
                            "achieved_rms_dbfs": float(20 * np.log10(rms * gain)),
                            "peak_dbfs": float(20 * np.log10(peak * gain)),
                            "peak_limited": ceiling < requested})
    return calibration


def render_key(name: str, pitch: int, velocity: int, hashes: dict, mode: str) -> str:
    modules = ("presets.py", "trajectories.py", "spectral.py", "fast.py", "audio.py")
    parameters = {"instrument": name, "pitch": pitch, "velocity": velocity, "mode": mode, "seconds": HOLD,
                  "input_hashes": hashes,
                  "code_hashes": {p: file_hash(Path(__file__).with_name(p)) for p in modules},
                  "versions": {p: version(p) for p in ("numpy", "scipy", "librosa", "numba")}}
    return hashlib.sha256(json.dumps(parameters, sort_keys=True).encode("utf-8")).hexdigest()


def cached_render(path: Path, key: str) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        record = json.loads(str(archive["record"]))
        wave = archive["wave"].copy()
        saved_key = str(archive["key"])
    loop = SustainLoop(**record["loop"]) if record["loop"] is not None else None
    if (saved_key != key or wave.dtype != np.float64 or wave.ndim != 1 or not np.isfinite(wave).all()
            or len(wave) < 2 or (loop is None and record.get("one_shot") is not True)
            or (loop is not None and (
                not 0 < loop.start < loop.end == len(wave) or not 2 <= loop.crossfade <= loop.start
                or not np.isfinite(loop.match_error) or not 0 <= loop.match_error <= .25))):
        raise ValueError(f"Invalid sampler render cache: {path}")
    return {**record, "wave": wave, "loop_object": loop, "cache_hit": True}


def save_render(path: Path, key: str, record: dict) -> None:
    public = {k: v for k, v in record.items() if k not in ("wave", "loop_object", "cache_hit")}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, wave=record["wave"], key=key,
                     record=json.dumps(public, allow_nan=False))
        except Exception:
            handle.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def render_sample(name: str, pitch: int, velocity: int, key_zone: tuple[int, int],
                  velocity_zone: tuple[int, int], sources: list[dict], fitted: dict,
                  canonical: np.ndarray, metadata: dict, reference_power: float, mode: str, *,
                  predictor: Callable[[dict, np.ndarray], tuple[np.ndarray, np.ndarray]] = predict_tensor) -> dict:
    started = perf_counter()
    level = float(10 * np.log10(reference_power * (velocity / 127) ** 4))
    donor = min(sources, key=lambda s: (abs(s["candidate"].pitch - pitch),
                                       abs(s["loudness_db"] - level), -s["weight"]))
    source = retuned_source(donor, pitch, velocity, reference_power, accelerated=mode == "fast")
    retuned = perf_counter()
    model, ratio = source["model"], source["ratio"]
    horizon = (.35 if name == "Bass" else .05) / ratio
    time_axis = np.arange(float(model["times"][0]), float(model["times"][-1]) + horizon + .05, .005)
    queries = np.array([[level, pitch, t * ratio] for t in time_axis])
    normalized, variance = predictor(fitted, queries)
    curve = conditional_curve(model, normalized, canonical, source["frequency"], level, round(HOLD * RATE),
                              time_axis=time_axis, reference_until=float(model["times"][-1]),
                              future_horizon=horizon, preserve_unsupported=True)
    predicted = perf_counter()
    wave, diagnostics = texture_wave(source, seconds=HOLD, curve=curve,
                                     iterations=4 if mode == "fast" else 64, accelerated=mode == "fast")
    reconstructed = perf_counter()
    wave = endpoint_fade(wave, seconds=.002)
    loop = find_loop(wave, RATE, 3.5, HOLD - .15, minimum_seconds=2.5, crossfade_seconds=.12)
    baked = bake_loop(wave, loop)
    native = np.fft.rfftfreq(model["fft"], 1 / RATE)
    supported = native * 440 / source["frequency"] <= canonical[-1] + 1e-8
    warnings = []
    if not metadata["pitch_span"][0] <= pitch <= metadata["pitch_span"][1]:
        warnings.append("Pitch extrapolates beyond the recorded range.")
    if not metadata["loudness_span_db"][0] <= level <= metadata["loudness_span_db"][1]:
        warnings.append("Velocity/loudness extrapolates beyond the recorded range.")
    if not supported.all():
        warnings.append("Unmodeled upper-frequency bins retain the retuned donor texture, not invented observations.")
    record = {
        "pitch": pitch, "name": librosa.midi_to_note(pitch, unicode=False), "velocity": velocity,
        "key_zone": key_zone, "velocity_zone": velocity_zone, "wave": baked, "loop_object": loop,
        "loop": asdict(loop), "release_seconds": donor["release_seconds"],
        "carrier_note_id": donor["candidate"].id, "carrier_pitch": donor["candidate"].pitch,
        "fft": model["fft"], "hop": model["hop"], "boundary_seconds": source["boundary"],
        "frequency_hz": source["frequency"], "tuning_error_cents": float(1200 * np.log2(
            source["frequency"] / float(librosa.midi_to_hz(pitch)))),
        "target_loudness_db": level, "mean_latent_variance": float(variance.mean()),
        "unmodeled_bins": int((~supported).sum()), "modeled_bandwidth_hz": float(native[supported][-1]),
        "diagnostics": {"projection_error": diagnostics["target_magnitude_relative_error"]},
        "stage_seconds": {"retuning": retuned - started, "tensor_prediction": predicted - retuned,
                          "texture_and_projection": reconstructed - predicted,
                          "loop_search_and_bake": perf_counter() - reconstructed},
        "warnings": warnings, "cache_hit": False,
    }
    print(f'{name} {record["name"]} v{velocity}: {sum(record["stage_seconds"].values()):.2f}s, '
          f'loop error {loop.match_error:.4f}', flush=True)
    return record
