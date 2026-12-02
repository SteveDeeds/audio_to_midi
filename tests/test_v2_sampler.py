from dataclasses import asdict
import io
from pathlib import Path
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import librosa
import numpy as np
import soundfile as sf
from audio_to_midi.sampler.audio import (
    RATE, SustainLoop, bake_loop, endpoint_fade, find_loop, measure_release,
    refine_attack, render_note, sampler_wav,
)
from audio_to_midi.sampler.presets import (
    ROOTS, VELOCITIES, cached_render, calibrate_roots, render_key, save_render,
    write_preset, zones,
)


class SamplerTests(unittest.TestCase):
    def test_texture_preserves_attack_and_projection_matches_reference_with_zero_bins(self):
        from audio_to_midi.sampler.audio import Candidate
        from audio_to_midi.sampler.fast import extend_texture
        from audio_to_midi.sampler.spectral import analyze_bins, reconstruct_bins
        from audio_to_midi.sampler.trajectories import texture_wave
        wave = self.source().astype(float)
        model = analyze_bins(wave, RATE, .45, fft=1024, hop=32, clean_start=.15, accelerated=True)
        candidate = Candidate("tone", 33, "authored", 0., .45, 0., .5, .9, .1, 1.)
        source = {"wave": wave, "model": model, "candidate": candidate,
                  "boundary": .15, "clean_end": .45}
        result, _ = texture_wave(source, seconds=.8, iterations=4)
        np.testing.assert_array_equal(result[:round(.15 * RATE)], wave[:round(.15 * RATE)])
        with self.assertRaisesRegex(ValueError, "center curve"):
            texture_wave(source, seconds=.8, curve=np.zeros((1, 2)))
        samples = round(.8 * RATE)
        spectrum, settings = extend_texture(model, samples, 33, None)
        spectrum[:, settings["anchor_frame"] + 20:settings["anchor_frame"] + 40] = 0
        options = {"fft": 1024, "hop": 32, "iterations": 3}
        reference, _ = reconstruct_bins(spectrum, samples, settings["anchor_frame"], **options)
        fast, _ = reconstruct_bins(spectrum, samples, settings["anchor_frame"], **options, accelerated=True)
        np.testing.assert_allclose(fast, reference, atol=1e-12, rtol=1e-11)

    def test_wav_loop_metadata_matches_preset_inclusive_end_and_decoded_audio(self):
        loop = find_loop(self.source(), RATE, .15, .8)
        wave = bake_loop(self.source(), loop)
        wav = sampler_wav(wave, RATE, 33, loop)
        self.assertEqual(struct.unpack_from("<I", wav, 4)[0], len(wav) - 8)
        offset = 12
        while wav[offset:offset + 4] != b"smpl":
            length = struct.unpack_from("<I", wav, offset + 4)[0]
            offset += 8 + length + length % 2
        header = struct.unpack_from("<9I", wav, offset + 8)
        markers = struct.unpack_from("<6I", wav, offset + 44)
        decoded, rate = sf.read(io.BytesIO(wav))
        self.assertEqual(rate, RATE)
        np.testing.assert_allclose(decoded, wave, atol=2e-7)
        with tempfile.TemporaryDirectory() as folder:
            preset = Path(folder) / "Bass.dspreset"
            write_preset(preset, [{
                "name": "A1", "pitch": 33, "velocity": 80, "file": "Samples/A1.wav",
                "key_zone": (30, 36), "velocity_zone": (1, 127),
                "release_seconds": .2, "loop": asdict(loop),
            }], crossfade=True)
            for sample in ET.parse(preset).findall(".//sample"):
                self.assertEqual(int(sample.get("rootNote")), header[3])
                self.assertEqual(int(sample.get("loopStart")), markers[2])
                self.assertEqual(int(sample.get("loopEnd")), markers[3])

    def test_fast_centered_hann_transforms_match_librosa_at_adaptive_sizes(self):
        from audio_to_midi.sampler.fast import istft, stft
        rng = np.random.default_rng(2)
        for fft, samples in ((160, 1501), (1024, 5701), (8192, 18000)):
            hop = fft // 32
            wave = rng.normal(0, .1, samples)
            expected = librosa.stft(wave, n_fft=fft, hop_length=hop)
            actual = stft(wave, fft, hop)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(istft(actual, samples, fft, hop),
                                      librosa.istft(expected, hop_length=hop, length=samples),
                                      atol=1e-12, rtol=1e-12)


    def test_batched_loop_search_matches_exhaustive_scalar_metric(self):
        rate = 1000
        time = np.arange(2400) / rate
        wave = .15 * np.sin(2 * np.pi * 47.3 * time) + np.random.default_rng(5).normal(0, .005, len(time))
        left, right, fade, minimum = .3, 2.3, 80, 600
        crossings = np.flatnonzero((wave[:-1] <= 0) & (wave[1:] > 0)) + 1
        crossings = crossings[(crossings >= round(left * rate) + fade) & (crossings <= round(right * rate))]
        expected = None
        for start in crossings:
            before = wave[start - fade:start]
            for end in crossings[crossings - start >= minimum]:
                after = wave[end - fade:end]
                error = np.mean((before - after) ** 2) / (np.mean(before ** 2) + np.mean(after ** 2))
                if expected is None or error < expected.match_error:
                    expected = SustainLoop(int(start), int(end), fade, float(error))
        actual = find_loop(wave, rate, left, right, minimum_seconds=.6, crossfade_seconds=.08)
        self.assertEqual((actual.start, actual.end), (expected.start, expected.end))
        self.assertAlmostEqual(actual.match_error, expected.match_error, places=13)


    def test_root_rms_calibration_preserves_dynamics_and_reports_peak_protection(self):
        time = np.arange(round(6.2 * RATE)) / RATE
        records = []
        for pitch, amplitude in ((28, .08), (40, .008)):
            for velocity in VELOCITIES:
                wave = amplitude * (velocity / 120) ** 2 * np.sin(2 * np.pi * 41.2 * time)
                if pitch == 40:
                    wave[20] = .5 * (velocity / 120) ** 2
                records.append({"pitch": pitch, "velocity": velocity, "wave": wave})
        originals = [r["wave"].copy() for r in records]
        calibration = calibrate_roots(records)
        self.assertAlmostEqual(calibration[0]["achieved_rms_dbfs"], -18.)
        self.assertFalse(calibration[0]["peak_limited"])
        self.assertTrue(calibration[1]["peak_limited"])
        self.assertAlmostEqual(calibration[1]["peak_dbfs"], -1.)
        self.assertLess(calibration[1]["achieved_rms_dbfs"], -18.)
        previous_gain = records[0]["gain"]
        louder = calibrate_roots(records, target_dbfs=-12.)
        self.assertAlmostEqual(louder[0]["achieved_rms_dbfs"], -12.)
        self.assertAlmostEqual(20 * np.log10(records[0]["gain"] / previous_gain), 6.)
        self.assertTrue(louder[1]["peak_limited"])
        self.assertAlmostEqual(louder[1]["peak_dbfs"], -1.)
        for pitch in (28, 40):
            layers = [r for r in records if r["pitch"] == pitch]
            self.assertEqual(len({r["gain"] for r in layers}), 1)
            self.assertLessEqual(max(np.abs(r["wave"] * r["gain"]).max() for r in layers),
                                 10 ** (-1 / 20) + 1e-15)
        for record, original in zip(records, originals):
            np.testing.assert_array_equal(record["wave"], original)
        with self.assertRaisesRegex(ValueError, "silent"):
            calibrate_roots([{"pitch": 28, "velocity": 120, "wave": np.zeros_like(time)}])


    def test_raw_render_cache_resumes_without_baking_calibration_and_rejects_wrong_key(self):
        wave = .02 * np.sin(np.arange(round(6.2 * RATE)) * .02)
        loop = SustainLoop(90000, len(wave), 2880, .1)
        record = {"pitch": 28, "velocity": 120, "wave": wave, "loop": asdict(loop), "loop_object": loop}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            save_render(path, "expected-key", record)
            cached = cached_render(path, "expected-key")
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(cached["loop_object"], loop)
            np.testing.assert_array_equal(cached["wave"], wave)
            calibrate_roots([cached], target_dbfs=-20)
            again = cached_render(path, "expected-key")
            self.assertNotIn("gain", again)
            np.testing.assert_array_equal(again["wave"], wave)
            with self.assertRaisesRegex(ValueError, "Invalid sampler render cache"):
                cached_render(path, "different-key")
        original = render_key("Bass", 28, 120, {"model": "a"}, "fast")
        self.assertNotEqual(original, render_key("Bass", 28, 120, {"model": "b"}, "fast"))
        self.assertNotEqual(original, render_key("Bass", 28, 120, {"model": "a"}, "reference"))


    def test_preset_mapping_covers_each_key_velocity_exactly_once(self):
        roots = ROOTS["Bass"]
        key_zones = zones(roots, 12, 59)
        velocity_zones = zones(VELOCITIES, 1, 127)
        records = [{"pitch": pitch, "name": f"E{i}", "velocity": velocity,
                    "key_zone": key_zone, "velocity_zone": velocity_zone,
                    "release_seconds": .15, "loop": {"start": 90000, "end": 175000},
                    "file": f"Samples/Bass/p{pitch}-v{velocity}.wav"}
                   for i, (pitch, key_zone) in enumerate(zip(roots, key_zones))
                   for velocity, velocity_zone in zip(VELOCITIES, velocity_zones)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Bass.dspreset"
            write_preset(path, records)
            preset = ET.parse(path)
            samples = preset.findall("./groups/group/sample")
            for pitch in range(12, 60):
                for velocity in range(1, 128):
                    active = [s for s in samples if int(s.get("loNote")) <= pitch <= int(s.get("hiNote"))
                              and int(s.get("loVel")) <= velocity <= int(s.get("hiVel"))]
                    self.assertEqual(len(active), 1)
            for group in preset.findall("./groups/group"):
                self.assertEqual(group.get("ampVelTrack"), "0")
                self.assertEqual(group.get("attack"), "0")
                sample = group.find("sample")
                self.assertEqual(int(sample.get("loopEnd")), 174999)
                self.assertEqual(sample.get("loopCrossfade"), "0")
        with self.assertRaises(ValueError):
            zones((40, 40), 12, 59)


    def test_preset_boundary_fade_leaves_attack_after_two_ms_untouched(self):
        wave = np.full(round(.1 * RATE), .2)
        faded = endpoint_fade(wave, seconds=.002)
        self.assertEqual(faded[0], 0)
        np.testing.assert_array_equal(faded[round(.002 * RATE):-round(.002 * RATE)],
                                      wave[round(.002 * RATE):-round(.002 * RATE)])


    def test_attack_finds_audio_edge_instead_of_quantized_midi_time(self):
        time = np.arange(RATE) / RATE
        envelope = np.clip((time - .43) / .015, 0, 1) * np.exp(-np.maximum(time - .45, 0) * 2)
        audio = np.sin(2 * np.pi * 55 * time) * envelope
        attack, strength = refine_attack(audio, RATE, .50, .38, .62)
        self.assertLess(abs(attack - .43), .025)
        self.assertGreater(strength, 1)
        attack, strength = refine_attack(np.zeros(RATE), RATE, .5, .38, .62)
        self.assertEqual((attack, strength), (.5, 0.0))

    def source(self):
        time = np.arange(RATE) / RATE
        return (.3 * np.sin(2 * np.pi * 55 * time)
                + .08 * np.sin(2 * np.pi * 110 * time)).astype(np.float32)


    def test_baked_loop_preserves_attack_and_has_source_continuity_at_wrap(self):
        source = self.source()
        before = source.copy()
        loop = find_loop(source, RATE, .15, .8)
        baked = bake_loop(source, loop)
        np.testing.assert_array_equal(source, before)
        np.testing.assert_array_equal(baked[:loop.end - loop.crossfade], source[:loop.end - loop.crossfade])
        self.assertAlmostEqual(float(baked[-1]), float(source[loop.start - 1]), places=6)
        self.assertLess(loop.match_error, .01)
        self.assertGreaterEqual(loop.end - loop.start, round(.12 * RATE))
        self.assertLessEqual(loop.end, round(.8 * RATE))
        held = render_note(baked, loop, RATE, 3, .2)
        np.testing.assert_array_equal(held[loop.end:loop.end + 100], baked[loop.start:loop.start + 100])
        np.testing.assert_array_equal(held[:loop.end], baked)
        self.assertEqual(len(held), round(3.2 * RATE))
        self.assertEqual(float(held[-1]), 0)
        spectrum = np.abs(np.fft.rfft(held[RATE:2 * RATE]))
        self.assertLess(abs(np.argmax(spectrum) - 55), 2)


    def test_release_estimate_tracks_exponential_source_decay_above_noise(self):
        time = np.arange(round(1.2 * RATE)) / RATE
        tau = .035
        source = .3 * np.sin(2 * np.pi * 110 * time) * np.exp(-np.maximum(time - .7, 0) / tau)
        source += np.random.default_rng(3).normal(0, .0007, len(time))
        measurement = measure_release(source, RATE, .7, 1.05)
        expected = np.log(1000) * tau
        self.assertAlmostEqual(measurement["seconds_to_minus_60_db"], expected, delta=.025)
        self.assertGreater(measurement["r_squared"], .95)
        self.assertGreater(measurement["observed_drop_db"], 16)
        loop = find_loop(self.source(), RATE, .15, .8)
        baked = bake_loop(self.source(), loop)
        short = render_note(baked, loop, RATE, .18, expected)
        held = render_note(baked, loop, RATE, 3, expected)
        np.testing.assert_array_equal(short[:round(.18 * RATE)], held[:round(.18 * RATE)])
        off = round(.18 * RATE)
        self.assertLess(np.max(np.abs(short[off + round(expected * .8 * RATE):])), .002)


    def test_bad_loop_and_unmeasurable_release_fail_explicitly(self):
        source = self.source()
        with self.assertRaises(ValueError):
            find_loop(source, RATE, .15, .2)
        with self.assertRaises(ValueError):
            find_loop(np.zeros(RATE), RATE, .15, .8)
        with self.assertRaises(ValueError):
            bake_loop(source, SustainLoop(0, 20, 30, 0))
        with self.assertRaises(ValueError):
            measure_release(source, RATE, .5, .8)
        with self.assertRaises(ValueError):
            measure_release(source, RATE, .5, .55)
        with self.assertRaises(ValueError):
            render_note(source, SustainLoop(10, 100, 5, 0), RATE, .1, 0)
