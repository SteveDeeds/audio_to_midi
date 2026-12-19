import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from audio_to_midi.preview import (
    PLAYBACK_SPEEDS, balance_gains, click_track, midi_schedule, midi_volume, mix, render_notes,
    stretch_audio, tapping_calibration, tapping_offset,
)


class PlaybackSpeedTests(unittest.TestCase):
    def test_all_speeds_preserve_pitch_and_change_duration(self):
        rate = 8000
        audio = np.sin(2 * np.pi * 440 * np.arange(rate) / rate).astype(np.float32)
        for speed in PLAYBACK_SPEEDS:
            with self.subTest(speed=speed):
                slowed = stretch_audio(audio, speed)
                self.assertEqual(len(slowed), round(len(audio) / speed))
                self.assertEqual(slowed.dtype, np.float32)
                middle = slowed[len(slowed) // 4:3 * len(slowed) // 4]
                spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
                frequency = np.argmax(spectrum) * rate / len(middle)
                self.assertAlmostEqual(frequency, 440, delta=2)

    def test_normal_speed_and_empty_audio_are_unchanged(self):
        audio = np.array([0.1, -0.2], dtype=np.float32)
        self.assertIs(stretch_audio(audio, 1.0), audio)
        empty = np.empty(0, dtype=np.float32)
        self.assertIs(stretch_audio(empty, 0.5), empty)

    def test_unsupported_speeds_are_rejected(self):
        for speed in (0, -1, 0.8, float("nan"), float("inf")):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                stretch_audio(np.zeros(8000, dtype=np.float32), speed)


class ScrubPreviewTests(unittest.TestCase):
    def test_scrub_fades_edges_without_shortening_or_mutating_source(self):
        from audio_to_midi.preview import scrub_audio

        audio = np.full(640, .5, dtype=np.float32)
        stereo = scrub_audio(audio, 8000)
        self.assertEqual(stereo.shape, (640, 2))
        self.assertEqual(stereo.dtype, np.int16)
        self.assertEqual(int(stereo[0, 0]), 0)
        self.assertEqual(int(stereo[-1, 0]), 0)
        self.assertGreater(stereo[12, 0], 0)
        self.assertGreater(stereo[32, 0], stereo[12, 0])
        np.testing.assert_array_equal(audio, np.full(640, .5, dtype=np.float32))
        np.testing.assert_array_equal(stereo[:, 0], stereo[:, 1])

    def test_scrub_queues_latest_window_on_same_channel_without_stopping(self):
        from audio_to_midi.preview import Preview

        player = Preview()
        first, second, third = Mock(), Mock(), Mock()
        channel = first.play.return_value
        with patch.object(player, "stop") as stop, \
                patch.object(player, "_sound", side_effect=[first, second, third]):
            for _ in range(3):
                player.play_scrub(np.zeros((640, 2), dtype=np.int16), 8000)
        stop.assert_called_once()
        first.play.assert_called_once()
        second.play.assert_not_called()
        third.play.assert_not_called()
        self.assertEqual(channel.queue.call_args_list, [call(second), call(third)])

    def test_scrub_reports_unavailable_audio_channel(self):
        from audio_to_midi.preview import Preview

        player = Preview()
        sound = Mock()
        sound.play.return_value = None
        with patch.object(player, "stop"), patch.object(player, "_sound", return_value=sound):
            with self.assertRaisesRegex(RuntimeError, "channel"):
                player.play_scrub(np.zeros((640, 2), dtype=np.int16), 8000)


class TappingCalibrationTests(unittest.TestCase):
    def test_audio_is_100_bpm_four_four_with_one_count_in_bar(self):
        rate = 8000
        audio, downbeats = tapping_calibration(rate)
        np.testing.assert_allclose(downbeats, 3.4 + np.arange(8) * 2.4)
        self.assertEqual(audio.shape, (round(22.6 * rate), 2))
        self.assertEqual(audio.dtype, np.int16)
        self.assertEqual(np.abs(audio[:rate]).max(), 0)
        for beat in range(36):
            sample = round((1 + beat * 0.6) * rate)
            self.assertGreater(np.abs(audio[sample:sample + 160]).max(), 1000)
        tick = audio[rate:rate + 160, 0].astype(float)
        tock = audio[12800:12960, 0].astype(float)
        self.assertGreater(np.max(np.abs(tick)), np.max(np.abs(tock)))
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(tick))) * rate / 160, 1600)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(tock))) * rate / 160, 1000)

    def test_measures_large_lag_once_per_bar_and_ignores_outlier_and_count_in(self):
        _, downbeats = tapping_calibration(8000)
        taps = list(downbeats + .32 + np.array([.005, -.005, 0, .01, -.01, 0, 0, .15]))
        taps += [1.32, downbeats[0] + .34]
        offset, spread, count = tapping_offset(taps, downbeats)
        self.assertAlmostEqual(offset, .32)
        self.assertLess(spread, .01)
        self.assertEqual(count, 7)

    def test_supports_early_taps_and_zero_offset(self):
        _, downbeats = tapping_calibration(8000)
        for offset in (-.08, 0):
            self.assertAlmostEqual(tapping_offset(downbeats + offset, downbeats)[0], offset)

    def test_rejects_insufficient_offbeat_nonfinite_and_inconsistent_taps(self):
        _, downbeats = tapping_calibration(8000)
        for taps in (downbeats[:5], downbeats + .6, [float("nan")],
                     downbeats + np.array([-.3, .3] * 4)):
            with self.subTest(taps=taps), self.assertRaises(ValueError):
                tapping_offset(taps, downbeats)


class RenderTests(unittest.TestCase):
    def test_note_starts_at_its_offset_from_segment_start(self):
        sr = 8000
        out = render_notes([(10.5, 11.0, 69, 100)], 10.0, sr * 2, sr)
        self.assertEqual(np.abs(out[:4000]).max(), 0)
        self.assertGreater(np.abs(out[4000:4040]).max(), 0)
        self.assertEqual(np.abs(out[8000:]).max(), 0)
        spectrum = np.abs(np.fft.rfft(out[4100:4300] * np.hanning(200), 8000))
        self.assertAlmostEqual(np.argmax(spectrum), 440, delta=3)

    def test_notes_outside_segment_are_clipped(self):
        out = render_notes([(9.0, 10.25, 60, 100), (12.0, 13.0, 60, 100)], 10.0, 8000, 8000)
        self.assertGreater(np.abs(out[:2000]).max(), 0)
        self.assertEqual(np.abs(out[2000:]).max(), 0)

    def test_drums_are_short_hits(self):
        out = render_notes([(0.0, 1.0, 38, 127)], 0.0, 8000, 8000, drums=True)
        self.assertGreater(np.abs(out[:100]).max(), 0)
        self.assertEqual(np.abs(out[1000:]).max(), 0)

    def test_click_track_positions(self):
        out = click_track([0.0, 0.5], 8000, 8000)
        self.assertGreater(np.abs(out[4000:4040]).max(), 0.1)
        self.assertEqual(np.abs(out[200:4000]).max(), 0)


class MixTests(unittest.TestCase):
    def test_stem_right_notes_left_without_clipping(self):
        audio = np.zeros(1000, dtype=np.float32)
        audio[:500] = 1.0
        notes = np.zeros(1000, dtype=np.float32)
        notes[500:] = 2.0
        stereo = mix(audio, notes)
        self.assertEqual((stereo.dtype, stereo.shape), (np.int16, (1000, 2)))
        self.assertGreater(stereo[0, 1], stereo[0, 0])
        self.assertGreater(stereo[600, 0], stereo[600, 1])
        self.assertLessEqual(np.abs(stereo.astype(int)).max(), 32767)

    def test_stem_alone_is_centered(self):
        stereo = mix(np.sin(np.linspace(0, 10, 100)))
        np.testing.assert_array_equal(stereo[:, 0], stereo[:, 1])

    def test_balance_gains_fade_in_decibels_with_both_full_at_center(self):
        self.assertEqual(balance_gains(-100), (1.0, 0.0))
        self.assertEqual(balance_gains(0), (1.0, 1.0))
        self.assertEqual(balance_gains(100), (0.0, 1.0))
        self.assertAlmostEqual(balance_gains(50)[0], 0.1)  # -20 dB half way
        self.assertAlmostEqual(balance_gains(-25)[1], 10 ** (-10 / 20))
        self.assertAlmostEqual(balance_gains(99)[0], 10 ** (-39.6 / 20))
        self.assertEqual(balance_gains(-250), (1.0, 0.0))
        self.assertEqual((midi_volume(1.0), midi_volume(0.1), midi_volume(0.0)), (127, 40, 0))

    def test_mix_gains_silence_either_source(self):
        audio = np.full(100, 0.5, dtype=np.float32)
        notes = np.full(100, 0.5, dtype=np.float32)
        audio_only = mix(audio, notes, 1.0, 0.0)
        synth_only = mix(audio, notes, 0.0, 1.0)
        np.testing.assert_array_equal(audio_only, mix(audio, np.zeros(100), 1.0, 1.0))
        np.testing.assert_array_equal(synth_only, mix(np.zeros(100), notes, 1.0, 1.0))
        self.assertGreater(audio_only[0, 1], audio_only[0, 0])
        self.assertGreater(synth_only[0, 0], synth_only[0, 1])
        quieter = mix(audio, notes, 0.5, 1.0)
        self.assertLess(quieter[0, 1], mix(audio, notes)[0, 1])


class ScheduleTests(unittest.TestCase):
    def test_loop_audio_repeats_a_rotated_buffer_without_rerendering(self):
        from audio_to_midi.preview import Preview

        player, sound = Preview(), Mock()
        stereo = np.arange(16, dtype=np.int16).reshape(8, 2)
        with patch.object(player, "stop"), patch.object(player, "_sound", return_value=sound) as make_sound:
            player.play_loop(stereo, 8, start_frame=3)
            actual, rate = make_sound.call_args.args
            np.testing.assert_array_equal(actual, np.concatenate((stereo[3:], stereo[:3])))
            self.assertEqual(rate, 8)
            sound.play.assert_called_once_with(loops=-1)
            sound.play.return_value = None
            with self.assertRaisesRegex(RuntimeError, "channel"):
                player.play_loop(stereo, 8)

    def test_loop_midi_schedule_keeps_latency_once_and_releases_before_retrigger(self):
        from itertools import islice
        from audio_to_midi.preview import loop_schedule, rotate_loop_notes

        rows = rotate_loop_notes([(0.1, .9, 60, 90)], .5, 1)
        np.testing.assert_allclose([row[:2] for row in rows], [(0, .4), (.6, 1)])
        for latency in (.1, -.1, 1.5):
            with self.subTest(latency=latency):
                events = list(islice(loop_schedule(rows, latency, 1), 22))
                times = [event[0] for event in events]
                self.assertEqual(times, sorted(times))
                audio = [event[0] for event in events if event[1] == "audio"]
                self.assertEqual(audio, [max(0, latency)])
                attacks = [t for t, kind, _, _ in events if kind == "on"]
                self.assertAlmostEqual(attacks[2] - attacks[0], 1)
                edge = max(0, -latency) + 1
                kinds = [kind for t, kind, _, _ in events if abs(t - edge) < 1e-9]
                self.assertLess(kinds.index("off"), kinds.index("on"))

    def test_loop_midi_cancellation_releases_held_notes_and_stops_scheduling(self):
        import threading
        from audio_to_midi.preview import Preview

        stopped, port, sound = threading.Event(), Mock(), Mock()
        port.note_on.side_effect = lambda *args: stopped.set()
        with patch("audio_to_midi.preview.time.perf_counter", return_value=100):
            Preview._run(port, sound, [(0, .5, 60, 90)], 2, 0, stopped, 127, 1)
        sound.play.assert_called_once_with(loops=-1)
        port.note_on.assert_called_once_with(60, 90, 2)
        port.note_off.assert_called_once_with(60, 0, 2)

    def test_loop_without_midi_notes_still_schedules_audio_and_boundaries(self):
        from itertools import islice
        from audio_to_midi.preview import loop_schedule

        self.assertEqual(list(islice(loop_schedule([], .1, 1), 3)),
                         [(.1, "audio", 0, 0), (1., "boundary", 0, 0), (2., "boundary", 0, 0)])

    def test_positive_latency_sends_midi_early_relative_to_audio(self):
        events = midi_schedule([(0.0, 0.5, 60, 90), (1.0, 1.5, 62, 90)], 0.1)
        times = {(kind, pitch): when for when, kind, pitch, _ in events}
        self.assertAlmostEqual(times[("audio", 0)], 0.1)
        self.assertAlmostEqual(times[("on", 60)], 0.0)
        self.assertAlmostEqual(times[("on", 62)] - times[("audio", 0)], 1.0 - 0.1)

    def test_negative_latency_delays_midi(self):
        events = midi_schedule([(0.0, 0.5, 60, 90)], -0.05)
        self.assertEqual(events[0][:2], (0.0, "audio"))
        self.assertAlmostEqual(events[1][0], 0.05)

    def test_zero_latency_note_on_follows_audio_start(self):
        kinds = [kind for _, kind, _, _ in midi_schedule([(0.0, 0.5, 60, 90)], 0.0)]
        self.assertEqual(kinds, ["audio", "on", "off"])


if __name__ == "__main__":
    unittest.main()
