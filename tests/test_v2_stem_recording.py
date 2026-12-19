from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audio_to_midi.recording import (
    DuplexCapture, calibration_delay, calibration_probe, place_capture, recording_clicks,
)
from audio_to_midi.stem_import import aligned_audio, reference_frames, write_reference
from audio_to_midi.timebase import Grid


class StemPreparationTests(unittest.TestCase):
    def test_offsets_resampling_padding_and_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = root / "first.wav", root / "second.wav"
            sf.write(first, np.ones(8, dtype=np.float32) * .4, 8, subtype="FLOAT")
            sf.write(second, np.ones(8, dtype=np.float32) * .2, 4, subtype="FLOAT")
            sources = [(first, .25), (second, -.5)]
            self.assertEqual(reference_frames(sources, 8), 12)
            a = aligned_audio(first, 8, 12, .25)
            b = aligned_audio(second, 8, 12, -.5)
            np.testing.assert_array_equal(a[:2, 0], 0)
            np.testing.assert_allclose(a[2:10, 0], .4)
            np.testing.assert_array_equal(a[10:, 0], 0)
            self.assertEqual(b.shape, (12, 1))
            np.testing.assert_allclose(b[::2, 0], .2, atol=.001)
            pa, pb, ref = root / "a.wav", root / "b.wav", root / "reference.wav"
            sf.write(pa, a, 8, subtype="FLOAT")
            sf.write(pb, b, 8, subtype="FLOAT")
            write_reference([pa, pb], ref, 8, 12)
            data, rate = sf.read(ref)
            self.assertEqual(rate, 8)
            np.testing.assert_allclose(data, (a[:, 0] + b[:, 0]) / 2)

    def test_rejects_audio_shifted_entirely_outside_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.wav"
            sf.write(path, np.ones(8), 8)
            with self.assertRaisesRegex(ValueError, "outside"):
                aligned_audio(path, 8, 8, 2)
            with self.assertRaisesRegex(ValueError, "before"):
                reference_frames([(path, -2)], 8)


class RecordingTests(unittest.TestCase):
    def test_recording_clicks_follow_grid_after_an_offbeat_start(self):
        rate = 8000
        clicks = recording_clicks(Grid(), .13, 2 * rate, 4 * rate, rate)
        for expected in (0, .5, 1, 1.5, 2.37, 2.87, 3.37, 3.87):
            index = round(expected * rate)
            self.assertGreater(float(np.max(np.abs(clicks[index:index + 160]))), .05)
        self.assertEqual(float(np.max(np.abs(clicks[2 * rate:2 * rate + 160]))), 0)

    def test_meter_shows_green_yellow_and_red_zones(self):
        from PySide6.QtWidgets import QApplication
        from audio_to_midi.recording import LevelMeter

        app = QApplication.instance() or QApplication([])
        meter = LevelMeter()
        self.addCleanup(meter.deleteLater)
        meter.resize(300, 20)
        meter.set_level(1)
        meter.show()
        app.processEvents()
        image = meter.grab().toImage()
        green, yellow, red = [image.pixelColor(x, 10) for x in (100, 255, 285)]
        self.assertGreater(green.green(), green.red())
        self.assertGreater(yellow.red(), yellow.blue())
        self.assertGreater(yellow.green(), yellow.blue())
        self.assertGreater(red.red(), red.green())
        meter.close()

    def test_latency_calibration_finds_delay_and_rejects_bad_input(self):
        rate = 8000
        probe = calibration_probe(rate)
        rng = np.random.default_rng(42)
        for delay in (-.08, .125):
            with self.subTest(delay=delay):
                recorded = rng.normal(0, .002, 2 * rate + len(probe))
                start = rate + round(delay * rate)
                recorded[start:start + len(probe)] -= .4 * probe
                self.assertAlmostEqual(calibration_delay(recorded, probe, rate, rate), delay, places=4)
        with self.assertRaisesRegex(ValueError, "not detected"):
            calibration_delay(np.zeros(2 * rate + len(probe)), probe, rate, rate)
        clipped = np.zeros(2 * rate + len(probe))
        clipped[rate] = 1
        with self.assertRaisesRegex(ValueError, "clipping"):
            calibration_delay(clipped, probe, rate, rate)

    def test_capture_placement_count_in_latency_and_edges(self):
        raw = np.arange(10, dtype=np.float32)
        np.testing.assert_array_equal(place_capture(raw, 12, 5, 3, 2),
                                      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0])
        np.testing.assert_array_equal(place_capture(raw, 6, 0, 3, 1), [4, 5, 6, 7, 8, 9])
        np.testing.assert_array_equal(place_capture(raw, 6, 4, 1, 0), [0, 0, 0, 0, 1, 2])

    def test_duplex_output_and_capture_are_separate_and_errors_surface(self):
        class FakeStream:
            def __init__(self, **kwargs):
                self.callback = kwargs["callback"]
                self.closed = False
                self.stopped = False

            def start(self):
                pass

            def stop(self, ignore_errors=True):
                self.stopped = True

            def close(self):
                self.closed = True

        with patch("sounddevice.Stream", FakeStream):
            output = np.full((4, 2), .25, dtype=np.float32)
            capture = DuplexCapture(output, 8000, 1, 2)
            sent = np.zeros((4, 2), dtype=np.float32)
            capture._callback(np.full((4, 1), .75, dtype=np.float32), sent, 4, None, None)
            np.testing.assert_array_equal(sent, output)
            np.testing.assert_array_equal(capture.stop(), np.full(4, .75))
            self.assertTrue(capture.stream.closed)
            capture = DuplexCapture(output, 8000, 1, 2)
            capture._callback(np.zeros((4, 1)), sent, 4, None, "input overflow")
            with self.assertRaisesRegex(RuntimeError, "input overflow"):
                capture.stop()
            capture = DuplexCapture(output, 8000, 1, 2)
            capture._callback(np.full((4, 1), np.nan), sent, 4, None, None)
            with self.assertRaisesRegex(ValueError, "invalid samples"):
                capture.stop()

    def test_dialog_record_stop_adjust_and_audition(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QAction
        from audio_to_midi.recording import RecordStemDialog

        app = QApplication.instance() or QApplication([])

        class FakeStream:
            def __init__(self, **kwargs):
                self.callback = kwargs["callback"]
                self.active = False
                self.stopped = False
                self.closed = False

            def start(self):
                self.active = True

            def stop(self, ignore_errors=True):
                self.active = False
                self.stopped = True

            def close(self):
                self.closed = True

        devices = [{"name": "Test", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 2}]
        with tempfile.TemporaryDirectory() as folder, \
                patch("sounddevice.query_devices", return_value=devices), \
                patch("sounddevice.query_hostapis", return_value=[{"name": "Test host"}]), \
                patch("sounddevice.Stream", FakeStream), \
                patch("sounddevice.InputStream", FakeStream):
            path = Path(folder) / "backing.wav"
            sf.write(path, np.full(8000, .1, dtype=np.float32), 8000, subtype="FLOAT")
            metronome = QAction()
            metronome.setCheckable(True)
            dialog = RecordStemDialog(None, str(path), Grid(bpm=240), 0, metronome=metronome)
            self.addCleanup(dialog.deleteLater)
            self.assertFalse(dialog.click_checkbox.isChecked())
            without_click = dialog._record_output()
            self.assertFalse(np.any(without_click[:dialog.count_in]))
            dialog.click_checkbox.setChecked(True)
            self.assertTrue(metronome.isChecked())
            with_click = dialog._record_output()
            self.assertTrue(np.any(with_click[:dialog.count_in]))
            self.assertTrue(np.any(with_click[dialog.count_in:] != without_click[dialog.count_in:]))
            metronome.setChecked(False)
            self.assertFalse(dialog.click_checkbox.isChecked())
            dialog.show()
            app.processEvents()
            monitor = dialog.monitor
            self.assertIsNotNone(monitor)
            monitor._callback(np.full((32, 1), .25), 32, None, None)
            dialog._tick()
            self.assertGreater(dialog.meter.level, 0)
            self.assertIn("dBFS", dialog.level_text.text())
            dialog._start()
            self.assertTrue(monitor.stream.closed)
            self.assertIsNotNone(dialog.capture)
            capture = dialog.capture
            recorded = np.zeros((dialog.count_in + 800, 1), dtype=np.float32)
            recorded[dialog.count_in + 400, 0] = .5
            sent = np.zeros((len(recorded), 2), dtype=np.float32)
            capture._callback(recorded, sent, len(recorded), None, None)
            dialog._stop()
            self.assertEqual(np.argmax(dialog.audio()), 400)
            dialog.latency.setValue(25)
            self.assertEqual(np.argmax(dialog.audio()), 200)
            audition = SimpleNamespace(active=True)
            with patch("sounddevice.play") as play, patch("sounddevice.get_stream", return_value=audition), \
                    patch("sounddevice.stop"):
                dialog._listen()
                self.assertEqual(play.call_args.args[0].shape, (8000, 2))
                self.assertEqual(play.call_args.args[1], 8000)
                self.assertIsNone(dialog.monitor)
                self.assertTrue(dialog.stop_button.isEnabled())
                audition.active = False
                dialog._tick()
                self.assertIsNotNone(dialog.monitor)
                self.assertFalse(dialog.stop_button.isEnabled())
                audition.active = True
                dialog._listen()
                dialog._stop()
                self.assertIsNotNone(dialog.monitor)
                self.assertIn("Audition stopped", dialog.status.text())
            dialog.reject()
            metronome.setChecked(True)
            self.assertFalse(dialog.click_checkbox.isChecked())
            app.processEvents()

    def test_calibration_updates_latency_without_replacing_a_take(self):
        from PySide6.QtWidgets import QApplication, QMessageBox
        from audio_to_midi.recording import RecordStemDialog

        app = QApplication.instance() or QApplication([])

        class FakeStream:
            def __init__(self, **kwargs):
                self.active = False
                self.stopped = False

            def start(self):
                self.active = True

            def stop(self, ignore_errors=True):
                self.active = False
                self.stopped = True

            def close(self):
                pass

        devices = [{"name": "Test", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 2}]
        with tempfile.TemporaryDirectory() as folder, \
                patch("sounddevice.query_devices", return_value=devices), \
                patch("sounddevice.query_hostapis", return_value=[{"name": "Test host"}]), \
                patch("sounddevice.Stream", FakeStream), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            path = Path(folder) / "backing.wav"
            sf.write(path, np.zeros(8000), 8000)
            dialog = RecordStemDialog(None, str(path), Grid(), 0, 10)
            self.addCleanup(dialog.deleteLater)
            original = np.ones(100)
            dialog.raw = original
            dialog._calibrate()
            capture = dialog.capture
            self.assertIsNotNone(capture)
            delayed = np.zeros((len(capture.output), 1), dtype=np.float32)
            lag = 640
            delayed[lag:, 0] = capture.output[:-lag, 0] * .5
            sent = np.zeros_like(capture.output)
            capture._callback(delayed, sent, len(sent), None, None)
            capture.stream.active = False
            dialog._tick()
            self.assertAlmostEqual(dialog.latency.value(), 80.0, places=1)
            self.assertIs(dialog.raw, original)
            self.assertIn("Latency calibrated", dialog.status.text())
            dialog._calibrate()
            capture = dialog.capture
            capture._callback(np.zeros((len(capture.output), 1), dtype=np.float32),
                              np.zeros_like(capture.output), len(capture.output), None, None)
            capture.stream.active = False
            with patch.object(QMessageBox, "warning") as warning:
                dialog._tick()
            warning.assert_called_once()
            self.assertAlmostEqual(dialog.latency.value(), 80.0, places=1)
            self.assertIs(dialog.raw, original)
            self.assertIn("Calibration failed", dialog.status.text())
            dialog.reject()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
