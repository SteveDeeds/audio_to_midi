"""Full-duplex backing playback and input-only recording."""

from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy.signal import chirp, fftconvolve
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from audio_to_midi.notation import beat_length
from audio_to_midi.preview import click_track, mix
from audio_to_midi.timebase import Grid


def calibration_probe(rate: int) -> np.ndarray:
    length = max(1, round(.3 * rate))
    times = np.arange(length) / rate
    return (0.15 * chirp(times, 250, length / rate, min(3000, rate * .4))
            * np.hanning(length)).astype(np.float32)


def calibration_delay(recorded: np.ndarray, probe: np.ndarray, rate: int, probe_start: int) -> float:
    """Measure the duplex round trip from a known sweep, or reject an unreliable signal."""
    data = np.asarray(recorded, dtype=np.float64)
    if len(data) < len(probe) or not np.isfinite(data).all() or np.max(np.abs(data)) >= .999:
        raise ValueError("Calibration input is missing, invalid, or clipping. Check levels and retry.")
    energy = float(np.dot(probe, probe))
    if energy <= 0:
        raise ValueError("The calibration signal is empty.")
    correlation = fftconvolve(data, probe[::-1], mode="valid")
    squares = np.concatenate(([0.0], np.cumsum(data * data)))
    window_energy = np.maximum(0, squares[len(probe):] - squares[:-len(probe)])
    denominator = np.sqrt(window_energy * energy)
    scores = np.divide(np.abs(correlation), denominator, out=np.zeros_like(correlation),
                       where=denominator > 1e-9)
    first = max(0, probe_start - rate)
    last = min(len(scores), probe_start + rate + 1)
    if last <= first:
        raise ValueError("Calibration ended too early. Retry the test.")
    index = first + int(np.argmax(scores[first:last]))
    if scores[index] < .35:
        raise ValueError("Calibration signal not detected clearly. Check the connection and levels, then retry.")
    return (index - probe_start) / rate


def recording_clicks(grid: Grid, start: float, count_in: int, frames: int, rate: int) -> np.ndarray:
    """One bar of count-in followed by clicks aligned to the project grid."""
    beat = grid.seconds_to_beat(start)
    unit = beat_length(grid)
    begin = grid.beat_to_seconds(beat - grid.bar_beats)
    strong, weak = [], []
    for index in range(grid.numerator):
        when = grid.beat_to_seconds(beat - grid.bar_beats + index * unit) - begin
        (strong if index == 0 else weak).append(when)
    steps = beat / unit
    next_beat = -((-steps.numerator) // steps.denominator) * unit
    end = start + (frames - count_in) / rate
    while grid.beat_to_seconds(next_beat) < end:
        when = grid.beat_to_seconds(next_beat)
        if when >= start:
            (strong if next_beat % grid.bar_beats == 0 else weak).append(count_in / rate + when - start)
        next_beat += unit
    return (click_track(strong, frames, rate, 1600, .5)
            + click_track(weak, frames, rate, 1000, .5))


class LevelMeter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.level = 0.0
        self.setMinimumSize(160, 16)
        self.setAccessibleName("Input level")

    def set_level(self, peak: float):
        db = 20 * np.log10(max(peak, 1e-6))
        self.level = max(0.0, min(1.0, (db + 60) / 60))
        self.update()
        return db

    def paintEvent(self, event):
        painter = QPainter(self)
        width, height = self.width(), self.height()
        zones = ((0.0, .8, "#207030", "#36d65a"),
                 (.8, .9, "#74651d", "#f0d034"),
                 (.9, 1.0, "#732c2c", "#ef4545"))
        for start, end, dim, bright in zones:
            left, right = round(start * width), round(end * width)
            painter.fillRect(left, 0, right - left, height, QColor(dim))
            lit = max(0, min(right, round(self.level * width)) - left)
            if lit:
                painter.fillRect(left, 0, lit, height, QColor(bright))
        painter.end()


class InputLevelMonitor:
    def __init__(self, rate: int, device: int):
        import sounddevice as sd

        self.pending_peak = 0.0
        self.error = ""
        self.stream = sd.InputStream(samplerate=rate, device=device, channels=1,
                                     dtype="float32", callback=self._callback)

    def _callback(self, indata, _frames, _time, status):
        if status:
            self.error = str(status)
        peak = float(np.max(np.abs(indata)))
        if not np.isfinite(peak):
            self.error = "The audio device returned invalid samples."
        else:
            self.pending_peak = max(self.pending_peak, peak)

    def read_peak(self) -> float:
        peak, self.pending_peak = self.pending_peak, 0.0
        return peak

    def start(self):
        self.stream.start()

    def close(self):
        try:
            if not self.stream.stopped:
                self.stream.stop(ignore_errors=False)
        finally:
            self.stream.close()


def place_capture(captured: np.ndarray, frames: int, start: int, count_in: int,
                  latency_frames: int) -> np.ndarray:
    """Place a duplex input buffer on the backing timeline; positive latency moves it earlier."""
    result = np.zeros(frames, dtype=np.float32)
    target = start - count_in - latency_frames
    source_start, target_start = max(0, -target), max(0, target)
    count = min(len(captured) - source_start, frames - target_start)
    if count > 0:
        result[target_start:target_start + count] = captured[source_start:source_start + count]
    return result


class DuplexCapture:
    def __init__(self, output: np.ndarray, rate: int, input_device: int, output_device: int):
        import sounddevice as sd

        self.output = output
        self.position = 0
        self.blocks: list[np.ndarray] = []
        self.errors: list[str] = []
        self.peak = 0.0
        self.pending_peak = 0.0
        self._sd = sd
        self.stream = sd.Stream(
            samplerate=rate, device=(input_device, output_device),
            channels=(1, 2), dtype="float32", callback=self._callback,
        )

    def _callback(self, indata, outdata, frames, _time, status):
        if status:
            self.errors.append(str(status))
        self.blocks.append(indata[:, 0].copy())
        peak = float(np.max(np.abs(indata)))
        self.peak = max(self.peak, peak)
        self.pending_peak = max(self.pending_peak, peak)
        outdata.fill(0)
        count = min(frames, len(self.output) - self.position)
        if count > 0:
            outdata[:count] = self.output[self.position:self.position + count]
            self.position += count
        if count < frames:
            raise self._sd.CallbackStop

    def start(self):
        self.stream.start()

    def read_peak(self) -> float:
        peak, self.pending_peak = self.pending_peak, 0.0
        return peak

    def stop(self) -> np.ndarray:
        try:
            if not self.stream.stopped:
                self.stream.stop(ignore_errors=False)
        finally:
            self.stream.close()
        if self.errors:
            raise RuntimeError("Audio device reported dropped or late buffers: " + "; ".join(self.errors))
        if not self.blocks:
            raise ValueError("No audio was recorded.")
        recorded = np.concatenate(self.blocks)
        if not np.isfinite(recorded).all():
            raise ValueError("The audio device returned invalid samples.")
        return recorded


class RecordStemDialog(QDialog):
    """Record a take, audition it with the backing, and adjust round-trip latency."""

    def __init__(self, parent, backing_path: str, grid: Grid, start_seconds: float,
                 latency_ms: float = 0, metronome: QAction | None = None):
        super().__init__(parent)
        import sounddevice as sd

        self.setWindowTitle("Record stem")
        self.resize(650, 380)
        self.backing, self.rate = sf.read(backing_path, dtype="float32", always_2d=True)
        if not len(self.backing):
            raise ValueError("The backing track is empty.")
        self.start_frame = min(len(self.backing), max(0, round(start_seconds * self.rate)))
        if self.start_frame == len(self.backing):
            raise ValueError("Move the play cursor before the end of the backing track.")
        self.capture: DuplexCapture | None = None
        self.capture_kind: str | None = None
        self.monitor: InputLevelMonitor | None = None
        self.audition_stream = None
        self.raw: np.ndarray | None = None
        self.sd = sd
        self.peak = 0.0
        self.grid = grid
        self.metronome = metronome
        beat = grid.seconds_to_beat(self.start_frame / self.rate)
        duration = grid.beat_to_seconds(beat) - grid.beat_to_seconds(beat - grid.bar_beats)
        self.count_in = max(1, round(duration * self.rate))
        backing = self.backing[self.start_frame:]
        if backing.shape[1] == 1:
            backing = np.repeat(backing, 2, axis=1)
        else:
            backing = backing[:, :2]
        self.playback = backing
        self.probe = calibration_probe(self.rate)
        self.probe_start = self.rate

        layout = QVBoxLayout(self)
        info = QLabel("Use headphones to prevent backing-track bleed. One bar precedes playback. "
                      "Recording uses the mix at 100% speed and the input only; it does not monitor the microphone.")
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QFormLayout()
        self.input = QComboBox()
        self.output_device = QComboBox()
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        for index, device in enumerate(devices):
            label = f'{device["name"]} - {host_apis[device["hostapi"]]["name"]} ({index})'
            if device["max_input_channels"] >= 1:
                self.input.addItem(label, index)
            if device["max_output_channels"] >= 2:
                self.output_device.addItem(label, index)
        default_input, default_output = sd.default.device
        if self.input.findData(default_input) >= 0:
            self.input.setCurrentIndex(self.input.findData(default_input))
        if self.output_device.findData(default_output) >= 0:
            self.output_device.setCurrentIndex(self.output_device.findData(default_output))
        if not self.input.count() or not self.output_device.count():
            raise ValueError("A microphone input and stereo output are required.")
        self.latency = QDoubleSpinBox()
        self.latency.setRange(-1000, 1000)
        self.latency.setDecimals(1)
        self.latency.setSuffix(" ms")
        self.latency.setValue(latency_ms)
        self.latency.setToolTip("Positive values move the recorded audio earlier. Audition and adjust for device round-trip latency.")
        form.addRow("Input", self.input)
        form.addRow("Output", self.output_device)
        form.addRow("Latency correction", self.latency)
        layout.addLayout(form)
        level_row = QHBoxLayout()
        self.meter = LevelMeter()
        self.level_text = QLabel("-inf dBFS")
        level_row.addWidget(self.meter)
        level_row.addWidget(self.level_text)
        layout.addLayout(level_row)
        controls = QHBoxLayout()
        self.click_checkbox = QCheckBox("Metronome click")
        if metronome is not None:
            self.click_checkbox.setChecked(metronome.isChecked())
            self.click_checkbox.toggled.connect(metronome.setChecked)
            metronome.toggled.connect(self.click_checkbox.setChecked)
        self.calibrate_button = QPushButton("Calibrate latency...")
        controls.addWidget(self.click_checkbox)
        controls.addWidget(self.calibrate_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.status = QLabel("Set your input level on the device, then record.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.record_button = QPushButton("Record")
        self.stop_button = QPushButton("Stop")
        self.listen_button = QPushButton("Audition with backing")
        self.keep_button = QPushButton("Keep take")
        cancel = QPushButton("Cancel")
        for button in (self.record_button, self.stop_button, self.listen_button, self.keep_button, cancel):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.record_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        self.listen_button.clicked.connect(self._listen)
        self.keep_button.clicked.connect(self.accept)
        self.calibrate_button.clicked.connect(self._calibrate)
        cancel.clicked.connect(self.reject)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self.input.currentIndexChanged.connect(self._input_changed)
        self._update_buttons()

    def showEvent(self, event):
        super().showEvent(event)
        self._start_meter()
        self.timer.start()

    def _update_buttons(self):
        recording = self.capture is not None
        self.record_button.setEnabled(not recording)
        self.stop_button.setEnabled(recording or self.audition_stream is not None)
        self.listen_button.setEnabled(not recording and self.raw is not None)
        self.keep_button.setEnabled(not recording and self.raw is not None)
        self.input.setEnabled(not recording and self.audition_stream is None)
        self.output_device.setEnabled(not recording and self.audition_stream is None)
        self.click_checkbox.setEnabled(not recording)
        self.calibrate_button.setEnabled(not recording)

    def _start_meter(self):
        if (self.monitor is not None or self.capture is not None
                or self.audition_stream is not None or not self.isVisible()):
            return
        try:
            monitor = InputLevelMonitor(self.rate, self.input.currentData())
            try:
                monitor.start()
            except Exception:
                monitor.stream.close()
                raise
            self.monitor = monitor
        except Exception as exc:
            self.status.setText(f"Input meter unavailable: {exc}")

    def _stop_meter(self):
        monitor, self.monitor = self.monitor, None
        if monitor is not None:
            monitor.close()
        self.meter.set_level(0)
        self.level_text.setText("-inf dBFS")

    def _input_changed(self):
        try:
            self._stop_meter()
            self._start_meter()
        except Exception as exc:
            QMessageBox.warning(self, "Input meter", str(exc))

    def _record_output(self) -> np.ndarray:
        frames = self.count_in + len(self.playback)
        output = np.zeros((frames + self.rate, 2), dtype=np.float32)
        output[self.count_in:frames] = self.playback
        if self.click_checkbox.isChecked():
            clicks = recording_clicks(self.grid, self.start_frame / self.rate,
                                      self.count_in, frames, self.rate)
            output[:frames] += clicks[:, None]
            peak = float(np.max(np.abs(output)))
            if peak > 1:
                output /= peak
        return output

    def _start_capture(self, output: np.ndarray, kind: str) -> bool:
        try:
            self.sd.stop()
            self.audition_stream = None
            self._stop_meter()
            capture = DuplexCapture(output, self.rate, self.input.currentData(), self.output_device.currentData())
            try:
                capture.start()
            except Exception:
                capture.stream.close()
                raise
        except Exception as exc:
            QMessageBox.warning(self, "Audio device error", str(exc))
            self._start_meter()
            self._update_buttons()
            return False
        self.capture, self.capture_kind = capture, kind
        self._update_buttons()
        self.timer.start()
        return True

    def _start(self):
        if self._start_capture(self._record_output(), "recording"):
            self.raw = None
            self.status.setText("Recording... use Stop to finish.")

    def _calibrate(self):
        answer = QMessageBox.question(
            self, "Calibrate recording latency",
            "1. Turn off direct input monitoring and lower the output volume.\n"
            "2. Connect the selected line/headphone output to the selected input with a suitable cable. "
            "Never connect a powered speaker output. Alternatively, place a microphone near a speaker.\n"
            "3. Select Yes to play a brief test tone. Keep the room quiet and do not play an instrument.\n\n"
            "The app measures the round-trip delay and updates the correction. "
            "A microphone/speaker test also includes sound travel time.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        output = np.zeros((2 * self.rate + len(self.probe), 2), dtype=np.float32)
        output[self.probe_start:self.probe_start + len(self.probe)] = self.probe[:, None]
        if self._start_capture(output, "calibration"):
            self.status.setText("Calibrating... keep quiet until the test finishes.")

    def _tick(self):
        if self.audition_stream is not None and not self.audition_stream.active:
            self.audition_stream = None
            self._start_meter()
            self._update_buttons()
        source = self.capture if self.capture is not None else self.monitor
        if source is not None:
            peak = source.read_peak()
            db = self.meter.set_level(peak)
            self.level_text.setText("-inf dBFS" if peak < 1e-6 else f"{db:.1f} dBFS")
        if self.monitor is not None and self.monitor.error:
            error = self.monitor.error
            try:
                self._stop_meter()
            except Exception as exc:
                error += f"; {exc}"
            self.status.setText(f"Input meter unavailable: {error}")
        if self.capture is not None and not self.capture.stream.active:
            self._finish_capture(completed=True)

    def _stop(self):
        if self.capture is not None:
            self._finish_capture(completed=False)
        elif self.audition_stream is not None:
            self.sd.stop()
            self.audition_stream = None
            self._start_meter()
            self._update_buttons()
            self.status.setText("Audition stopped.")

    def _finish_capture(self, *, completed: bool):
        capture, kind = self.capture, self.capture_kind
        self.capture, self.capture_kind = None, None
        if capture is None:
            return
        try:
            recorded = capture.stop()
            if kind == "calibration":
                if completed:
                    seconds = calibration_delay(recorded, self.probe, self.rate, self.probe_start)
                    self.latency.setValue(seconds * 1000)
                    self.status.setText(f"Latency calibrated: {seconds * 1000:.1f} ms. "
                                        "Reconnect your instrument and audition a take.")
                else:
                    self.status.setText("Latency calibration cancelled.")
            elif len(recorded) <= self.count_in:
                raise ValueError("Recording stopped during the count-in; no take was captured.")
            else:
                self.raw = recorded
                self.peak = capture.peak
                self.status.setText(
                    f"Input peak: {self.peak:.0%}." +
                    (" Clipping detected; lower the input level and retry." if self.peak >= 0.999 else
                     " Audition and adjust latency before keeping the take.")
                )
        except Exception as exc:
            if kind != "calibration":
                self.raw = None
            title = "Calibration failed" if kind == "calibration" else "Recording failed"
            self.status.setText(f"{title}: {exc}")
            QMessageBox.warning(self, title, str(exc))
        self._update_buttons()
        self._start_meter()

    def audio(self) -> np.ndarray:
        if self.raw is None:
            raise ValueError("Record a take first.")
        return place_capture(self.raw, len(self.backing), self.start_frame, self.count_in,
                             round(self.latency.value() * self.rate / 1000))

    def _listen(self):
        try:
            self.sd.stop()
            self.audition_stream = None
            self._stop_meter()
            self.sd.play(
                mix(self.backing[self.start_frame:].mean(axis=1), self.audio()[self.start_frame:]),
                self.rate, device=self.output_device.currentData())
            self.audition_stream = self.sd.get_stream()
        except Exception as exc:
            self.sd.stop()
            self.audition_stream = None
            QMessageBox.warning(self, "Audition failed", str(exc))
            self._start_meter()
            self._update_buttons()
            return
        self._update_buttons()
        self.status.setText("Auditioning backing and take. Positive latency moves the take earlier.")

    def done(self, result):
        self.timer.stop()
        self.sd.stop()
        self.audition_stream = None
        if self.metronome is not None:
            self.metronome.toggled.disconnect(self.click_checkbox.setChecked)
            self.click_checkbox.toggled.disconnect(self.metronome.setChecked)
            self.metronome = None
        try:
            self._stop_meter()
        except Exception as exc:
            QMessageBox.warning(self, "Input meter", str(exc))
        if self.capture is not None:
            capture, self.capture = self.capture, None
            try:
                capture.stop()
            except Exception as exc:
                QMessageBox.warning(self, "Recording stopped", str(exc))
        super().done(result)
