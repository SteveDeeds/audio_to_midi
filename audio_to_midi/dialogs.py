"""Small dialogs behind the main window's menus."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHeaderView,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from audio_to_midi.adapters import MODELS, normalize_key
from audio_to_midi.notation import bar_and_beat, beat_length, format_number, pitch_name
from audio_to_midi.timebase import beat_bpm, quarter_bpm
from audio_to_midi.preview import tapping_calibration, tapping_offset
from audio_to_midi.drum_lanes import DrumLane, drum_name, lanes_for, validate_lanes
from audio_to_midi.domain import Track
from audio_to_midi.repeats import RepeatSuggestion


class RepeatSuggestionsDialog(QDialog):
    def __init__(self, parent, suggestions: list[RepeatSuggestion]):
        super().__init__(parent)
        self.setWindowTitle("Notes from similar bars")
        self.resize(760, 440)
        self.suggestions = suggestions
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "These are acoustic-repeat suggestions, not verified notes. Uncheck any you do not want.\n"
            "Only missing notes in untouched bars are offered; no rests, lyrics or whole bars are copied.\n"
            "Similarity is a spectral match score, not a probability. Acceptance is one undoable edit.")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.table = QTableWidget(len(suggestions), 6)
        self.table.setHorizontalHeaderLabels(["Accept", "Source bar", "Target bar", "MIDI pitch",
                                             "Position / length (quarters)", "Similarity"])
        self.table.horizontalHeader().setStretchLastSection(True)
        for row, suggestion in enumerate(suggestions):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, 0, check)
            local = suggestion.start - (suggestion.target_bar - 1) * parent.project.grid.bar_beats
            values = (str(suggestion.source_bar), str(suggestion.target_bar),
                      str(suggestion.source_note.pitch),
                      f"{local} / {suggestion.end - suggestion.start}", f"{suggestion.similarity:.3f}")
            for column, text in enumerate(values, 1):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        layout.addWidget(self.table)
        layout.addWidget(_buttons(self, "Accept selected"))

    def selected(self) -> list[RepeatSuggestion]:
        return [s for row, s in enumerate(self.suggestions)
                if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]


class DrumLanesDialog(QDialog):
    def __init__(self, parent, track):
        from uuid import uuid4

        super().__init__(parent)
        self.setWindowTitle("Drum lanes")
        self.resize(690, 440)
        self._lanes = lanes_for(track)
        self._original = {lane.id: lane for lane in self._lanes}
        self._new_id = lambda: uuid4().hex
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "Changing a MIDI output remaps existing and future hits, including corrections.\n"
            "The sound's learning type stays unchanged. All changes support Undo/Redo.\n"
            "ADTOF's starter Tom lane is broad tom evidence, not a fine tom classification.")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Lane name", "MIDI output", "Learning type"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        self.add_button = QPushButton("Add lane")
        self.add_button.clicked.connect(self._add)
        layout.addWidget(self.add_button)
        for lane in self._lanes:
            self._append(lane)
        layout.addWidget(_buttons(self, "Apply"))

    def _append(self, lane):
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = QLineEdit(lane.name)
        name.setProperty("lane_id", lane.id)
        self.table.setCellWidget(row, 0, name)
        pitch = QComboBox()
        for value in range(128):
            pitch.addItem(f"{value} - {drum_name(value)}", value)
        pitch.setCurrentIndex(lane.pitch)
        self.table.setCellWidget(row, 1, pitch)
        family = QComboBox()
        family.addItem("Automatic (GM note)", "auto")
        for index, label in enumerate(("Kick", "Snare", "Tom", "Hi-hat", "Cymbal")):
            family.addItem(label, index)
        family.addItem("Generic percussion", "generic")
        if lane.id in self._original:
            family.setCurrentIndex(family.findData(lane.family if lane.family is not None else "generic"))
            family.setEnabled(False)
            family.setToolTip("Preserved when remapping the output so the acoustic model keeps learning the same sound.")
        self.table.setCellWidget(row, 2, family)
        self.table.resizeColumnsToContents()
        self.add_button.setEnabled(self.table.rowCount() < 128)

    def _add(self):
        used = {self.table.cellWidget(row, 1).currentData() for row in range(self.table.rowCount())}
        pitch = next(value for value in (43, 50, 46, 51, 37, 39, 44, *range(128)) if value not in used)
        self._append(DrumLane(self._new_id(), drum_name(pitch), pitch, None, None))
        self.table.scrollToBottom()

    def values(self):
        from core.adtof_drums import drum_class

        sources = {lane.source_pitch for lane in self._original.values()}
        lanes = []
        for row in range(self.table.rowCount()):
            name = self.table.cellWidget(row, 0)
            identity = name.property("lane_id")
            pitch = int(self.table.cellWidget(row, 1).currentData())
            original = self._original.get(identity)
            if original is not None:
                family, source = original.family, original.source_pitch
            else:
                choice = self.table.cellWidget(row, 2).currentData()
                family = drum_class(pitch) if choice == "auto" else None if choice == "generic" else int(choice)
                source = None if pitch in sources else pitch
                sources.add(source)
            lanes.append(DrumLane(identity, name.text().strip(), pitch, family, source))
        validate_lanes(lanes)
        return lanes

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Drum lanes", str(exc))
            return
        super().accept()


def _buttons(dialog: QDialog, ok: str = "OK") -> QDialogButtonBox:
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    box.button(QDialogButtonBox.StandardButton.Ok).setText(ok)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


class StemImportDialog(QDialog):
    def __init__(self, parent, entries: list[tuple[Path, str | None]], *, replacing: Track | None = None):
        super().__init__(parent)
        self.setWindowTitle("Import stems")
        self.resize(760, 380)
        self.entries = entries
        self.replacing = replacing
        self.roles: list[QComboBox] = []
        self.names: list[QLineEdit] = []
        self.offsets: list[QDoubleSpinBox] = []
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "Choose a part and start offset for each file. Positive offsets move audio later; "
            "negative offsets move it earlier. Files may be resampled, padded, or trimmed to "
            "the project length; originals are unchanged. Matching lengths do not prove alignment.")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.table = QTableWidget(len(entries), 4)
        self.table.setHorizontalHeaderLabels(["File", "Part type", "Offset (seconds)", "Track name"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for row, (path, guessed) in enumerate(entries):
            name = QTableWidgetItem(path.name)
            name.setToolTip(str(path))
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, name)
            role = QComboBox()
            role.setAccessibleName(f"Part type for {path.name}")
            role.addItem("Select part...", None)
            for value in MODELS:
                role.addItem(value.title(), value)
            role.setCurrentIndex(role.findData(guessed) if guessed else 0)
            self.roles.append(role)
            self.table.setCellWidget(row, 1, role)
            name_edit = QLineEdit(replacing.label if replacing else path.stem)
            self.names.append(name_edit)
            self.table.setCellWidget(row, 3, name_edit)
            name_edit.textChanged.connect(self._update)
            if replacing:
                role.setCurrentIndex(role.findData(replacing.role))
                role.setEnabled(False)
                name_edit.setEnabled(False)
            offset = QDoubleSpinBox()
            offset.setAccessibleName(f"Offset for {path.name}")
            offset.setRange(-3600, 3600)
            offset.setDecimals(3)
            offset.setSingleStep(.01)
            offset.setSuffix(" s")
            self.offsets.append(offset)
            self.table.setCellWidget(row, 2, offset)
            role.currentIndexChanged.connect(self._update)
        layout.addWidget(self.table)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.buttons = _buttons(self)
        layout.addWidget(self.buttons)
        self._update()

    def values(self) -> list[tuple[Path, str, float]]:
        selected = [role.currentData() for role in self.roles]
        if any(role not in MODELS for role in selected):
            raise ValueError("Choose a part type for every file.")
        if any(not name.text().strip() for name in self.names):
            raise ValueError("Choose a name for every track.")
        return [(entry[0], role, offset.value())
                for entry, role, offset in zip(self.entries, selected, self.offsets)]

    def _update(self):
        selected = [role.currentData() for role in self.roles]
        messages = []
        if any(role not in MODELS for role in selected):
            messages.append("Choose a part type for every file.")
        if any(not name.text().strip() for name in self.names):
            messages.append("Choose a name for every track.")
        if self.replacing:
            messages.append(
                f"Replacing {self.replacing.label}: authored note edits remain, but detected notes are cleared.")
        else:
            messages.append("Each file creates a new track. Repeated part types are allowed.")
        self.notice.setText("\n".join(messages))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(selected) and all(role in MODELS for role in selected)
            and all(name.text().strip() for name in self.names))

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            self.notice.setText(str(exc))
            return
        super().accept()


class TimingDialog(QDialog):
    """Edit > Set tempo, meter, and key. Tempo is shown in the meter's beat unit."""

    def __init__(self, parent, grid, key: str):
        super().__init__(parent)
        self.setWindowTitle("Tempo, meter, and key")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.bpm_denominator = grid.denominator
        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(1, 2000)
        self.bpm.setDecimals(4)
        self.bpm.setValue(beat_bpm(grid.bpm, grid.denominator))
        self.bpm.setSuffix(f" BPM (1/{grid.denominator} = beat)")
        self.numerator = QSpinBox()
        self.numerator.setRange(1, 32)
        self.numerator.setValue(grid.numerator)
        self.denominator = QComboBox()
        self.denominator.addItems(["2", "4", "8", "16"])
        self.denominator.setCurrentText(str(grid.denominator))
        self.denominator.currentTextChanged.connect(self._denominator_changed)
        meter = QWidget()
        row = QHBoxLayout(meter)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.numerator)
        row.addWidget(QLabel("/"))
        row.addWidget(self.denominator)
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-30, 3600)
        self.offset.setDecimals(4)
        self.offset.setSuffix(" s")
        self.offset.setValue(grid.offset_seconds)
        self.key = QLineEdit(key)
        self.key.setPlaceholderText("e.g. Bb major; empty = detect")
        form.addRow("Tempo", self.bpm)
        form.addRow("Meter", meter)
        form.addRow("Bar 1 starts at", self.offset)
        form.addRow("Key", self.key)
        layout.addLayout(form)
        if grid.anchors:
            note = QLabel("Tempo is the average of the counted beats. Typing a new tempo or bar 1 "
                          "replaces the counted tempo map with a constant tempo.")
            note.setWordWrap(True)
            layout.addWidget(note)
        layout.addWidget(_buttons(self, "Apply"))

    def _denominator_changed(self, text: str) -> None:
        """Re-express the shown tempo in the new beat unit; the quarter-note tempo is unchanged."""
        if not text:
            return
        denominator = int(text)
        quarter = quarter_bpm(self.bpm.value(), self.bpm_denominator)
        self.bpm_denominator = denominator
        self.bpm.setSuffix(f" BPM (1/{denominator} = beat)")
        self.bpm.setValue(beat_bpm(quarter, denominator))

    def values(self) -> tuple[float, int, int, float, str]:
        """(quarter BPM, numerator, denominator, bar-1 seconds, normalized key)."""
        return (
            quarter_bpm(self.bpm.value(), self.bpm_denominator), self.numerator.value(),
            int(self.denominator.currentText()), self.offset.value(), normalize_key(self.key.text()),
        )


class PlaybackSettingsDialog(QDialog):
    """File > Playback settings: note sound, external MIDI latency and sync test."""

    def __init__(self, window, outputs: list[str]):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Playback settings")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.sound = QComboBox()
        self.sound.setToolTip(
            "Built-in tones are mixed into the audio buffer, so notes and audio are always in sync.\n"
            "An external MIDI output has its own delay; set it with the latency box and the sync test."
        )
        self.sound.addItem("Built-in tones (always in sync)", None)
        for name in outputs:
            self.sound.addItem(f"MIDI out - {name}", name)
        index = self.sound.findData(window.sound_device)
        self.sound.setCurrentIndex(max(0, index))
        self.latency = QSpinBox()
        self.latency.setRange(-1000, 1000)
        self.latency.setSuffix(" ms")
        self.latency.setToolTip("How much later this MIDI output sounds than the audio. Positive values send MIDI earlier.")
        self.latency.setValue(window.latency_ms)
        form.addRow("Note sound", self.sound)
        form.addRow("MIDI latency", self.latency)
        layout.addLayout(form)
        self.sync_test = QPushButton("MIDI sync test")
        self.sync_test.clicked.connect(lambda: window._guard(self._sync_test))
        layout.addWidget(self.sync_test)
        layout.addWidget(_buttons(self))
        self.sound.currentIndexChanged.connect(self._sound_changed)
        self._sound_changed()

    def _sound_changed(self) -> None:
        external = self.sound.currentData() is not None
        self.latency.setEnabled(external)
        self.sync_test.setEnabled(external)

    def _sync_test(self) -> None:
        self.window._sync_test(self.sound.currentData(), self.latency.value())


class TappingCalibrationDialog(QDialog):
    """Measure the combined output, keyboard, and personal tapping delay."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Calibrate tapping")
        self.offset_seconds = window.tap_offset_seconds
        self.started: float | None = None
        self.taps: list[float] = []
        self.downbeats = []
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._finish)
        layout = QVBoxLayout(self)
        instructions = QLabel(
            "100 BPM, 4/4: TICK tock tock tock.\n"
            "Listen for one count-in bar, then press Space on the accented TICK "
            "once per bar for eight bars. Follow the sound, not the screen.\n\n"
            "This measures audio-output + keyboard + your tapping delay, not just "
            "sound-card latency. Use the same speakers/headphones as for the song."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        current = ("Automatic correction" if self.offset_seconds is None else
                   f"Saved correction: {self.offset_seconds * 1000:+.0f} ms")
        self.status = QLabel(current)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.start = QPushButton("Start / retry")
        self.start.clicked.connect(self._start)
        layout.addWidget(self.start)
        self.finish = QPushButton("Finish")
        self.finish.setEnabled(False)
        self.finish.clicked.connect(self._finish)
        layout.addWidget(self.finish)
        self.reset = QPushButton("Use automatic correction")
        self.reset.clicked.connect(self._reset)
        layout.addWidget(self.reset)
        self.uncorrected = QPushButton("Use taps as pressed (no correction)")
        self.uncorrected.clicked.connect(self._uncorrected)
        layout.addWidget(self.uncorrected)
        self.buttons = _buttons(self, "Save calibration")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        layout.addWidget(self.buttons)
        self.space = QShortcut(QKeySequence("Space"), self)
        self.space.setAutoRepeat(False)
        self.space.activated.connect(self._tap)
        self.finished.connect(lambda _: self._stop())

    def _start(self) -> None:
        from pygame import error as PlaybackError

        self._stop()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.taps = []
        rate = 44100
        audio, self.downbeats = tapping_calibration(rate)
        try:
            self.window._player().play_audio(audio, rate)
        except (PlaybackError, RuntimeError, ValueError) as error:
            self.status.setText(f"Could not play calibration: {error}")
            return
        self.started = time.monotonic()
        self.timer.start(round(len(audio) / rate * 1000))
        self.finish.setEnabled(True)
        self.status.setText("Listen to the count-in bar, then Space on each TICK. 0 taps recorded.")

    def _tap(self) -> None:
        if self.started is not None:
            elapsed = time.monotonic() - self.started
            if elapsed < self.downbeats[0] - 0.5:
                return
            self.taps.append(elapsed)
            self.status.setText(f"{len(self.taps)} taps recorded. Space only on the accented TICK.")

    def _finish(self) -> None:
        self._stop()
        try:
            offset, spread, count = tapping_offset(self.taps, self.downbeats)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.offset_seconds = offset
        self.status.setText(
            f"Correction: {offset * 1000:+.0f} ms; variation {spread * 1000:.0f} ms "
            f"across {count} taps. Save to apply to future taps and arrows."
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)

    def _stop(self) -> None:
        self.timer.stop()
        if self.started is not None:
            self.window._player().stop()
        self.started = None
        self.finish.setEnabled(False)

    def _reset(self) -> None:
        self.offset_seconds = None
        self.accept()

    def _uncorrected(self) -> None:
        self.offset_seconds = 0.0
        self.accept()


class NoteInfoDialog(QDialog):
    """Info tool: edit one note's start, length, pitch (or drum lane) and velocity, or delete it.

    ``result_values`` is (bar, beat text, length-in-beats text, pitch, velocity) after OK;
    ``deleted`` is True when Delete was pressed.
    """

    def __init__(self, parent, project, note, drums: bool = False, track=None):
        super().__init__(parent)
        self.setWindowTitle("Note")
        self.note, self.drums, self.key = note, drums, project.key
        self.deleted = False
        grid = project.grid
        bar, beat = bar_and_beat(grid, note.start)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.bar = QSpinBox()
        self.bar.setRange(1, 99999)
        self.bar.setValue(bar)
        self.beat = QLineEdit(format_number(beat))
        self.beat.setToolTip("Beat within the bar, e.g. 1, 2 1/2, 3.25")
        self.length = QLineEdit(format_number((note.end - note.start) / beat_length(grid)))
        self.length.setToolTip("Length in beats, e.g. 1, 1/2, 1 1/2")
        if drums:
            self.pitch = QComboBox()
            from audio_to_midi.drum_lanes import DEFAULT_LANES

            lanes = lanes_for(track, (note.pitch,)) if track is not None else list(DEFAULT_LANES)
            for lane in lanes:
                self.pitch.addItem(f"{lane.name} ({lane.pitch})", lane.pitch)
            if self.pitch.findData(note.pitch) < 0:
                self.pitch.addItem(f"{drum_name(note.pitch)} ({note.pitch})", note.pitch)
            self.pitch.setCurrentIndex(self.pitch.findData(note.pitch))
        else:
            self.pitch = QLineEdit(pitch_name(note.pitch, project.key))
            self.pitch.setToolTip("Note name or MIDI number, e.g. Eb4 or 63")
        self.velocity = QSpinBox()
        self.velocity.setRange(1, 127)
        self.velocity.setValue(note.velocity)
        form.addRow("Bar", self.bar)
        form.addRow("Beat", self.beat)
        form.addRow("Length (beats)", self.length)
        form.addRow("Drum" if drums else "Pitch", self.pitch)
        form.addRow("Velocity", self.velocity)
        form.addRow("Source", QLabel(note.source))
        form.addRow("Detection evidence", QLabel(
            "Unknown" if note.confidence is None else f"{note.confidence:.0%}"
        ))
        layout.addLayout(form)
        box = _buttons(self)
        delete = box.addButton("Delete note", QDialogButtonBox.ButtonRole.DestructiveRole)
        delete.clicked.connect(self._delete)
        layout.addWidget(box)

    def _delete(self) -> None:
        self.deleted = True
        self.accept()

    def pitch_value(self) -> int:
        from audio_to_midi.notation import parse_pitch

        if not self.drums:
            return parse_pitch(self.pitch.text())
        return int(self.pitch.currentData())

    def values(self) -> tuple[int, str, str, int, int]:
        return self.bar.value(), self.beat.text(), self.length.text(), self.pitch_value(), self.velocity.value()
