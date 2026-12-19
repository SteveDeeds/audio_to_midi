"""Lightweight, vertically virtualized track lanes on the editor's shared timeline."""

from collections import OrderedDict
import math

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QAbstractScrollArea

from audio_to_midi.domain import Project
from audio_to_midi.spectrogram import colorize, eighth_note_edges
from audio_to_midi.timebase import Grid
from audio_to_midi.view_theme import view_theme


class TracksView(QAbstractScrollArea):
    selected = Signal(str)
    seek_requested = Signal(str, float)
    editor_requested = Signal(str, float)
    visible_requested = Signal()
    scroll_requested = Signal(float)
    zoom_requested = Signal(int)
    LABEL_WIDTH = 210
    HEADER_HEIGHT = 28
    ROW_HEIGHT = 78
    CACHE_SIZE = 32

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: Project | None = None
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.active_id: str | None = None
        self.start = 0.0
        self.end = 4.0
        self.playhead = 0.0
        self.theme = view_theme("dark")
        self.images: OrderedDict[tuple, tuple[QImage, float, np.ndarray | None]] = OrderedDict()
        self.identities: dict[str, tuple] = {}
        self.errors: set[tuple] = set()
        self._request_timer = QTimer(self)
        self._request_timer.setSingleShot(True)
        self._request_timer.timeout.connect(self._emit_visible)
        self.setMinimumHeight(160)
        self.setAccessibleName("Tracks with CQT previews")
        self.setToolTip("CQT: one column per eighth note. Click to seek; double-click to open the editor.")
        self.verticalScrollBar().setSingleStep(self.ROW_HEIGHT)
        self.horizontalScrollBar().valueChanged.connect(
            lambda value: self.scroll_requested.emit(value / 1000))

    def set_theme(self, name: str) -> None:
        self.theme = view_theme(name)
        self.images.clear()
        self._request_visible()
        self.viewport().update()

    def set_project(self, project: Project, reference_id: str, selected: str | None,
                    start: float, end: float) -> None:
        if self.project is not project:
            self.verticalScrollBar().setValue(0)
            self.identities.clear()
        self.project = project
        self.active_id = selected
        self.start, self.end = start, max(start + .001, end)
        self.rows = ([(reference_id, "Timing reference", "mix", project.mix_path, "")]
                     if project.mix_path else []) + [
            (t.id, t.label, t.role, t.audio_path, t.color) for t in project.tracks
        ]
        self.identities = {path: ident for path, ident in self.identities.items()
                           if any(row[3] == path for row in self.rows)}
        self._update_scrollbars()
        self._request_visible()
        self.viewport().update()

    def _update_scrollbars(self) -> None:
        height = max(1, self.viewport().height() - self.HEADER_HEIGHT)
        self.verticalScrollBar().setRange(0, max(0, len(self.rows) * self.ROW_HEIGHT - height))
        self.verticalScrollBar().setPageStep(height)
        duration = max((t.duration for t in self.project.tracks), default=0) if self.project else 0
        duration = max([duration] + [
            self.images[ident][1] for path, ident in self.identities.items()
            if ident in self.images
        ])
        if self.project and self.project.mix_path:
            duration = max(duration, self.end)
        bar = self.horizontalScrollBar()
        bar.blockSignals(True)
        bar.setRange(0, max(0, math.ceil((duration - (self.end - self.start)) * 1000)))
        bar.setPageStep(max(1, round((self.end - self.start) * 1000)))
        bar.setValue(round(self.start * 1000))
        bar.blockSignals(False)

    def visible_rows(self) -> list[tuple[str, str, str, str, str]]:
        first = self.verticalScrollBar().value() // self.ROW_HEIGHT
        count = max(1, math.ceil(self.viewport().height() / self.ROW_HEIGHT))
        return self.rows[first:first + count]

    def set_overview(self, path: str, ident: tuple, levels: np.ndarray, duration: float, *,
                     grid: Grid | None = None) -> None:
        self.identities[path] = ident
        if ident not in self.images:
            edges = eighth_note_edges(grid, duration) if grid is not None else None
            if edges is not None and levels.shape[1] != len(edges) - 1:
                raise ValueError("Track CQT columns must match the project's eighth-note cells.")
            rgb = colorize(levels, self.theme.name)
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                           QImage.Format.Format_RGB888).copy()
            self.images[ident] = image, duration, edges
        self.images.move_to_end(ident)
        while len(self.images) > self.CACHE_SIZE:
            self.images.popitem(last=False)
        self._update_scrollbars()
        self.viewport().update()

    def _request_visible(self) -> None:
        if self._request_timer.isActive() or not self.isVisible():
            return
        self._request_timer.start(0)

    def _emit_visible(self) -> None:
        if self.isVisible():
            self.visible_requested.emit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._request_visible()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scrollbars()
        self._request_visible()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        self.viewport().update()
        self._request_visible()

    def paintEvent(self, event) -> None:
        painter = QPainter(self.viewport())
        theme = self.theme
        painter.fillRect(self.viewport().rect(), QColor(theme.background))
        width = max(1, self.viewport().width() - self.LABEL_WIDTH)

        def x_at(seconds: float) -> float:
            return self.LABEL_WIDTH + (seconds - self.start) / (self.end - self.start) * width

        if not self.rows:
            painter.setPen(QColor(theme.muted))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter,
                             "Import audio tracks or separate a mix to begin.")
            return
        offset = self.verticalScrollBar().value()
        first = offset // self.ROW_HEIGHT
        for index, (identity, name, role, path, color) in enumerate(self.visible_rows(), first):
            top = self.HEADER_HEIGHT + index * self.ROW_HEIGHT - offset
            row = QRectF(0, top, self.viewport().width(), self.ROW_HEIGHT)
            painter.fillRect(row, QColor(theme.overview))
            plot = QRectF(self.LABEL_WIDTH, top + 3, width, self.ROW_HEIGHT - 6)
            ident = self.identities.get(path)
            cached = self.images.get(ident)
            if cached:
                image, duration, edges = cached
                left, right = max(0.0, self.start), min(duration, self.end)
                if right > left and duration > 0:
                    if edges is None:
                        source = QRectF(left / duration * image.width(), 0,
                                        (right - left) / duration * image.width(), image.height())
                        painter.drawImage(QRectF(x_at(left), plot.top(), x_at(right) - x_at(left),
                                                 plot.height()), image, source)
                    else:
                        first_column = max(0, np.searchsorted(edges, left, side="right") - 1)
                        last_column = min(image.width(), np.searchsorted(edges, right, side="left"))
                        for column in range(first_column, last_column):
                            a, b = max(left, edges[column]), min(right, edges[column + 1])
                            painter.drawImage(QRectF(x_at(a), plot.top(), x_at(b) - x_at(a), plot.height()),
                                              image, QRectF(column, 0, 1, image.height()))
            else:
                painter.setPen(QColor(theme.muted))
                painter.drawText(plot, Qt.AlignmentFlag.AlignCenter,
                                 "No audio" if not path else "CQT unavailable (see status)"
                                 if ident in self.errors else "Loading CQT...")
            painter.fillRect(QRectF(0, top, 5, self.ROW_HEIGHT), QColor(color or theme.accent))
            painter.setPen(QColor(theme.ink))
            text = painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, self.LABEL_WIDTH - 22)
            painter.drawText(QRectF(12, top + 8, self.LABEL_WIDTH - 20, 25), text)
            painter.setPen(QColor(theme.muted))
            painter.drawText(QRectF(12, top + 36, self.LABEL_WIDTH - 20, 24), role.title())
            painter.setPen(QPen(QColor(theme.selection if identity == self.active_id else theme.grid),
                                2 if identity == self.active_id else 1))
            painter.drawRect(row.adjusted(1, 1, -1, -1))
        if self.project:
            grid = self.project.grid
            first_bar = max(0, int(grid.seconds_to_beat(self.start) // grid.bar_beats))
            last_bar = max(first_bar, int(grid.seconds_to_beat(self.end) // grid.bar_beats))
            step = max(1, (last_bar - first_bar) // max(1, width // 65))
            painter.setPen(QColor(theme.grid))
            for bar in range(first_bar, last_bar + 1, step):
                x = x_at(grid.beat_to_seconds(bar * grid.bar_beats))
                if self.LABEL_WIDTH <= x <= self.viewport().width():
                    painter.drawLine(round(x), self.HEADER_HEIGHT, round(x), self.viewport().height())
            painter.fillRect(QRectF(0, 0, self.viewport().width(), self.HEADER_HEIGHT), QColor(theme.background))
            painter.setPen(QColor(theme.ink))
            for bar in range(first_bar, last_bar + 1, step):
                x = x_at(grid.beat_to_seconds(bar * grid.bar_beats))
                if self.LABEL_WIDTH <= x <= self.viewport().width():
                    painter.drawText(QRectF(x + 3, 0, 60, self.HEADER_HEIGHT), f"Bar {bar + 1}")
        if self.start <= self.playhead <= self.end:
            painter.setPen(QPen(QColor(theme.cursor), 2))
            x = round(x_at(self.playhead))
            painter.drawLine(x, self.HEADER_HEIGHT, x, self.viewport().height())

    def _click(self, event, *, editor: bool = False) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.position().y() < self.HEADER_HEIGHT:
            return
        row = int((event.position().y() - self.HEADER_HEIGHT + self.verticalScrollBar().value())
                  // self.ROW_HEIGHT)
        if not 0 <= row < len(self.rows):
            return
        identity = self.rows[row][0]
        self.selected.emit(identity)
        if event.position().x() >= self.LABEL_WIDTH:
            fraction = (event.position().x() - self.LABEL_WIDTH) / max(
                1, self.viewport().width() - self.LABEL_WIDTH)
            seconds = self.start + fraction * (self.end - self.start)
            signal = self.editor_requested if editor else self.seek_requested
            signal.emit(identity, max(0.0, seconds))

    def mousePressEvent(self, event) -> None:
        self._click(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self._click(event, editor=True)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
        else:
            super().wheelEvent(event)
