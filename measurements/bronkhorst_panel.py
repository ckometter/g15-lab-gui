"""The Bronkhorst controller on the dashboard: a live chart of its recorded readings.

A background program records them (bronkhorst_logger.py). A thread at low priority looks for
new lines in its files every 2 s and reads only those; the dashboard never uses the serial
port, so measurements never wait for the controller. The chart is only drawn while it is
visible. See docs/BRONKHORST.md.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import bronkhorst_log as bl

POLL_S = 2.0
GAP_S = 10.0  # readings come every second: a longer gap is drawn as a break
COLORS = {bl.NORMAL: "#047857", bl.PROBLEM: "#b91c1c", bl.INACTIVE: "#64748b"}
WINDOWS = (("Last 10 min", 600), ("Last hour", 3600), ("Last 6 hours", 6 * 3600), ("Last 24 hours", 24 * 3600))


class BronkhorstWorker(QtCore.QThread):
    """Emits a Summary with the readings of the last 24 hours every ``poll_s`` seconds."""
    updated = QtCore.pyqtSignal(object)

    def __init__(self, folder=None, poll_s=POLL_S, parent=None):
        super().__init__(parent)
        self.folder, self.poll_s = folder, float(poll_s)
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        # The first read of a day's readings is done in pieces, so that it never holds up another thread.
        history = bl.History(pause=lambda: self.msleep(5))
        while not self._stop_requested:
            self.updated.emit(self._read(history))
            deadline = time.monotonic() + self.poll_s
            while not self._stop_requested and time.monotonic() < deadline:
                self.msleep(100)

    def _read(self, history):
        folder = Path(self.folder) if self.folder else bl.folder()
        try:
            now = time.time()
            history.update(folder / bl.DATA_NAME, now)
            stop_file = folder / bl.STOP_NAME
            stopped_since = stop_file.stat().st_mtime if stop_file.exists() else None
            return bl.summarize(history.rows, history.unit, now=now, folder_path=folder / bl.DATA_NAME,
                                stopped_since=stopped_since)
        except Exception as exc:  # tried again at the next poll
            return bl.Summary(bl.INACTIVE, "The readings cannot be read", f"{type(exc).__name__}: {exc}",
                              history.unit, history.rows)


def with_gaps(rows, gap=GAP_S):
    """The readings with a row of NaN in every gap longer than ``gap``, which the curves leave out."""
    breaks = np.flatnonzero(np.diff(rows[:, 0]) > gap) + 1
    if not breaks.size:
        return rows
    fill = np.full((breaks.size, rows.shape[1]), np.nan)
    fill[:, 0] = rows[breaks - 1, 0] + gap / 2
    return np.insert(rows, breaks, fill, axis=0)


class BronkhorstPanel(QtWidgets.QGroupBox):
    """Pressure with its setpoint, and the valve output, over the last minutes to 24 hours."""

    def __init__(self, parent=None):
        super().__init__("Bronkhorst pressure controller", parent)
        self.summary = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 16, 10, 10)
        self.summary_label = QtWidgets.QLabel("Reading the recorded values...")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary_label)
        self.window_combo = QtWidgets.QComboBox()
        for text, seconds in WINDOWS:
            self.window_combo.addItem(text, seconds)
        self.window_combo.setCurrentIndex(1)
        self.window_combo.currentIndexChanged.connect(lambda _index: self.draw())
        layout.addWidget(self.window_combo, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.pressure_plot = self._plot("Pressure (setpoint dashed)")
        self.pressure_curve = self._curve(self.pressure_plot, pg.mkPen("#1769aa", width=1))
        self.setpoint_curve = self._curve(
            self.pressure_plot, pg.mkPen("#c2410c", width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.valve_plot = self._plot("Valve output")
        self.valve_plot.setLabel("left", "Valve output, %")
        self.valve_curve = self._curve(self.valve_plot, pg.mkPen("#047857", width=1))
        self.valve_plot.setXLink(self.pressure_plot)
        layout.addWidget(self.pressure_plot, 1)
        layout.addWidget(self.valve_plot, 1)
        note = QtWidgets.QLabel("Read-only: a separate program records the values, also while the dashboard "
                                "is closed (docs/BRONKHORST.md).")
        note.setWordWrap(True)
        note.setStyleSheet("color: #475569; font-size: 11px;")
        layout.addWidget(note)
        # Narrow enough that the Dashboard tab needs no sideways scrolling next to the Gates
        # panel on a 1920-pixel screen; otherwise it takes the width there is.
        self.setMinimumWidth(300)

    @staticmethod
    def _plot(title):
        plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()}, title=title)
        plot.setBackground("#ffffff")
        plot.getAxis("left").enableAutoSIPrefix(False)
        for side in ("left", "bottom"):
            plot.getAxis(side).setPen(pg.mkPen("#334155"))
            plot.getAxis(side).setTextPen(pg.mkPen("#334155"))
        # The chart follows the time; the window is chosen above it.
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.enableAutoRange(axis="y")
        plot.setAutoVisible(y=True)
        plot.setMinimumHeight(120)
        plot.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Ignored)
        return plot

    @staticmethod
    def _curve(plot, pen):
        curve = plot.plot(pen=pen, connect="finite")
        # A day has 86,400 readings: draw each pixel's lowest and highest, so that spikes stay visible.
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        return curve

    def show_summary(self, summary):
        self.summary = summary
        if self.isVisible():
            self.draw()

    def showEvent(self, event):
        super().showEvent(event)
        self.draw()

    def draw(self):
        summary = self.summary
        if summary is None:
            return
        self.summary_label.setText(summary.text)
        self.summary_label.setToolTip(summary.detail)
        self.summary_label.setStyleSheet(f"color: {COLORS[summary.severity]}; font-weight: bold;")
        self.pressure_plot.setLabel("left", f"Pressure, {summary.unit}" if summary.unit else "Pressure")
        now, seconds = time.time(), self.window_combo.currentData()
        rows = summary.rows
        rows = with_gaps(rows[rows[:, 0] >= now - seconds]) if len(rows) else rows
        for curve, column in ((self.pressure_curve, 1), (self.setpoint_curve, 2), (self.valve_curve, 3)):
            curve.setData(rows[:, 0], rows[:, column])
        self.pressure_plot.setXRange(now - seconds, now, padding=0)
