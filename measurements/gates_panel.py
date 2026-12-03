"""The Gates panel: any sweep variable or output set by hand, in one place (docs/GATES_PANEL.md).

Each row is a sweep variable of the Measurement setup or an output, and where it is now. Type a
value and press Enter (or Go), or nudge it by the step. Setting a variable keeps the others that
share its outputs at their present values, on the way too: a move follows the straight line
(manual_moves.py). Edited rows move together with Go to all. A move is checked against the
Measurement setup's limits before anything moves and runs at its ramp rates; the drivers check
every step. The Keysight's output switches and source modes are here as well.

Reads and moves run in a background thread (GateWorker). ``locked()``, from the dashboard, says
why nothing may move now (a sweep or the queue runs; Single Spectra may run, so a spectrum can
be watched while the gates move). While the panel works, ``busy()`` is True: the dashboard then
counts it as a measurement, and no sweep begins (manual_moves.panel_moving).

The Keysight's current is read about every second (LIVE_S): by LiveWorker while the panel is open
and idle, and between the steps of a move (since 2 Dec 2026; before, only Read and the end of an
action read it). A channel that is off is never measured, as the Keysight can switch an output on
to measure it (read_live).
"""
import contextlib
import time

from PyQt6 import QtCore, QtWidgets

import channel_limits as cl
import manual_moves
import measurement_setup
from dgs_gate_outputs import DacGateChannel, dac_number, find_dac, is_dac_output
from gate_safety import GATE_CURRENT_COMPLIANCE_A, GateRampCancelled
from measurements.Dual_gate_sweep_gui import ScientificDoubleSpinBox
from measurements.setup_window import ERROR_COLOR, hub
from sweep_variables import VALUE_LIMIT

REFRESH_MS = 500
LIVE_S = 1.0          # the Keysight's current is read about this often: idle, and during moves
SETTLE_S = 0.1        # lets a status query that is under way finish before the first command
CHANGED_V = 1e-3      # an output this far from where the panel showed it was changed elsewhere
DEFAULT_STEP_V = 0.01
HINT = ("Type a value and press Enter, or use − and +. The other variables keep their values. "
        "Several edited rows move together with Go to all.")
EDITED_STYLE = "background-color: #fef3c7; color: #0f172a;"
ON_STYLE = "background-color: #10b981; color: white; font-weight: bold;"


def output_channel(station, output):
    """The channel that drives ``output``; a DAC output ramps at the Measurement setup's rate."""
    if is_dac_output(output):
        return DacGateChannel(find_dac(station), dac_number(output), 1, measurement_setup.ramp_rate(output))
    smu = getattr(station, "smu", None)
    if smu is None:
        raise RuntimeError("The Keysight is not initialized. Connect it in the Device Manager.")
    return getattr(smu, f"ch{output.partition(':')[2]}")


def error_text(exc):
    """The message alone: QCoDeS appends which parameter was set."""
    return exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc) or type(exc).__name__


def release_keysight(station):
    try:
        station.smu.return_to_local()
    except Exception:
        pass


def read_outputs(station, outputs):
    """{output: {"setpoint", "mode", "on", "current", "measured_v", "measured_i", "error"}}, asked
    from the instruments now (mode, on, current and the measured values: Keysight only)."""
    readings = {}
    for output in outputs:
        reading = {"setpoint": None, "error": ""}
        try:
            channel = output_channel(station, output)
            if not is_dac_output(output):
                reading["mode"], reading["on"] = channel.source_mode(), bool(channel.output())
                if reading["mode"] == "CURR":
                    reading["current"] = float(channel.curr())
                if reading["on"]:
                    reading["measured_v"] = float(channel.measure_volt())
                    reading["measured_i"] = float(channel.measure_curr())
            reading["setpoint"] = float(channel.volt())
            cl.note_setpoint(output, reading["setpoint"])
        except Exception as exc:
            reading["error"] = error_text(exc)
        readings[output] = reading
    if any(not is_dac_output(output) for output in readings):
        release_keysight(station)
    return readings


def keysight_lock(station):
    """The Keysight's own command lock, or none (no Keysight)."""
    return getattr(getattr(station, "smu", None), "_lock", None) or contextlib.nullcontext()


def read_live(station, outputs, halted=lambda: False):
    """{output: {"on", "measured_v", "measured_i"} or {"error"}} of the Keysight ``outputs`` now, for
    the live readout; it stops early once ``halted()``. A channel that is off is not measured: the
    Keysight can switch an output on to measure it. Its own lock is held from reading the switch to
    the measurement, so that Off cannot come in between."""
    readings = {}
    for output in outputs:
        if halted():
            break
        try:
            channel = output_channel(station, output)
            with keysight_lock(station):
                reading = {"on": bool(channel.output())}
                if reading["on"]:
                    reading["measured_v"] = float(channel.measure_volt())
                    reading["measured_i"] = float(channel.measure_curr())
        except Exception as exc:
            reading = {"error": error_text(exc)}
        readings[output] = reading
    return readings


def move_outputs(worker, station, start, moves):
    """Run a planned move, once every output is where the plan took it from, in voltage mode."""
    for output, expected in start.items():
        channel, name = worker.channels[output], cl.OUTPUT_NAMES[output]
        if not is_dac_output(output) and channel.source_mode() != "VOLT":
            raise RuntimeError(f"{name} sources a current. Set it to voltage mode first. Nothing was moved.")
        actual = float(channel.volt())
        cl.note_setpoint(output, actual)
        if abs(actual - expected) > CHANGED_V:
            raise RuntimeError(f"{name} is at {actual:+.4f} V, not at {expected:+.4f} V as shown here: it was "
                               "changed elsewhere. Nothing was moved. Check the values and try again.")
    for output, value in moves:
        worker.check_stopped()
        # The driver calls step_done after each of its small steps (a ramp of one output is one move).
        worker.channels[output].set_r.volt(value, callback=worker.step_done)


class GateWorker(QtCore.QThread):
    """Runs one action in the background and keeps how it ended. ``channels`` ({output: channel})
    are the outputs it may ramp; Stop stops their ramps at the last step. ``live()``, if given,
    reads the Keysight's current between the steps of a move, about every LIVE_S (live_read)."""
    live_read = QtCore.pyqtSignal(object, float)

    def __init__(self, action, channels, readback, live=None, parent=None):
        super().__init__(parent)
        self.action, self.channels, self.readback, self.live = action, dict(channels), readback, live
        self.stopped = False
        self.outcome, self.message, self.readings = "", "", {}
        self._last_live = time.monotonic()
        for channel in self.channels.values():
            channel.ramp_stop_requested = False

    def step_done(self, _value=None):
        """After each step of a move: the Keysight's current, if the last reading is LIVE_S old."""
        if self.live is None or time.monotonic() - self._last_live < LIVE_S:
            return
        self._last_live = started = time.monotonic()
        self.live_read.emit(self.live(), started)

    def stop(self):
        self.stopped = True
        for channel in self.channels.values():
            channel.ramp_stop_requested = True

    def check_stopped(self):
        if self.stopped:
            raise GateRampCancelled("Stopped.")

    def run(self):
        try:
            time.sleep(SETTLE_S)
            self.check_stopped()
            self.action(self)
            self.outcome = "done"
        except GateRampCancelled:
            self.outcome = "stopped"
        except Exception as exc:
            self.outcome, self.message = "error", error_text(exc)
        # What the outputs do now, also after a stop or an error; read_outputs never raises.
        self.readings = self.readback()


class LiveWorker(QtCore.QThread):
    """Reads the Keysight channels in ``outputs`` about every LIVE_S (read_live), while the panel
    lets it: open, and nothing moves or measures (``resume``). Like the tabs' status pollers it
    skips reads while a ramp or a measurement pauses them (``station.live_status_paused``), and the
    dashboard stops it while instruments are connected, then starts it again."""
    updated = QtCore.pyqtSignal(object, float)

    def __init__(self, station, parent=None):
        super().__init__(parent)
        self.station = station
        self.outputs = ()
        self._stop_requested = False
        self._is_paused = True  # the panel resumes it
        self._actively_polling = False

    def stop(self):
        self._stop_requested = True

    def pause(self, wait=True):
        """No more reads. With ``wait``, a read under way ends first (at most about a second)."""
        self._is_paused = True
        deadline = time.monotonic() + 1.0
        while wait and self._actively_polling and time.monotonic() < deadline:
            time.sleep(0.01)

    def resume(self):
        self._is_paused = False

    def halted(self):
        return self._stop_requested or self._is_paused or bool(getattr(self.station, "live_status_paused", False))

    def run(self):
        while not self._stop_requested:
            # Flagged before the check: pause() then either sees it or the read sees the pause.
            self._actively_polling = True
            try:
                outputs = self.outputs
                if outputs and not self.halted():
                    started = time.monotonic()
                    readings = read_live(self.station, outputs, self.halted)
                    if not self.halted():
                        self.updated.emit(readings, started)
            finally:
                self._actively_polling = False
            for _ in range(max(1, round(LIVE_S / 0.05))):
                if self._stop_requested:
                    break
                self.msleep(50)


class TypedBox(ScientificDoubleSpinBox):
    """A number box that keeps the text typed into it until it is used. Qt puts back the last
    value when it cannot read the text; here such text is refused, so nothing moves to a number
    nobody entered. Nothing is read, or reformatted, while typing."""
    edited = QtCore.pyqtSignal()

    def __init__(self, decimals, low, high, step, suffix):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setSuffix(suffix)
        self.setKeyboardTracking(False)
        self.typed = None
        self.lineEdit().textEdited.connect(self._on_text)
        self.valueChanged.connect(self._on_value)

    def _on_text(self, text):
        self.typed = text
        self.edited.emit()

    def _on_value(self, _value):  # the arrows, or the typed number taken over: it is in value()
        self.typed = None
        self.edited.emit()

    def show_value(self, value):
        """Show ``value`` in place of anything typed; not an edit."""
        self.typed = None
        with QtCore.QSignalBlocker(self):
            self.setValue(value)

    def requested(self):
        """The number to use. Raises ValueError when the typed text is no number in the range."""
        if self.typed is None:
            return float(self.value())
        value, text = self.number_from_text(self.typed), self.number_text(self.typed)
        unit = self.suffix().strip()
        if value is None:
            raise ValueError(f'"{text}" is not a number. Type for example 0.5, 5e-3 or 5 m{unit}.')
        if not self.minimum() <= value <= self.maximum():
            raise ValueError(f"{text} is outside {self.minimum():g} to {self.maximum():g} {unit}.")
        return round(value, self.decimals())


def short_text(text, length=12):
    return text if len(text) <= length else text[:length - 1] + "…"


def volts_now(value):
    text = f"{value:+.4f} V"
    return text.replace("-", "+") if float(f"{value:.4f}") == 0 else text


class GateRow:
    """One variable or output: its name, its value now, the value to set, Go, − and +."""

    def __init__(self, panel, layout, name, low, high, tooltip, step, label=""):
        self.panel, self.name, self.step = panel, name, step
        self.edited = False
        self.label = QtWidgets.QLabel(f"{name} ({short_text(label)})" if label else name)
        self.label.setToolTip(tooltip)
        self.now = QtWidgets.QLabel("—")
        self.now.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.box = TypedBox(4, low, high, 0.01, " V")
        self.box.setToolTip(tooltip)
        self.go = QtWidgets.QPushButton("Go")
        self.minus, self.plus = QtWidgets.QPushButton("−"), QtWidgets.QPushButton("+")
        self.minus.setToolTip(f"Lower {name} by the step, from where it is now.")
        self.plus.setToolTip(f"Raise {name} by the step, from where it is now.")
        for button, width in ((self.go, 44), (self.minus, 30), (self.plus, 30)):
            button.setFixedWidth(width)
        row = layout.rowCount()
        for column, widget in enumerate((self.label, self.now, self.box, self.go, self.minus, self.plus)):
            layout.addWidget(widget, row, column)
        self.box.edited.connect(self.mark_edited)
        self.box.lineEdit().returnPressed.connect(lambda: panel.go([self]))
        self.go.clicked.connect(lambda: panel.go([self]))
        self.minus.clicked.connect(lambda: panel.nudge(self, -1))
        self.plus.clicked.connect(lambda: panel.nudge(self, +1))

    def requested(self):
        try:
            return self.box.requested()
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from None

    def mark_edited(self):
        if not self.edited:
            self.edited = True
            self.box.setStyleSheet(EDITED_STYLE)
        self.panel.update_preview()

    def follow(self, value):
        """Show the present value; an edited row keeps what was typed."""
        self.now.setText("—" if value is None else volts_now(value))
        if not self.edited and value is not None:
            self.box.show_value(value)

    def clear_edit(self):
        self.edited = False
        self.box.setStyleSheet("")


class KeysightRow(QtWidgets.QWidget):
    """One Keysight channel: its output switch, its source mode, its readback, and in current
    mode the current it sources."""

    def __init__(self, panel, output):
        super().__init__()
        self.panel, self.output, self.reading = panel, output, {}
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel(cl.SHORT_NAMES[output]), 0, 0)
        self.power = QtWidgets.QPushButton("?")
        self.power.setFixedWidth(52)
        self.power.setToolTip("Switch the output. On ramps from 0 V to the set voltage; off is immediate, "
                              "also during a move.")
        layout.addWidget(self.power, 0, 1)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Voltage", "VOLT")
        self.mode.addItem("Current", "CURR")
        self.mode.setToolTip("What the channel sources. It changes only while the output is off.")
        layout.addWidget(self.mode, 0, 2)
        self.measured = QtWidgets.QLabel("")
        self.measured.setWordWrap(True)
        self.measured.setToolTip("Measured voltage and current while the output is on: read about every "
                                 "second while this panel is open and nothing else uses the Keysight, "
                                 "also during a move.")
        layout.addWidget(self.measured, 0, 3)
        layout.setColumnStretch(3, 1)
        self.current_row = QtWidgets.QWidget()
        current = QtWidgets.QHBoxLayout(self.current_row)
        current.setContentsMargins(0, 0, 0, 0)
        current.addWidget(QtWidgets.QLabel("Source"))
        limit = GATE_CURRENT_COMPLIANCE_A * 1e9
        self.current = TypedBox(3, -limit, limit, 1.0, " nA")
        current.addWidget(self.current)
        self.set_current = QtWidgets.QPushButton("Set")
        current.addWidget(self.set_current)
        current.addStretch(1)
        layout.addWidget(self.current_row, 1, 1, 1, 3)
        self.current_row.hide()
        self.power.clicked.connect(lambda: panel.switch(self))
        self.mode.activated.connect(lambda _index: panel.change_mode(self))
        self.set_current.clicked.connect(lambda: panel.ramp_current(self))

    def show_reading(self, reading):
        self.reading = dict(reading)
        on, mode = reading.get("on"), reading.get("mode")
        self.power.setText("?" if on is None else "ON" if on else "OFF")
        self.power.setStyleSheet(ON_STYLE if on else "")
        with QtCore.QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(max(0, self.mode.findData(mode)))
        self.current_row.setVisible(mode == "CURR")
        if reading.get("current") is not None and self.current.typed is None:
            self.current.show_value(reading["current"] * 1e9)
        if reading.get("error"):
            self.measured.setText(reading["error"])
            self.measured.setStyleSheet(f"color: {ERROR_COLOR};")
            return
        self.measured.setStyleSheet("")
        self.measured.setText(f"{volts_now(reading['measured_v'])}, {reading['measured_i'] * 1e9:.4g} nA"
                              if "measured_v" in reading else "")


class GatesPanel(QtWidgets.QWidget):
    """See the module's description. ``locked()`` returns why nothing may move now, or ''."""
    activity_changed = QtCore.pyqtSignal()

    def __init__(self, station, locked=lambda: "", parent=None):
        super().__init__(parent)
        self.station, self.locked = station, locked
        self.worker = None
        self.live_worker = None  # started when the panel is first shown
        self._live_since = 0.0   # live readings taken before this time.monotonic() are out of date
        self._shut_down = False
        self._read_done = False  # Read ran since the start or since instruments changed
        self.last_outcome = ""
        self.readings = {}
        self._lock_text = ""
        self.rows, self.keysight_rows = [], {}
        self._move_rows, self._text, self._was_paused = (), "", False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        buttons = QtWidgets.QHBoxLayout()
        self.read_button = QtWidgets.QPushButton("Read")
        self.read_button.setToolTip("Read every output from the instruments, and the Keysight's current.")
        self.go_all_button = QtWidgets.QPushButton("Go to all")
        self.go_all_button.setToolTip("Move all edited rows together, along one straight line.")
        self.reset_button = QtWidgets.QPushButton("Clear")
        self.reset_button.setToolTip("Forget the typed values: the rows show the present ones again.")
        self.zero_button = QtWidgets.QPushButton("All to 0 V")
        self.zero_button.setToolTip("Move every output whose voltage is known to 0 V, together. A Keysight "
                                    "channel that sources a current stays as it is.")
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setObjectName("gates_stop")
        self.stop_button.setToolTip("Stop the move. The outputs stay at their last values.")
        for button in (self.read_button, self.go_all_button, self.reset_button, self.zero_button,
                       self.stop_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.preview = QtWidgets.QLabel(HINT)
        self.status = QtWidgets.QLabel("")
        for label in (self.preview, self.status):
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(label)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        layout.addWidget(self.scroll, 1)
        self.setMinimumWidth(430)

        self.read_button.clicked.connect(self.read)
        self.go_all_button.clicked.connect(lambda: self.go(self.edited_rows()))
        self.reset_button.clicked.connect(self.clear_edits)
        self.zero_button.clicked.connect(self.all_to_zero)
        self.stop_button.clicked.connect(self.stop)
        hub().changed.connect(self.rebuild)
        self.rebuild()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self._on_timer)
        self.timer.start()

    # -- contents --------------------------------------------------------------
    def outputs(self):
        """The outputs whose instrument is there."""
        return tuple(output for output in cl.OUTPUTS
                     if getattr(self.station, cl.instrument_of(output), None) is not None)

    def rebuild(self):
        """Make the rows for the setup's variables and the outputs there are; typed values stay."""
        typed = {row.name: (row.box.typed, row.box.value()) for row in self.rows if row.edited}
        steps = {title: box.value() for title, box in getattr(self, "step_boxes", {}).items()}
        variables, limits, outputs = measurement_setup.variables(), measurement_setup.limits(), self.outputs()
        content = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        self.rows, self.step_boxes = [], {}
        # A variable with an output whose instrument is missing cannot be set.
        names = [variable.name for variable in variables if set(variable.outputs) <= set(outputs)]
        grid = self._section(column, "Sweep variables", steps)
        for name in names:
            self.rows.append(GateRow(self, grid, name, -VALUE_LIMIT, VALUE_LIMIT,
                                     variables.get(name).text(), self.step_boxes["Sweep variables"]))
        if not names:
            hint = QtWidgets.QLabel("Define variables such as n0 and p0 in the Measurement setup.")
            hint.setWordWrap(True)
            grid.addWidget(hint, grid.rowCount(), 0, 1, 6)
        grid = self._section(column, "Outputs", steps)
        for output in outputs:
            span = cl.output_range(output)
            self.rows.append(GateRow(
                self, grid, cl.SHORT_NAMES[output], -span, span,
                f"{limits.name(output)}: {limits.window_text(output)}, ramps at "
                f"{measurement_setup.ramp_rate(output):g} V/s (Measurement setup).", self.step_boxes["Outputs"],
                label=limits.label(output)))
        keysight = [output for output in outputs if not is_dac_output(output)]
        self.keysight_rows = {}
        if keysight:
            box = QtWidgets.QGroupBox("Keysight outputs")
            inner = QtWidgets.QVBoxLayout(box)
            for output in keysight:
                self.keysight_rows[output] = KeysightRow(self, output)
                self.keysight_rows[output].show_reading(self.readings.get(output, {}))
                inner.addWidget(self.keysight_rows[output])
            column.addWidget(box)
        column.addStretch(1)
        self.scroll.setWidget(content)  # deletes the previous rows
        for row in self.rows:
            if row.name in typed:
                text, value = typed[row.name]
                row.box.show_value(value)
                if text is not None:
                    row.box.lineEdit().setText(text)
                    row.box.typed = text
                row.mark_edited()
        self.refresh()

    def _section(self, column, title, steps):
        box = QtWidgets.QGroupBox(title)
        inner = QtWidgets.QVBoxLayout(box)
        step_row = QtWidgets.QHBoxLayout()
        step_row.addStretch(1)
        step_row.addWidget(QtWidgets.QLabel("Step of − and +"))
        step = ScientificDoubleSpinBox()
        step.setDecimals(4)
        step.setRange(0.0001, 1.0)
        step.setSingleStep(0.01)
        step.setSuffix(" V")
        step.setKeyboardTracking(False)
        step.setValue(steps.get(title, DEFAULT_STEP_V))
        step_row.addWidget(step)
        inner.addLayout(step_row)
        self.step_boxes[title] = step
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(6)
        for number, text in enumerate(("", "Now", "Set to")):
            label = QtWidgets.QLabel(text)
            label.setStyleSheet("font-size: 11px;")
            grid.addWidget(label, 0, number)
        grid.setColumnStretch(2, 1)
        inner.addLayout(grid)
        column.addWidget(box)
        return grid

    def on_devices_changed(self):
        """After instruments were connected or replaced: what was read before no longer counts."""
        self.readings = {}
        self._live_since = time.monotonic()
        self._read_done = False
        self.rebuild()

    # -- state -----------------------------------------------------------------
    def busy(self):
        return self.worker is not None

    def present(self):
        """{output: V} of the outputs whose voltage is known; not of one that sources a current."""
        outputs = [output for output in self.outputs() if self.readings.get(output, {}).get("mode") != "CURR"]
        return cl.known_setpoints(outputs)

    def edited_rows(self):
        return [row for row in self.rows if row.edited]

    def clear_edits(self):
        for row in self.rows:
            row.clear_edit()
        self.refresh()

    def _on_timer(self):
        if self.isVisible():
            self.refresh()
        else:
            self._update_live()

    def showEvent(self, event):
        super().showEvent(event)
        if self.live_worker is None and not self._shut_down:
            self.live_worker = LiveWorker(self.station, parent=self)
            self.live_worker.updated.connect(self.show_live)
            self.live_worker.start()
        self.refresh()
        if not self.busy() and not self.locked() and not self._read_done:
            # Where the outputs are, and the Keysight's switches, once the panel is first opened.
            QtCore.QTimer.singleShot(0, self._first_read)

    def hideEvent(self, event):
        super().hideEvent(event)
        self._update_live()

    def _update_live(self):
        """The live readout runs while the panel is open and idle, and nothing else may move."""
        worker = self.live_worker
        if worker is None:
            return
        worker.outputs = tuple(self.keysight_rows)
        if self.isVisible() and not self.busy() and not self.locked():
            worker.resume()
        else:
            worker.pause(wait=False)

    def show_live(self, readings, started=None):
        """Show what a live read found (switch, measured voltage and current); the rest of what was
        read stays. A read that began before a switch, a move or new instruments is out of date."""
        if started is not None and started < self._live_since:
            return
        switched = False
        for output, live in readings.items():
            row = self.keysight_rows.get(output)
            if row is None:
                continue
            reading = dict(self.readings.get(output, {}))
            reading.pop("measured_v", None), reading.pop("measured_i", None)
            if live.get("error"):
                reading["error"] = live["error"]
            else:
                reading.pop("error", None)
                switched |= reading.get("on") != live["on"]
                reading.update(live)
            self.readings[output] = reading
            row.show_reading(reading)
        if switched:
            self.refresh()

    def _first_read(self):
        # Not "nothing read yet": the live readout may already have read the Keysight's switches.
        if not self._read_done and not self.busy() and not self.locked():
            self.read()

    def refresh(self):
        present, variables = self.present(), measurement_setup.variables()
        for row in self.rows:
            variable = variables.get(row.name)
            known = variable is not None and all(output in present for output in variable.outputs)
            row.follow(float(variable.value(present)) if known else None)
        reason, busy = self.locked(), self.busy()
        idle = not reason and not busy
        for row in self.rows:
            for button in (row.go, row.minus, row.plus):
                button.setEnabled(idle)
        for button in (self.read_button, self.zero_button):
            button.setEnabled(idle)
        for keysight in self.keysight_rows.values():
            # OFF stays available during a move; everything else waits for it.
            keysight.power.setEnabled(not reason and (idle or bool(keysight.reading.get("on"))))
            for widget in (keysight.mode, keysight.current, keysight.set_current):
                widget.setEnabled(idle)
        self.stop_button.setEnabled(busy)
        if reason != self._lock_text:
            if reason:
                self.say(reason)
            elif self.status.text() == self._lock_text:
                self.say("")
            self._lock_text = reason
        self.update_preview()
        self._update_live()

    def say(self, text, error=False):
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {ERROR_COLOR}; font-weight: bold;" if error else "")

    # -- plans -----------------------------------------------------------------
    def plan(self, requests):
        """(text, present, targets, moves) of the move that sets ``requests`` ({name: value})."""
        variables, limits, present = measurement_setup.variables(), measurement_setup.limits(), self.present()
        targets, held = manual_moves.plan(variables, present, requests, self.outputs())
        manual_moves.check(limits, present, targets)
        return (manual_moves.describe(variables, requests, targets, held), present, targets,
                manual_moves.writes(limits, present, targets))

    def update_preview(self):
        rows = self.edited_rows()
        self.reset_button.setEnabled(bool(rows))
        valid = False
        if not rows:
            self.preview.setText(HINT)
            self.preview.setStyleSheet("")
        else:
            try:
                text, present, targets, _moves = self.plan({row.name: row.requested() for row in rows})
            except (ValueError, RuntimeError) as exc:
                self.preview.setText(str(exc))
                self.preview.setStyleSheet(f"color: {ERROR_COLOR};")
            else:
                valid = True
                seconds = manual_moves.duration(present, targets, measurement_setup.ramp_rates())
                self.preview.setText(("Go to all: " if len(rows) > 1 else "") + text
                                     + (f" (about {seconds:.0f} s)" if seconds >= 1 else ""))
                self.preview.setStyleSheet("")
        self.go_all_button.setEnabled(valid and not self.busy() and not self.locked())

    # -- actions ---------------------------------------------------------------
    def _start(self, text, action, outputs=(), read=None, rows=()):
        """Run ``action(worker)`` in the background. Afterwards ``read`` outputs are read (default:
        the Keysight channels among ``outputs``). Returns False when nothing may run now."""
        reason = self.locked()
        if reason or self.busy():
            self.say(reason or "Wait until the present action is done, or press Stop.", error=True)
            return False
        try:
            channels = {output: output_channel(self.station, output) for output in outputs}
        except Exception as exc:
            self.say(str(exc), error=True)
            return False
        if read is None:
            read = [output for output in outputs if not is_dac_output(output)]
        read, station, keysight = tuple(read), self.station, tuple(self.keysight_rows)
        self._move_rows, self._text = tuple(rows), text
        self.say(f"{text} …")
        self.worker = worker = GateWorker(action, channels, lambda: read_outputs(station, read),
                                          live=lambda: read_live(station, keysight), parent=self)
        worker.live_read.connect(self.show_live)
        worker.finished.connect(self._on_finished)
        # As for every ramp: no status query runs next to it. busy() is True already, so the
        # dashboard pauses its pollers now; the worker first lets a query under way finish.
        self._was_paused = bool(getattr(station, "live_status_paused", False))
        station.live_status_paused = True
        if self.live_worker is not None:
            self.live_worker.pause()  # its read under way ends first
        self._live_since = time.monotonic()
        self.activity_changed.emit()
        worker.start()
        self.refresh()
        return True

    def _on_finished(self):
        worker = self.worker
        if worker is None:
            return
        worker.wait(2000)
        self.worker = None
        self.station.live_status_paused = self._was_paused
        self.last_outcome = worker.outcome
        for output, reading in worker.readings.items():
            self.readings[output] = reading
            if output in self.keysight_rows:
                self.keysight_rows[output].show_reading(reading)
        if worker.outcome == "done":
            for row in self._move_rows:
                row.clear_edit()
            failed = [f"{cl.SHORT_NAMES[output]}: {reading['error']}"
                      for output, reading in worker.readings.items() if reading.get("error")]
            self.say("; ".join(failed) if failed else f"{self._text}: done.", error=bool(failed))
        elif worker.outcome == "stopped":
            self.say(f"{self._text}: stopped. The outputs stay at their last values.")
        else:
            self.say(f"{self._text}: {worker.message}", error=True)
        print(f"Gates panel: {self.status.text()}")  # also in the application log
        self.refresh()
        self.activity_changed.emit()
        for row in self._move_rows:
            if row in self.rows and row.box.hasFocus():
                row.box.selectAll()  # ready for the next value
        worker.deleteLater()

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.say("Stopping …")

    def read(self):
        outputs = self.outputs()
        started = self._start("Read", lambda worker: None, read=outputs)
        self._read_done = self._read_done or started
        return started

    def move(self, requests, rows=()):
        """Set ``requests`` ({variable or output: value}) together; True when the move started."""
        if self.locked() or self.busy():
            return self._start("Move", lambda worker: None)
        try:
            text, present, targets, moves = self.plan(requests)
            measurement_setup.require_confirmed(targets)
        except (ValueError, RuntimeError) as exc:
            self.say(str(exc), error=True)
            return False
        return self._move(text, present, targets, moves, rows)

    def _move(self, text, present, targets, moves, rows=()):
        if not moves:
            for row in rows:
                row.clear_edit()
            self.say("The outputs are already there.")
            self.refresh()
            return False
        station, start = self.station, {output: present[output] for output in targets}
        return self._start(text, lambda worker: move_outputs(worker, station, start, moves),
                           outputs=tuple(targets), rows=rows)

    def go(self, rows):
        rows = [row for row in rows if row in self.rows]
        if not rows:
            return False
        try:
            requests = {row.name: row.requested() for row in rows}
        except ValueError as exc:
            self.say(str(exc), error=True)
            return False
        return self.move(requests, rows)

    def nudge(self, row, sign):
        present, variable = self.present(), measurement_setup.variables().get(row.name)
        if variable is None or any(output not in present for output in variable.outputs):
            self.say(f"Where {row.name} is now is not known. Read the outputs first.", error=True)
            return False
        # From the shown value (four decimals), so that repeated nudges stay on a round grid.
        target = round(float(variable.value(present)), 4) + sign * row.step.value()
        return self.move({row.name: round(target, 4)}, [row])

    def all_to_zero(self):
        present, limits = self.present(), measurement_setup.limits()
        if not present:
            self.say("No output's voltage is known. Read the outputs first.", error=True)
            return False
        # No confirmed limits are needed: moving toward 0 V is always allowed.
        targets = dict.fromkeys(present, 0.0)
        try:
            manual_moves.check(limits, present, targets)
            moves = manual_moves.writes(limits, present, targets)
        except (ValueError, RuntimeError) as exc:
            self.say(str(exc), error=True)
            return False
        return self._move("All outputs to 0 V", present, targets, moves)

    # -- the Keysight's switches and source modes --------------------------------
    def switch(self, keysight):
        output, name = keysight.output, cl.SHORT_NAMES[keysight.output]
        if keysight.reading.get("on"):
            if self.locked():
                return self.say(self.locked(), error=True)
            # OFF is immediate, also during a move: it stops the channel's ramp.
            try:
                if self.worker is not None:
                    self.worker.stop()
                output_channel(self.station, output).output(False)
            except Exception as exc:
                return self.say(f"{name} could not be switched off: {exc}", error=True)
            self._live_since = time.monotonic()  # a live read from before would show it on again
            reading = {**keysight.reading, "on": False}
            reading.pop("measured_v", None), reading.pop("measured_i", None)
            self.readings[output] = reading
            keysight.show_reading(reading)
            self.say(f"{name} is off.")
            return self.refresh()

        def switch_on(worker):
            channel = worker.channels[output]
            if channel.source_mode() == "VOLT":
                # Switching on ramps to the set voltage: check it before anything is switched.
                fixed = {key: value for key, value in cl.known_setpoints(read=True).items() if key != output}
                measurement_setup.limits().check({output: float(channel.volt())}, fixed=fixed,
                                                 context=f"{name} stays off")
            channel.output(True)

        try:
            measurement_setup.require_confirmed([output])
        except RuntimeError as exc:
            return self.say(str(exc), error=True)
        return self._start(f"Switch {name} on", switch_on, outputs=[output])

    def change_mode(self, keysight):
        output, mode = keysight.output, keysight.mode.currentData()
        if mode == keysight.reading.get("mode"):
            return False
        # The driver refuses it while the output is on; the readback shows the mode it has.
        started = self._start(f"{cl.SHORT_NAMES[output]}: source a {keysight.mode.currentText().lower()}",
                              lambda worker: worker.channels[output].source_mode(mode), outputs=[output])
        if not started:
            keysight.show_reading(keysight.reading)
        return started

    def ramp_current(self, keysight):
        output = keysight.output
        try:
            value = keysight.current.requested() * 1e-9
        except ValueError as exc:
            return self.say(f"{cl.SHORT_NAMES[output]}: {exc}", error=True)
        keysight.current.show_value(value * 1e9)

        def ramp(worker):
            channel = worker.channels[output]
            if channel.source_mode() != "CURR":
                raise RuntimeError(f"{cl.OUTPUT_NAMES[output]} sources a voltage. Nothing was changed.")
            channel.set_r.curr(value, callback=worker.step_done)

        return self._start(f"{cl.SHORT_NAMES[output]} to {value * 1e9:g} nA", ramp, outputs=[output])

    # -- closing ---------------------------------------------------------------
    def shutdown(self):
        """Stop refreshing and reading; the dashboard has already waited for a running move."""
        self._shut_down = True
        self.timer.stop()
        try:
            hub().changed.disconnect(self.rebuild)
        except TypeError:
            pass  # already disconnected
        if self.live_worker is not None:
            self.live_worker.stop()
            self.live_worker.wait(3000)
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
