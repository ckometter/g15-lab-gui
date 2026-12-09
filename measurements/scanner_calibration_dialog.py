"""Calibrate (Dashboard): the scanner's µm per V from two marks on a feature of known length.

Move the scanner onto one end of a feature whose length is known (a marker, an edge, a flake of
known width) and press Mark A; move it onto the other end and press Mark B; type the length.
Marks along X only give X's µm per V, along Y only Y's; with one factor for both axes they may
lie in any direction. "Use in the Measurement setup…" opens the setup with it filled in, and only
its "Use these settings" keeps it (setup_window.hub().scanner_calibration_proposed). Nothing here
moves the scanner: the marks are the offsets read back when they are pressed.
"""
import math

from PyQt6 import QtCore, QtWidgets

import measurement_setup as ms
from measurements.setup_window import hub
from scanner_frame import FACTOR_DECIMALS, FACTOR_RANGE, ScannerCalibration

MIN_SEPARATION_V = 0.01  # marks closer than this along what they measure give no factor
OFF_AXIS_SHARE = 0.02    # marks for one axis that are further off it than this get a warning
USES = (("x", "X"), ("y", "Y"), ("xy", "X and Y (one factor)"))
ERROR_COLOR = "#b91c1c"
WARNING_COLOR = "#b45309"


def calibration_from_marks(mark_a, mark_b, length_um, use, current):
    """(ScannerCalibration, note, warning) from marks A and B ((X, Y) in V) ``length_um`` apart.

    ``use``: 'x' or 'y' (the marks lie along that axis), or 'xy' (one factor for both, the marks
    in any direction). An axis it does not measure keeps ``current``'s factor, or takes the same
    one when there is none yet. ValueError when the marks and length give no factor."""
    if mark_a is None or mark_b is None:
        raise ValueError("Mark A and B first.")
    if not math.isfinite(length_um) or length_um <= 0:
        raise ValueError("Type the length between A and B in µm.")
    dx, dy = mark_b[0] - mark_a[0], mark_b[1] - mark_a[1]
    moved = {"x": abs(dx), "y": abs(dy), "xy": math.hypot(dx, dy)}[use]
    name = {"x": "X", "y": "Y", "xy": "X and Y"}[use]
    if moved < MIN_SEPARATION_V:
        raise ValueError(f"A and B are {moved:.4f} V apart along {name}: move the scanner across the feature "
                         "between the marks.")
    factor = length_um / moved
    low, high = FACTOR_RANGE
    if not low <= factor <= high:
        raise ValueError(f"{length_um:g} µm over {moved:.4f} V is {factor:.3g} µm/V, outside {low:g} to "
                         f"{high:g} µm/V: check the marks and the length.")
    factor = round(factor, FACTOR_DECIMALS)
    note = (f"Calibrate in the Dashboard: {length_um:g} µm between A (X {mark_a[0]:.3f} V, Y {mark_a[1]:.3f} V) "
            f"and B (X {mark_b[0]:.3f} V, Y {mark_b[1]:.3f} V) gives {factor:g} µm/V for {name}.")
    warning = ""
    if use == "xy":
        x_factor = y_factor = factor
        note += " One factor assumes X and Y move the same per volt."
    else:
        other = abs(dy) if use == "x" else abs(dx)
        if other > max(OFF_AXIS_SHARE * moved, MIN_SEPARATION_V):
            other_name = "Y" if use == "x" else "X"
            warning = (f"B is also {other:.3f} V off A in {other_name}, so the {length_um:g} µm do not lie "
                       f"along {name} alone. Mark A and B along {name} only, or use one factor for both.")
        if current.calibrated:
            x_factor = factor if use == "x" else current.x_um_per_V
            y_factor = factor if use == "y" else current.y_um_per_V
        else:
            x_factor = y_factor = factor
            other_name = "Y" if use == "x" else "X"
            note += f" {other_name} had none, so it takes the same; calibrate {other_name} too if it differs."
    note += " Check it, then press Use these settings to keep it."
    return ScannerCalibration(x_factor, y_factor), note, warning


class ScannerCalibrationDialog(QtWidgets.QDialog):
    """Mark A, Mark B, the length between them and the axis it calibrates. ``tab``: the
    Dashboard's PositionTab (scanner_position_now(), calibration_marks, scanner_calibration)."""

    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.setWindowTitle("Calibrate the scanner's µm per V")
        self.setModal(False)  # the scanner moves between the marks with the Dashboard's controls
        self.setWindowFlag(QtCore.Qt.WindowType.Tool, True)
        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "1. Move the scanner onto one end of a feature of known length and press Mark A.\n"
            "2. Move it onto the other end and press Mark B: along X only for X's µm per V, along Y only "
            "for Y's, any direction for one factor for both.\n"
            "3. Type the length. Nothing here moves the scanner.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        grid = QtWidgets.QGridLayout()
        self.mark_buttons, self.mark_labels = {}, {}
        for row, name in enumerate(("A", "B")):
            button = QtWidgets.QPushButton(f"Mark {name}")
            button.setToolTip(f"Read the scanner's X and Y offsets now as {name}.")
            button.clicked.connect(lambda _checked=False, name=name: self.mark(name))
            label = QtWidgets.QLabel()
            grid.addWidget(button, row, 0)
            grid.addWidget(label, row, 1)
            self.mark_buttons[name], self.mark_labels[name] = button, label
        grid.addWidget(QtWidgets.QLabel("Length A to B"), 2, 0)
        self.length_box = QtWidgets.QDoubleSpinBox()
        self.length_box.setRange(0.0, 1e6)
        self.length_box.setDecimals(3)
        self.length_box.setSuffix(" µm")
        self.length_box.setKeyboardTracking(False)
        self.length_box.setToolTip("The known length of the feature between A and B.")
        self.length_box.valueChanged.connect(self.refresh)
        grid.addWidget(self.length_box, 2, 1)
        grid.addWidget(QtWidgets.QLabel("It calibrates"), 3, 0)
        self.use_combo = QtWidgets.QComboBox()
        for key, text in USES:
            self.use_combo.addItem(text, key)
        self.use_combo.currentIndexChanged.connect(self.refresh)
        grid.addWidget(self.use_combo, 3, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.result_label = QtWidgets.QLabel()
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)
        self.warning_label = QtWidgets.QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(f"color: {WARNING_COLOR};")
        layout.addWidget(self.warning_label)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        buttons = QtWidgets.QHBoxLayout()
        self.use_button = QtWidgets.QPushButton("Use in the Measurement setup…")
        self.use_button.setToolTip("Opens the Measurement setup with it filled in; only Use these settings keeps it.")
        self.use_button.clicked.connect(self.propose)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addStretch(1)
        buttons.addWidget(self.use_button)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        # Enter in the length box must not press a button: a QDialog clicks its default one, and
        # that was Mark A, which moved A onto the scanner's present spot.
        for button in (*self.mark_buttons.values(), self.use_button, close):
            button.setAutoDefault(False)
            button.setDefault(False)
        self.refresh()

    def use(self):
        return self.use_combo.currentData()

    def mark(self, name):
        try:
            self.tab.calibration_marks[name] = self.tab.scanner_position_now()
            self.status_label.setText("")
            self.status_label.setStyleSheet("")
        except RuntimeError as exc:
            self.status_label.setText(str(exc))
            self.status_label.setStyleSheet(f"color: {ERROR_COLOR};")
        self.refresh()

    def mark_text(self, mark):
        if mark is None:
            return "not marked"
        text = f"X {mark[0]:.3f} V, Y {mark[1]:.3f} V"
        calibration = self.tab.scanner_calibration_in_use()
        if calibration.calibrated:
            text += (f" ({float(calibration.to_unit('x', mark[0])):.4f} µm, "
                     f"{float(calibration.to_unit('y', mark[1])):.4f} µm)")
        return text

    def proposal(self):
        """(calibration, note, warning) from the marks; ValueError naming what is missing."""
        marks = self.tab.calibration_marks
        return calibration_from_marks(marks.get("A"), marks.get("B"), self.length_box.value(), self.use(),
                                      self.tab.scanner_calibration_in_use())

    def refresh(self, *args):
        if not hasattr(self, "status_label"):
            return  # still building the window
        for name, label in self.mark_labels.items():
            label.setText(self.mark_text(self.tab.calibration_marks.get(name)))
        now = self.tab.scanner_calibration_in_use()
        try:
            calibration, _note, warning = self.proposal()
        except ValueError as exc:
            self.result_label.setText(f"{exc} Now: {now.text()}.")
            self.warning_label.setText("")
            self.use_button.setEnabled(False)
            return
        self.result_label.setText(f"Gives {calibration.text()}. Now: {now.text()}.")
        self.warning_label.setText(warning)
        self.use_button.setEnabled(True)

    def propose(self):
        """The Measurement setup opens with it; the setup then says whether it was kept."""
        try:
            calibration, note, warning = self.proposal()
        except ValueError as exc:
            self.status_label.setText(str(exc))
            self.status_label.setStyleSheet(f"color: {ERROR_COLOR};")
            return
        hub().scanner_calibration_proposed.emit(calibration, note + (f" {warning}" if warning else ""))
        if ms.scanner_calibration() == calibration:
            self.status_label.setText(f"The Measurement setup keeps it: {calibration.text()}.")
            self.status_label.setStyleSheet("")
        else:
            self.status_label.setText("Not kept: the Measurement setup was cancelled, or cannot change while a "
                                      "measurement, the queue or a ramp runs.")
            self.status_label.setStyleSheet(f"color: {WARNING_COLOR};")
        self.refresh()
