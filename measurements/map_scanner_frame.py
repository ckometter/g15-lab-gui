"""The scanner part of the Vector Map and Scalar Map tabs (since 6 Dec 2026).

Their position axes ('position X', 'position Y') are typed in the Measurement setup's unit: µm
with its µm per V, V without one (scanner_frame.ScannerCalibration). An Angle in the Scan area
turns them about the Start point, from scanner +X towards +Y: the map's X runs along the angle
and its Y at 90° to it, and at 0° nothing changes. The worker checks every point's real X and Y
outputs before anything moves (scanner_safety.validate_map_scanner_targets); the plots keep the
scan's own axes, and a file records the angle, the unit and every point's scanner volts.

A new µm per V in the Measurement setup converts the position boxes through volts, so a scan
stays where it was on the scanner. value_storage keeps the unit the boxes were saved in.
"""
import math

import numpy as np
from PyQt6 import QtCore, QtWidgets

import measurement_setup as ms
from scanner_frame import (ANGLE_DECIMALS, ANGLE_LIMIT, POSITION_PARAMS, ScanFrame, ScannerCalibration,
                           angle_text, convert_positions, position_axis_label)

# The position boxes of each map axis: its start, end and pixel size.
POSITION_BOXES = {"x": ("x_start_spin", "x_end_spin", "pixel_x_spin"),
                  "y": ("y_start_spin", "y_end_spin", "pixel_y_spin")}
SETTING_KEYS = {"x": ("x_start", "x_end", "pixel_x"), "y": ("y_start", "y_end", "pixel_y")}


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def stored_angle(value):
    """A saved angle, or 0° when it is missing or not one."""
    return float(value) if _number(value) and abs(float(value)) <= ANGLE_LIMIT else 0.0


def stored_calibration(value):
    """A saved calibration ({} or the factors), or none when it cannot be read."""
    try:
        return ScannerCalibration.from_dict(value if isinstance(value, dict) else {})
    except ValueError:
        return ScannerCalibration()


def map_axis_unit(param, calibration):
    """The unit of a map axis: the scanner's for a position, T for B, V for the gates."""
    if param in POSITION_PARAMS:
        return calibration.unit
    return "T" if param == "B" else "V"


def converted_settings(settings, old, new):
    """Map settings (a queue entry, value_storage) whose position values were typed for
    calibration ``old``, for calibration ``new``: through volts, each with its own axis's factor."""
    settings = dict(settings)
    for map_axis, keys in SETTING_KEYS.items():
        axis = POSITION_PARAMS.get(settings.get(f"{map_axis}_param"))
        if axis is None:
            continue
        for key in keys:
            if _number(settings.get(key)):
                settings[key] = float(convert_positions(float(settings[key]), axis, old, new))
    return settings


class MapScannerFrame:
    """Mixin for PhotoluminescenceMapWindow and ScalarMapWindow: x_param_cb, y_param_cb, the
    Scan area's boxes (POSITION_BOXES, x_pts_spin, y_pts_spin) and sweep_worker."""

    def build_scan_angle(self, scan_layout, row, headers):
        """The Angle row (and a line saying what it does) at ``row`` of the Scan area grid;
        ``headers``: the X and Y column labels, which show each axis's unit."""
        self.scan_headers = dict(zip(("x", "y"), headers))
        self.scanner_calibration = ms.scanner_calibration()
        self.file_scanner_unit = None  # the Data plotter shows a file's unit
        label = QtWidgets.QLabel("Angle")
        label.setStyleSheet("font-weight: bold; color: #000000;")
        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(-ANGLE_LIMIT, ANGLE_LIMIT)
        self.angle_spin.setDecimals(ANGLE_DECIMALS)
        self.angle_spin.setSingleStep(15.0)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setKeyboardTracking(False)
        self.angle_spin.setToolTip(
            "Turns the position axes about the Start point, from scanner +X towards +Y: the map's X "
            "runs along this angle and its Y at 90° to it. 0°: along the scanner's X and Y, as "
            "before. Every point's X and Y outputs are checked against the scanner limits before "
            "anything moves.")
        scan_layout.addWidget(label, row, 0)
        scan_layout.addWidget(self.angle_spin, row, 1)
        self.scan_frame_label = QtWidgets.QLabel()
        self.scan_frame_label.setWordWrap(True)
        scan_layout.addWidget(self.scan_frame_label, row + 1, 0, 1, 3)
        self.angle_spin.valueChanged.connect(self.on_scan_angle_changed)
        for combo in (self.x_param_cb, self.y_param_cb):
            combo.currentTextChanged.connect(lambda _text: self.refresh_scan_frame())
        from measurements.setup_window import hub
        hub().changed.connect(self.on_scanner_setup_changed)
        self.refresh_scan_frame()

    # -- what the boxes hold
    def map_param(self, map_axis):
        return (self.x_param_cb if map_axis == "x" else self.y_param_cb).currentText()

    def position_axes(self):
        """{map axis: scanner axis} of the map axes that move the scanner."""
        return {map_axis: POSITION_PARAMS[self.map_param(map_axis)] for map_axis in ("x", "y")
                if self.map_param(map_axis) in POSITION_PARAMS}

    def shown_scanner_unit(self):
        return self.file_scanner_unit or self.scanner_calibration.unit

    def scan_axis_label(self, param):
        """A plot label: 'position X along 30° (µm)'; at 0° without a calibration 'position X',
        as before."""
        return position_axis_label(param, self.angle_spin.value(), self.shown_scanner_unit())

    def scanner_params(self):
        """What Begin passes to the worker about the scanner."""
        return {"angle": self.angle_spin.value(), "scanner_calibration": self.scanner_calibration.to_dict()}

    def refresh_scan_frame(self):
        if not hasattr(self, "scan_frame_label"):
            return  # still building the window
        positions = self.position_axes()
        calibration = self.scanner_calibration
        for map_axis, header in self.scan_headers.items():
            param = self.map_param(map_axis)
            unit = self.shown_scanner_unit() if param in POSITION_PARAMS else map_axis_unit(param, calibration)
            header.setText(f"{map_axis.upper()} ({unit})")
        self.angle_spin.setEnabled(bool(positions))
        if not positions:
            self.scan_frame_label.setText("No axis moves the scanner: the angle is not used.")
            return
        frame = ScanFrame(self.angle_spin.value(), calibration)
        if frame.turned:
            text = (f"The map's X runs along {angle_text(frame.direction('x'))} and its Y along "
                    f"{angle_text(frame.direction('y'))}, from the Start point")
            if len(set(positions.values())) == 1:
                text += "; the other scanner axis starts where it is"
            text += ". Both outputs move together."
        else:
            text = "Along the scanner's X and Y."
        text += (f" Scanner positions in µm ({calibration.text()})." if calibration.calibrated
                 else " Scanner positions in V (no µm per V in the Measurement setup).")
        self.scan_frame_label.setText(text)

    def on_scan_angle_changed(self, _value=None):
        self.refresh_scan_frame()
        self.on_sweep_range_changed()

    # -- a new µm per V
    def convert_position_boxes(self, old, new):
        """The position boxes typed for ``old`` shown for ``new``, keeping their volts."""
        values = {}
        for map_axis, axis in self.position_axes().items():
            for name in POSITION_BOXES[map_axis]:
                values[name] = float(convert_positions(getattr(self, name).value(), axis, old, new))
        self.scanner_calibration = new
        for name, value in values.items():
            box = getattr(self, name)
            with QtCore.QSignalBlocker(box):
                box.setValue(value)
        self.refresh_scan_frame()

    def on_scanner_setup_changed(self):
        """The Measurement setup changed: with a new µm per V the position boxes keep their volts."""
        new = ms.scanner_calibration()
        if new == self.scanner_calibration or getattr(self, "plotter_mode", False):
            return
        self.convert_position_boxes(self.scanner_calibration, new)
        if not getattr(self, "is_running", False):
            self.on_sweep_range_changed()

    # -- value_storage
    def begin_scanner_storage(self, section):
        """Before load_storage sets the boxes: the angle and the unit they were saved in."""
        section = section if isinstance(section, dict) else {}
        with QtCore.QSignalBlocker(self.angle_spin):
            self.angle_spin.setValue(stored_angle(section.get("angle", 0.0)))
        # Saved before 6 Dec 2026: in volts.
        self.scanner_calibration = stored_calibration(section.get("scanner_calibration", {}))

    def end_scanner_storage(self):
        """After load_storage set the boxes: in the Measurement setup's unit now."""
        new = ms.scanner_calibration()
        if new != self.scanner_calibration and not getattr(self, "plotter_mode", False):
            self.convert_position_boxes(self.scanner_calibration, new)
            self.update_coordinates_from_ui()
            self.reset_plot_bounds()
        self.refresh_scan_frame()

    def scanner_storage(self):
        return {"angle": self.angle_spin.value(), "scanner_calibration": self.scanner_calibration.to_dict()}

    # -- files
    def scanner_plan_of_run(self):
        """The worker's MapScannerPlan of the run (scanner_frame), or None."""
        worker = getattr(self, "sweep_worker", None)
        return getattr(worker, "scanner_plan", None)

    def write_scanner_records(self, f):
        """The angle, the unit, the turn and every point's scanner X and Y (V) of the run."""
        params = getattr(getattr(self, "sweep_worker", None), "params", None) or {}
        # The calibration itself is the Measurement setup's (scanner_calibration_json).
        f.attrs["scan_angle_deg"] = stored_angle(params.get("angle", 0.0))
        f.attrs["scanner_unit"] = stored_calibration(params.get("scanner_calibration", {})).unit
        plan = self.scanner_plan_of_run()
        if plan is None or not plan.active:
            return
        for key, value in plan.file_attributes().items():
            f.attrs[key] = np.asarray(value, dtype=float) if key == "scan_pivot" else value
        x_grid, y_grid = plan.grids(self.x_coords, self.y_coords)
        for name, grid in (("scanner_x_V", x_grid), ("scanner_y_V", y_grid)):
            if grid is not None:
                dataset = f.create_dataset(name, data=grid)
                dataset.attrs["note"] = ("The scanner output at each point [y, x], in V: the target, "
                                         "read back within 1 mV before the point was measured.")
