"""The measurement queue for every tab but Dual-Gate Sweep (measurements/dgs_queue.py):
Position DGS, B/V Sweep, Vector Map, Scalar Map, Capacitance, Transport and Single Spectra
(docs/MEASUREMENT_QUEUE.md).

Every tab joins the queue the same way. An entry holds what the tab's own fields say to
measure and how to acquire. The wiring, outputs, current limits, ramp rates and the
Measurement setup stay as they are, and the queue never changes them. A queued run puts
the entry in the fields and presses the tab's own Begin (Single Spectra: Acquire), so it
gets that tab's checks, ramps, autosave, file names and metadata; its files also record the
queue entry. After the run the queue saves a copy under the name the tab's Save proposes.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets

import channel_limits as cl
import measurement_queue as mq
import measurement_setup
from electrode_sweep import ELECTRODE_LABELS
from gate_safety import map_gate_targets, validate_gate_targets, validate_map_gate_targets
from measurement_data_paths import dated_measurement_filename, measurement_data_dir, measurement_device_modes
from dgs_gate_outputs import is_dac_output, validate_gate_output_targets
from measurements.dgs_queue import DualGateQueueAdapter
from measurements.queue_panel import QueueAdapter
from measurements.map_scanner_frame import converted_settings, map_axis_unit, stored_calibration
from position_dgs import (check_scan_volts, converted_scan, plain_scan, plan_position_scan,
                          scan_coordinates)
from scanner_frame import POSITION_PARAMS, MapScannerPlan, ScanFrame, ScannerCalibration, angle_text
from scanner_safety import validate_map_scanner_targets



# -- fields ------------------------------------------------------------------------------
def widget_value(widget):
    """The value a field holds now, as an entry keeps it; text typed but not entered counts."""
    if hasattr(widget, "queue_value"):  # e.g. the held variables (measurements/variable_widgets.py)
        return widget.queue_value()
    if isinstance(widget, QtWidgets.QAbstractSpinBox):
        widget.interpretText()
        return int(widget.value()) if isinstance(widget, QtWidgets.QSpinBox) else float(widget.value())
    if isinstance(widget, QtWidgets.QCheckBox):
        return bool(widget.isChecked())
    if isinstance(widget, QtWidgets.QComboBox):
        return widget.currentText()
    if isinstance(widget, QtWidgets.QLineEdit):
        return widget.text()
    raise TypeError(f"A {type(widget).__name__} has no queue value.")


def set_widget_value(widget, value):
    if hasattr(widget, "set_queue_value"):
        widget.set_queue_value(value)
    elif hasattr(widget, "set_name"):  # a sweep variable chooser shows a name the setup lacks, too
        widget.set_name(value)
    elif isinstance(widget, QtWidgets.QAbstractSpinBox):
        widget.setValue(value)
    elif isinstance(widget, QtWidgets.QCheckBox):
        widget.setChecked(bool(value))
    elif isinstance(widget, QtWidgets.QComboBox):
        widget.setCurrentIndex(widget.findText(value))
    elif isinstance(widget, QtWidgets.QLineEdit):
        widget.setText(value)


def widget_problem(label, widget, value):
    """Why the field cannot hold value exactly (it would clamp, round or ignore it), or None."""
    if hasattr(widget, "queue_problem"):
        return widget.queue_problem(label, value)
    if hasattr(widget, "set_name"):
        return None if isinstance(value, str) else f"{label} must be the name of a sweep variable."
    if isinstance(widget, QtWidgets.QCheckBox):
        return None if isinstance(value, bool) else f"{label} must be true or false."
    if isinstance(widget, QtWidgets.QComboBox):
        choices = [widget.itemText(index) for index in range(widget.count())]
        return None if value in choices else f"{label} must be one of {', '.join(map(repr, choices))}, not {value!r}."
    if isinstance(widget, QtWidgets.QLineEdit):
        return None if isinstance(value, str) else f"{label} must be text."
    if isinstance(widget, QtWidgets.QAbstractSpinBox):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return f"{label} must be a finite number, not {value!r}."
        low, high = widget.minimum(), widget.maximum()
        if not low <= value <= high:
            return f"{label}: {value:g} is outside its field's range, {low:g} to {high:g}."
        if isinstance(widget, QtWidgets.QSpinBox):
            return None if float(value).is_integer() else f"{label} must be a whole number, not {value!r}."
        decimals = widget.decimals()
        if abs(round(value, decimals) - value) > 1e-9 * max(1.0, abs(value)):
            return (f"{label}: {value!r} has more than {decimals} decimals; the field would hold "
                    f"{round(value, decimals):g}.")
    return None


def keys_problems(settings, keys):
    if not isinstance(settings, dict):
        return ["The entry has no settings."]
    problems = []
    missing = [key for key in keys if key not in settings]
    if missing:
        problems.append(f"Missing setting{'s' if len(missing) > 1 else ''}: {', '.join(missing)}.")
    unknown = sorted(str(key) for key in settings if key not in keys)
    if unknown:
        problems.append(f"Unknown setting{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}.")
    return problems


def axis_values(start, end, points):
    points = int(points)
    return np.linspace(float(start), float(end), points) if points > 1 else np.array([float(start)])


def range_text(name, start, end, points, unit="V"):
    """'Vc1 0 to 1 V (11)', or 'Vc1 0 V' for a single point."""
    points = int(points)
    if points == 1:
        return f"{name} {float(start):g} {unit}"
    return f"{name} {float(start):g} to {float(end):g} {unit} ({points})"


def run_stamp(window):
    started = getattr(window, "measurement_started_at", None)
    return started.strftime("%H%M%S") if started is not None else time.strftime("%H%M%S")


def fixed_outputs(driven):
    """The last known voltages of the outputs a run does not drive (for difference limits)."""
    return {output: value for output, value in cl.known_setpoints().items() if output not in set(driven)}


# -- a tab whose entry is a set of its fields ----------------------------------------------
class FieldQueueAdapter(QueueAdapter):
    """FIELDS: entry key -> (the window's attribute, label). Subclasses add Begin's own checks."""
    FIELDS = {}
    BEGIN_BUTTONS = ("btn_begin", "btn_start", "begin_btn", "acquire_btn")

    def __init__(self, window, tab_index, parent=None):
        super().__init__(parent)
        self.window = window
        self.tab_index = tab_index
        self._running = False
        window.run_ended.connect(self._on_window_run_ended)

    @property
    def module(self):
        """The tab's module: its parent_dir holds data/ and value_storage (tests redirect it)."""
        import sys
        return sys.modules[type(self.window).__module__]

    def data_root(self):
        return self.module.parent_dir

    def widget(self, key):
        return getattr(self.window, self.FIELDS[key][0])

    # -- settings
    def capture(self):
        return {key: widget_value(self.widget(key)) for key in self.FIELDS}

    def capture_problem(self):
        if getattr(self.window, "plotter_mode", False):
            return f"The {self.title} tab shows a saved file."
        if not self.idle():
            return f"The {self.title} tab is measuring or moving. Use the queue while it is idle."
        return None

    def field_problems(self, settings):
        problems = keys_problems(settings, self.FIELDS)
        if isinstance(settings, dict):
            for key, (_name, label) in self.FIELDS.items():
                problem = widget_problem(label, self.widget(key), settings[key]) if key in settings else None
                if problem:
                    problems.append(problem)
        return problems

    def problems(self, settings):
        problems = self.field_problems(settings)
        if problems:
            return problems
        try:
            return list(self.tab_problems(settings))
        except Exception as exc:  # a check that cannot run is a reason not to start
            return [f"{type(exc).__name__}: {exc}"]

    def tab_problems(self, settings):
        """Begin's own checks of these settings, without instrument commands."""
        return []

    def show(self, settings):
        """Put the settings in the fields as if typed, without instrument commands; then the tab
        updates what depends on them."""
        blockers = [QtCore.QSignalBlocker(self.widget(key)) for key in self.FIELDS]
        try:
            for key in self.FIELDS:
                set_widget_value(self.widget(key), settings[key])
        finally:
            for blocker in blockers:
                blocker.unblock()
        self.after_show()

    def after_show(self):
        """What the tab's own handlers do after an edit: labels, coordinates, value_storage."""

    def shown_problem(self, settings):
        """After show(): why the fields do not hold the entry, or None."""
        return None

    # -- running
    def workers(self):
        return [getattr(self.window, name, None) for name in ("sweep_worker", "ramp_worker", "control_worker", "worker")]

    def idle(self):
        w = self.window
        return not (getattr(w, "is_running", False) or getattr(w, "is_paused", False)
                    or any(worker is not None and worker.isRunning() for worker in self.workers()))

    def begin(self):
        self.window.begin_sweep()

    def with_end_ramp(self, settings):
        """The settings with the tab's own ramp to 0 V when complete (the queue's option)."""
        return settings

    def before_start(self, settings):
        pass

    def after_run(self):
        pass

    def start(self, settings, info, end_ramp=False):
        w = self.window
        if not self.idle():
            return f"The {self.title} tab is busy."
        settings = self.with_end_ramp(dict(settings)) if end_ramp else dict(settings)
        self.before_start(settings)
        self.show(settings)
        problem = self.shown_problem(settings)
        if problem:
            self.after_run()
            return problem
        w.queued_run = dict(info)
        w.begin_blocked_reason = None
        w.last_autosave_path = None
        try:
            self.begin()
        except Exception as exc:
            w.queued_run = None
            self.after_run()
            return f"{type(exc).__name__}: {exc}"
        if not getattr(w, "is_running", False):
            w.queued_run = None
            self.after_run()
            return w.begin_blocked_reason or self.status_text() or "Begin did not start a run."
        self._running = True
        return None

    def status_text(self):
        for name in ("lbl_status", "status_lbl"):
            label = getattr(self.window, name, None)
            if label is not None:
                return label.text()
        return ""

    def stop_now(self):
        self.window.reset_sweep()

    def begin_button(self):
        for name in self.BEGIN_BUTTONS:
            button = getattr(self.window, name, None)
            if button is not None:
                return button
        return None

    def hold(self, held):
        w = self.window
        button = self.begin_button()
        if held:
            w.set_inputs_enabled(False)
            if button is not None:
                button.setEnabled(False)
        elif not getattr(w, "is_running", False):
            w.set_inputs_enabled(True)
            if button is not None:
                button.setEnabled(True)

    def progress(self):
        w = self.window
        bar = getattr(w, "progress_bar", None)
        if not getattr(w, "is_running", False) or bar is None or bar.maximum() <= 0:
            return None
        return int(round(100 * bar.value() / bar.maximum())), bool(getattr(w, "is_paused", False))

    def envelope(self):
        return {"channel_limits": measurement_setup.limits().to_dict(),
                "sample_name": measurement_setup.sample_name(),
                "device_modes": measurement_device_modes(self.window.station)}

    # -- results
    def has_data(self):
        mask = getattr(self.window, "data_measured_mask", None)
        return mask is not None and bool(np.any(mask))

    def copy_name(self):
        """The name the tab's Save proposes (the date is added), or None for no copy."""
        return None

    def save_copy(self, path):
        raise NotImplementedError

    def save_named_copy(self, complete):
        """The run under the name the tab's Save proposes, in data/<date>/ (the autosave stays)."""
        name = self.copy_name()
        if name is None or not self.has_data():
            return None
        started = getattr(self.window, "measurement_started_at", None)
        directory = Path(measurement_data_dir(self.data_root(), started))
        base = name[:-3] if name.endswith(".h5") else name
        name = dated_measurement_filename(f"{base}{'' if complete else '_interrupted'}.h5", started)
        path = mq.unique_path(directory / name)
        self.save_copy(str(path))
        return str(path)

    def result(self):
        path = getattr(self.window, "last_autosave_path", None)
        return {"file": str(path) if path else None}

    def _on_window_run_ended(self, outcome, message):
        if not self._running:
            return  # a run started with the tab's own Begin
        self._running = False
        result = self.result()
        try:
            result["copy"] = self.save_named_copy(complete=outcome == "finished")
        except Exception as exc:  # The runner must still hear that the run ended.
            print(f"Measurement queue: the named copy was not saved ({exc}); the autosave holds the data.")
        finally:
            self.window.queued_run = None
            self.after_run()
        self.run_ended.emit(outcome, message, result)

    def abort(self, reason):
        """The dashboard closes during the run: autosave its data, as Stop would."""
        if not self._running:
            return {}
        self._running = False
        try:
            self.window.trigger_autosave(was_interrupted=True)
            return self.result()
        finally:
            self.window.queued_run = None
            self.after_run()


# -- B/V Sweep -------------------------------------------------------------------------------
class BVSweepQueueAdapter(FieldQueueAdapter):
    key, title = "bv_sweep", "B/V Sweep"
    FIELDS = {
        "sweep_variable": ("sweep_variable_combo", "Swept variable"),
        "v_start": ("v_start", "Sweep start"), "v_end": ("v_end", "Sweep end"),
        "v_pts": ("v_pts", "Sweep points"),
        "held": ("hold_panel", "Held variables"),
        "b_start": ("b_start", "Field start"), "b_end": ("b_end", "Field end"), "b_pts": ("b_pts", "Field points"),
        "variable_order": ("variable_order", "Variable order"), "serpentine": ("serpentine", "Serpentine"),
        "settling_time": ("settling_box", "Settling time"), "exposure_time": ("exposure_box", "Exposure"),
        "faraday_comp": ("faraday_comp", "Faraday compensation"), "faraday_rot": ("faraday_rot", "Faraday rotation"),
        "end_ramp_zero": ("end_ramp_zero", "End ramp to zero field"),
        "end_ramp_ground": ("end_ramp_ground", "End ramp to ground"),
    }

    def summary(self, s):
        try:
            parts = [f"{range_text(s['sweep_variable'], s['v_start'], s['v_end'], s['v_pts'])} × "
                     f"{range_text('B', s['b_start'], s['b_end'], s['b_pts'], 'T')}"]
            if s["held"]:
                parts.append("hold " + ", ".join(f"{name} at {float(value):g} V" for name, value in s["held"]))
            parts += [s["variable_order"] + (", serpentine" if s["serpentine"] else ""),
                      f"{s['exposure_time']:g} s exposure, {s['settling_time']:g} s settling"]
            ends = [text for key, text in (("end_ramp_ground", "gates to 0 V"), ("end_ramp_zero", "field to 0 T"))
                    if s.get(key)]
            if ends:
                parts.append("then " + " and ".join(ends))
            return " · ".join(parts)
        except (KeyError, TypeError, ValueError):
            return "(these settings cannot be read)"

    def tab_problems(self, s):
        from measurements.B_V_sweep_gui import control_outputs, control_to_gate_voltages
        try:
            # The outputs the variables drive are the gates; a gate they do not use stays where it
            # is: read it, as Begin does.
            variables = measurement_setup.variables()
            slots, driven = control_outputs(variables, s["sweep_variable"], s["held"])
            v1, v2 = control_to_gate_voltages(axis_values(s["v_start"], s["v_end"], s["v_pts"]), variables,
                                              s["sweep_variable"], s["held"],
                                              present=cl.known_setpoints(tuple(slots.values()), read=True))
            validate_gate_targets(v1, v2)
            validate_gate_output_targets(v1, v2, slots)
            measurement_setup.limits().check({slots[axis]: values for axis, values in ((1, v1), (2, v2))
                                              if slots[axis] in driven}, fixed=fixed_outputs(driven))
            measurement_setup.require_confirmed(driven)
            if any(is_dac_output(output) for output in driven) and getattr(self.window.station, "dac", None) is None:
                raise RuntimeError("The uVoltDAQ is not initialized. Connect it in the Device Manager.")
        except (ValueError, RuntimeError) as exc:
            return [str(exc)]
        return []

    def with_end_ramp(self, s):
        # B/V's own end ramp to ground: both gates to 0 V, then their outputs off.
        return {**s, "end_ramp_ground": True}

    def after_show(self):
        self.window.on_sweep_range_changed()  # steps, coordinates, plot scaling, value_storage

    def copy_name(self):
        return f"bv_sweep_{run_stamp(self.window)}"

    def save_copy(self, path):
        self.window.save_sweep_data(file_path=path)


# -- Vector Map, Scalar Map ----------------------------------------------------------------
class MapQueueAdapter(FieldQueueAdapter):
    COPY_PREFIX = "map"
    FIELDS = {
        "x_param": ("x_param_cb", "X parameter"), "y_param": ("y_param_cb", "Y parameter"),
        "x_start": ("x_start_spin", "X start"), "x_end": ("x_end_spin", "X end"), "x_pts": ("x_pts_spin", "X points"),
        "y_start": ("y_start_spin", "Y start"), "y_end": ("y_end_spin", "Y end"), "y_pts": ("y_pts_spin", "Y points"),
        "held": ("hold_panel", "Held variables"),
        # The angle of the position axes (since 6 Dec 2026).
        "angle": ("angle_spin", "Angle"),
    }
    # Not a field: the µm per V the entry's position values were typed for ({}: in V).
    CALIBRATION = "scanner_calibration"

    @classmethod
    def completed(cls, settings):
        """An entry made before 6 Dec 2026: at 0°, its position values in V."""
        if not isinstance(settings, dict):
            return settings
        return {"angle": 0.0, cls.CALIBRATION: {}, **settings}

    def capture(self):
        settings = super().capture()
        settings[self.CALIBRATION] = self.window.scanner_calibration.to_dict()
        return settings

    def for_tab(self, settings):
        """The entry with its position values in the tab's unit: through volts, so a new µm per V
        since the entry was made leaves its scan where it was on the scanner."""
        settings = self.completed(settings)
        tab = self.window.scanner_calibration
        entry = ScannerCalibration.from_dict(settings.get(self.CALIBRATION) or {})
        converted = converted_settings(settings, entry, tab)
        if entry != tab:
            for key in ("x_start", "x_end", "y_start", "y_end"):  # as the boxes will hold them
                if converted.get(key) != settings.get(key):
                    converted[key] = round(float(converted[key]), self.widget(key).decimals())
        return {**converted, self.CALIBRATION: tab.to_dict()}

    def problems(self, settings):
        if not isinstance(settings, dict):
            return ["The entry has no settings."]
        try:
            settings = self.for_tab(settings)
        except (ValueError, TypeError) as exc:
            return [f"Scanner calibration: {exc}."]
        return super().problems(settings)

    def field_problems(self, settings):
        if isinstance(settings, dict):
            settings = {key: value for key, value in settings.items() if key != self.CALIBRATION}
        return super().field_problems(settings)

    def show(self, settings):
        super().show(self.for_tab(settings))

    def map_params(self, s):
        """What the map's Begin passes for the gates: the setup's sweep variables (gate_safety.map_gate_targets)."""
        return {**s, "variables": measurement_setup.variables()}

    def summary(self, s):
        try:
            s = self.completed(s)
            calibration = stored_calibration(s.get(self.CALIBRATION))
            def axis(prefix):
                name = s[f"{prefix}_param"]
                return range_text(name, s[f"{prefix}_start"], s[f"{prefix}_end"], s[f"{prefix}_pts"],
                                  map_axis_unit(name, calibration))
            text = f"{axis('x')} × {axis('y')}"
            if ScanFrame(float(s["angle"])).turned and POSITION_PARAMS.keys() & {s["x_param"], s["y_param"]}:
                text += f" · turned {angle_text(s['angle'])}"
            if s["held"]:
                text += " · hold " + ", ".join(f"{name} at {float(value):g} V" for name, value in s["held"])
            return text
        except (KeyError, TypeError, ValueError):
            return "(these settings cannot be read)"

    def tab_problems(self, s):
        params = self.map_params(s)
        x = axis_values(s["x_start"], s["x_end"], s["x_pts"])
        y = axis_values(s["y_start"], s["y_end"], s["y_pts"])
        try:
            # Every point's scanner X and Y, after the angle. A turned map with one position axis
            # starts the other from where the scanner is when it begins: its own check covers
            # those points then, as no instrument is asked here.
            if not MapScannerPlan.needs_present(params):
                validate_map_scanner_targets(getattr(self.window.station, "piezo300", None), params, x, y)
            validate_map_gate_targets(params, x, y)
            targets = map_gate_targets(params, x, y)  # {output: grid}, Keysight channels or DACs
            if targets:
                measurement_setup.limits().check(targets, fixed=fixed_outputs(targets), context="Map")
                measurement_setup.require_confirmed(targets)
                if any(is_dac_output(output) for output in targets) and getattr(self.window.station, "dac", None) is None:
                    raise RuntimeError("The uVoltDAQ is not initialized. Connect it in the Device Manager.")
        except (ValueError, RuntimeError) as exc:
            return [str(exc)]
        return []

    def after_show(self):
        w = self.window
        w.recalc_pixel_x()  # pixel sizes, then what an edit of the range updates
        w.recalc_pixel_y()
        w.refresh_scan_frame()  # the angle's line and the columns' units
        w.save_storage()

    def copy_name(self):
        return f"{self.COPY_PREFIX}_{run_stamp(self.window)}"

    def save_copy(self, path):
        self.window.save_data(file_path=path)


class VectorMapQueueAdapter(MapQueueAdapter):
    key, title, COPY_PREFIX = "vector_map", "Vector Map", "vector_map"


class ScalarMapQueueAdapter(MapQueueAdapter):
    key, title, COPY_PREFIX = "scalar_map", "Scalar Map", "scalar_map"


# -- Capacitance, Transport ------------------------------------------------------------------
def wiring_text(wiring):
    from electrode_outputs import OUTPUT_LABELS
    if not isinstance(wiring, dict):
        return "(no wiring)"
    return ", ".join(f"{ELECTRODE_LABELS.get(role, role).lower()} on {OUTPUT_LABELS.get(key, key)}"
                     for role, key in wiring.items())


class GateMapQueueAdapter(FieldQueueAdapter):
    """An entry is the tab's settings, as its Save records them; the electrode wiring stays as
    set on the tab, and the entry must have been made with the same wiring."""

    def tab_wiring(self):
        return dict(self.window.collect_settings()["wiring"])

    def capture(self):
        return json.loads(json.dumps(self.window.collect_settings()))

    @staticmethod
    def completed(settings):
        """An entry with the settings added since it could have been made (the field settings,
        2 Dec 2026), as it stands for them; anything else as it is."""
        from measurements.gate_map_gui import ADDED_SETTINGS
        if not isinstance(settings, dict):
            return settings
        return {**{key: value for key, value in ADDED_SETTINGS.items() if key not in settings}, **settings}

    def field_problems(self, settings):
        return keys_problems(self.completed(settings), self.window.collect_settings())

    def tab_problems(self, settings):
        w = self.window
        settings = self.completed(settings)
        wiring = self.tab_wiring()
        problems = []
        if settings.get("wiring") != wiring:
            problems.append(f"The entry was made with the {wiring_text(settings.get('wiring'))}, but the tab "
                            f"wires the {wiring_text(wiring)}. Check the wiring, then set the tab's outputs "
                            "or replace the entry.")
        try:
            _plan, electrodes, _extra = w.validate_run({**settings, "wiring": wiring})
            measurement_setup.require_confirmed(electrodes.driven_outputs().values())
            for name, label in w.required_devices(settings):
                if w.station.components.get(name) is None:
                    raise RuntimeError(f"The {label} is not initialized.")
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            problems.append(str(exc))
        return problems

    def show(self, settings):
        w = self.window
        w.apply_settings({**self.completed(settings), "wiring": self.tab_wiring()})
        w.refresh_preview()
        w.save_storage()

    def shown_problem(self, settings):
        """The tab's fields clamp or round silently: check that they hold the entry."""
        shown = self.window.collect_settings()
        for key, value in self.completed(settings).items():
            if key == "wiring":
                continue
            held = shown.get(key)
            same = (math.isclose(float(held), float(value), rel_tol=1e-12, abs_tol=1e-15)
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                    and isinstance(held, (int, float)) and not isinstance(held, bool) else held == value)
            if not same:
                return f"The tab's field for {key} would hold {held!r}, not the entry's {value!r}."
        return None

    def summary(self, s):
        from electrode_sweep import axis_unit
        try:
            parts = [f"{range_text(s['x_axis'], s['x_start'], s['x_end'], s['x_points'], axis_unit(s['x_axis']))} × "
                     f"{range_text(s['y_axis'], s['y_start'], s['y_end'], s['y_points'], axis_unit(s['y_axis']))}"]
            if s["held"]:
                parts.append("hold " + ", ".join(f"{name} at {float(value):g} V" for name, value in s["held"]))
            ends = [text for key, text in (("ramp_to_zero", "0 V"), ("field_to_zero", "0 T")) if s.get(key)
                    and (key != "field_to_zero" or "B" in (s["x_axis"], s["y_axis"]))]
            if ends:
                parts.append("then " + " and ".join(ends))
            return " · ".join(parts)
        except (KeyError, TypeError, ValueError):
            return "(these settings cannot be read)"

    def estimate(self, settings, start, end_ramp=False):
        w = self.window
        try:
            s = {**self.completed(settings), "wiring": self.tab_wiring()}
            plan, electrodes = w.build_plan(s), w.make_electrodes(s)
            return float(w.estimate_seconds(s, plan, electrodes)), start
        except Exception:
            return None, start

    def with_end_ramp(self, s):
        return {**s, "ramp_to_zero": True}

    def idle(self):
        return not self.window.busy()

    def stop_now(self):
        self.window.stop_sweep()

    def hold(self, held):
        w = self.window
        if held:
            w.set_inputs_enabled(False)
            w.btn_begin.setEnabled(False)
        elif not w.is_running:
            w.set_inputs_enabled(True)
            w._update_buttons()

    def has_data(self):
        mask = getattr(self.window, "measured_mask", None)
        return mask is not None and bool(np.any(mask))

    def copy_name(self):
        return self.window.default_filename()

    def save_copy(self, path):
        self.window.save_data(file_path=path)


class CapacitanceQueueAdapter(GateMapQueueAdapter):
    key, title = "capacitance", "Capacitance"


class TransportQueueAdapter(GateMapQueueAdapter):
    key, title = "transport", "Transport"


# -- Single Spectra ------------------------------------------------------------------------
class SingleSpectrumQueueAdapter(FieldQueueAdapter):
    """One Acquire with the entry's exposure and frames; grating and centre wavelength stay as
    set. Afterwards the tab's own acquisition settings come back, so that the sweeps after it,
    which take their frames per point from this tab, are unchanged."""
    key, title = "single_spectra", "Single Spectra"
    FIELDS = {"exposure_time": ("exposure_box", "Exposure"), "num_spectra": ("num_spectra_box", "Acquisitions"),
              "accum_method": ("accum_combo", "Accumulation"), "average": ("average_combo", "Average")}
    _restore = None

    def summary(self, s):
        try:
            # As the acquisition combines the frames: averaged if either setting says so, else summed.
            combined = "averaged" if s["average"] == "Yes" or s["accum_method"] == "Average" else "summed"
            return f"Acquire {int(s['num_spectra'])} × {float(s['exposure_time']):g} s, {combined}"
        except (KeyError, TypeError, ValueError, AttributeError):
            return "(these settings cannot be read)"

    def show(self, settings):
        # Through the tab's own handlers: they send the exposure to the camera and save the frames.
        for key in self.FIELDS:
            set_widget_value(self.widget(key), settings[key])

    def capture_problem(self):
        if getattr(self.window, "grating_setting", False):
            return "The Single Spectra tab is setting the grating or the centre wavelength."
        return super().capture_problem()

    def idle(self):
        w = self.window
        intermediate = getattr(w, "_intermediate_worker", None)
        return (super().idle() and not getattr(w, "grating_setting", False)
                and not (intermediate is not None and intermediate.isRunning()))

    def estimate(self, settings, start, end_ramp=False):
        try:
            return int(settings["num_spectra"]) * float(settings["exposure_time"]) + 2.0, start
        except (KeyError, TypeError, ValueError):
            return None, start

    def before_start(self, settings):
        self._restore = self.capture()

    def after_run(self):
        restore, self._restore = self._restore, None
        if restore is not None and restore != self.capture():
            self.show(restore)

    def begin(self):
        self.window.start_acquisition("single")

    def stop_now(self):
        self.window.reset_acquisition()

    def hold(self, held):
        w = self.window
        if held:
            w.set_ui_enabled(False)
        elif not w.is_running:
            w.set_ui_enabled(True)

    def has_data(self):
        return getattr(self.window, "signal_y", None) is not None

    def copy_name(self):
        return f"spectra_{run_stamp(self.window)}"

    def save_copy(self, path):
        self.window.save_data_to_file(path)


# -- Position DGS --------------------------------------------------------------------------
SCAN_KEYS = ("x_start", "x_size", "x_step", "y_start", "y_size", "y_step", "move_rate", "return_rate", "settle",
             "angle")
SCAN_LABELS = {"x_start": "Scanner X start", "x_size": "Scanner X size", "x_step": "Scanner X step",
               "y_start": "Scanner Y start", "y_size": "Scanner Y size", "y_step": "Scanner Y step",
               "move_rate": "Scanner forward rate", "return_rate": "Scanner return rate",
               "settle": "Position settling", "angle": "Scan angle"}
# Not a box: the µm per V the entry's Start, Size and Step were typed for ({}: in V).
SCAN_CALIBRATION = "scanner_calibration"


class PositionDGSQueueAdapter(DualGateQueueAdapter):
    """A Position DGS entry: the Dual-Gate sweep's settings plus "scan", the scanner raster. The
    entry's X/Y start is the scan origin: the scanner ramps there from where it is."""
    key = "position_dgs"
    title = "Position DGS"

    def __init__(self, window, tab_index=7, parent=None):
        super().__init__(window, tab_index=tab_index, parent=parent)

    def data_root(self):
        from measurements import position_dgs_gui
        return position_dgs_gui.parent_dir

    @staticmethod
    def gate_part(settings):
        return {key: value for key, value in settings.items() if key != "scan"}

    def capture(self):
        settings = super().capture()
        for box in self.window.scan_inputs.values():
            box.interpretText()
        settings["scan"] = {key: float(self.window.scan_inputs[key].value()) for key in SCAN_KEYS}
        settings["scan"][SCAN_CALIBRATION] = self.window.scanner_calibration.to_dict()
        return settings

    @staticmethod
    def completed_scan(scan):
        """A scan queued before 6 Dec 2026: at 0°, in V."""
        if not isinstance(scan, dict):
            return scan
        return {"angle": 0.0, SCAN_CALIBRATION: {}, **scan}

    def scan_for_tab(self, scan):
        """The entry's scan with Start, Size and Step in the tab's unit, through volts."""
        scan = self.completed_scan(scan)
        tab = self.window.scanner_calibration
        entry = ScannerCalibration.from_dict(scan.get(SCAN_CALIBRATION) or {})
        decimals = self.window.scan_inputs["x_start"].decimals()
        return {**converted_scan(scan, entry, tab, decimals), SCAN_CALIBRATION: tab.to_dict()}

    def capture_problem(self):
        w = self.window
        if getattr(w, "plotter_mode", False):
            return "The Position DGS tab shows a saved file."
        if not self.idle():
            return "The Position DGS tab is scanning or ramping. Use the queue while it is idle."
        return None

    def scan_problems(self, scan):
        scan = self.completed_scan(scan)
        problems = keys_problems({key: value for key, value in scan.items() if key != SCAN_CALIBRATION}
                                 if isinstance(scan, dict) else scan, SCAN_KEYS)
        if problems:
            return ["Scanner: " + problem for problem in problems]
        try:
            scan = self.scan_for_tab(scan)
        except (ValueError, TypeError) as exc:
            return [f"Scanner: {exc}"]
        boxes = self.window.scan_inputs
        problems = [problem for key in SCAN_KEYS
                    if (problem := widget_problem(SCAN_LABELS[key], boxes[key], scan[key]))]
        if problems:
            return problems
        try:
            # Every position's X and Y volts, after the angle and the µm per V (position_dgs).
            plan = plan_position_scan(scan, self.window.scanner_calibration, scan["angle"])
            if scan["return_rate"] > scan["move_rate"]:
                raise ValueError("The slow return rate must not exceed the forward rate.")
            check_scan_volts(plan, self.window.station.piezo300.scanner_settings)
        except (ValueError, RuntimeError, AttributeError) as exc:
            return [str(exc)]
        return []

    def problems(self, settings):
        if not isinstance(settings, dict):
            return ["The entry has no settings."]
        return super().problems(self.gate_part(settings)) + self.scan_problems(settings.get("scan"))

    def summary(self, settings):
        gates = super().summary(self.gate_part(settings))
        try:
            scan = self.completed_scan(settings["scan"])
            unit = ScannerCalibration.from_dict(scan.get(SCAN_CALIBRATION) or {}).unit
            x, y = scan_coordinates(scan, unit)
            if plain_scan(scan["angle"], unit):
                return f"X {x[0]:g} to {x[-1]:g} V × Y {y[0]:g} to {y[-1]:g} V ({len(x)} × {len(y)} positions) · {gates}"
            names = ScanFrame(float(scan["angle"]))
            return (f"{names.axis_name('x')} {x[0]:g} to {x[-1]:g} {unit} × {names.axis_name('y')} {y[0]:g} to "
                    f"{y[-1]:g} {unit} ({len(x)} × {len(y)} positions) · {gates}")
        except (KeyError, TypeError, ValueError, IndexError):
            return gates

    def show(self, settings):
        super().show(self.gate_part(settings))
        w = self.window
        scan = self.scan_for_tab(settings["scan"])
        blockers = [QtCore.QSignalBlocker(box) for box in w.scan_inputs.values()]
        try:
            for key in SCAN_KEYS:
                w.scan_inputs[key].setValue(float(scan[key]))
        finally:
            for blocker in blockers:
                blocker.unblock()
        w._scan_origin_loaded = True  # the entry's start is the origin chosen for its scan
        w.update_scan_preview()

    def estimate(self, settings, start, end_ramp=False):
        seconds, end = super().estimate(self.gate_part(settings), start)
        try:
            scan = self.completed_scan(settings["scan"])
            x, y = scan_coordinates(scan, ScannerCalibration.from_dict(scan.get(SCAN_CALIBRATION) or {}).unit)
            positions = len(x) * len(y)
        except (KeyError, TypeError, ValueError):
            return None, start
        if seconds is None:
            return None, start
        return seconds * positions + positions * float(scan["settle"]), end

    def save_named_copy(self, complete):
        """The whole scan under the name Save Dataset proposes, plus its start time."""
        w = self.window
        if getattr(w, "store", None) is None:
            return None
        started = getattr(w, "measurement_started_at", None)
        directory = Path(measurement_data_dir(self.data_root(), started))
        name = dated_measurement_filename(w.default_sweep_filename(), started)
        base = name[:-3] if name.endswith(".h5") else name
        path = mq.unique_path(directory / f"{base.rstrip('_')}_{run_stamp(w)}{'' if complete else '_interrupted'}.h5")
        w.save_sweep_data(file_path=str(path))
        return str(path)

    def _result(self):
        store = getattr(self.window, "store", None)
        return {"file": str(store.path) if store is not None else None}
