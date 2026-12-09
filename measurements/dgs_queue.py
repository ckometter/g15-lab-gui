"""Dual-Gate Sweep runs in the measurement queue (docs/MEASUREMENT_QUEUE.md).

An entry holds the tab's sweep settings: what to sweep and how to acquire. The
gate outputs (wiring), current limits, source modes, Output switches, ramp rates
and the Single Spectra settings (frames per point, grating, centre wavelength)
stay as they are set on the tab, and the channel limits as they are in the
Measurement setup. The queue never changes them, and it checks every entry
against them. A queued run puts the entry's values in the tab's fields and calls
the tab's own ``begin_sweep()``, as pressing Begin does.

Since 9 Dec 2026 an axis may be B, the magnet's field (the Magnetic field group): an entry
also holds the variable held in B's place, the field settle, the end at 0 T and Faraday
compensation. Entries made before have none of these; completed() adds them as they stood
for them (no field axis). The magnet's window and rate are the Measurement setup's.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore

import channel_limits as cl
import measurement_queue as mq
import measurement_setup
from dgs_gate_outputs import gate_axes_matrix, gate_output_label, is_dac_output, normalize_gate_outputs
from electrode_sweep import FIELD_AXIS
from measurement_data_paths import dated_measurement_filename, measurement_data_dir, measurement_device_modes
from measurements import Dual_gate_sweep_gui as dgs
from measurements.queue_panel import QueueAdapter
from sweep_timing import SweepEstimate, default_point_overhead, field_waits, stored_point_overhead

DGS_TAB = "dual_gate"
SWEEP_MODES = ("Hold C1, sweep C2", "Hold C2, sweep C1")

# Each number field's (lowest, highest, decimals), equal to the tab's own field
# (tests/test_measurement_queue.py checks this). A spin box would clamp or round any
# other value without a word, for example an exposure of 20 s to 10 s.
NUMBER_FIELDS = {
    "c1_start": (-210.0, 210.0, 4), "c1_end": (-210.0, 210.0, 4),
    "c2_start": (-210.0, 210.0, 4), "c2_end": (-210.0, 210.0, 4),
    "coeff_a": (-100.0, 100.0, 4), "coeff_b": (-100.0, 100.0, 4),
    "coeff_c": (-100.0, 100.0, 4), "coeff_d": (-100.0, 100.0, 4),
    "exposure_time": (0.001, 10.0, 3), "settling_time": (0.0, 10.0, 3),
    "filename_wavelength_nm": (1.0, 100000.0, 12),
    "hold_value": (-210.0, 210.0, 4), "field_settle": (0.0, 3600.0, 2), "faraday_rot": (-360.0, 360.0, 3),
}
POINT_FIELDS = {"c1_pts": (1, 1000), "c2_pts": (1, 1000)}
UNITS = {"c1_start": " V", "c1_end": " V", "c2_start": " V", "c2_end": " V",
         "exposure_time": " s", "settling_time": " s", "filename_wavelength_nm": " nm",
         "hold_value": " V", "field_settle": " s", "faraday_rot": " deg/T"}
# The Magnetic field group's settings (9 Dec 2026), as an entry made before stands for them.
FIELD_SETTINGS = {"hold_name": "", "hold_value": 0.0, "field_settle": 5.0, "field_to_zero": False,
                  "faraday_comp": False, "faraday_rot": 0.0}
BOOLEAN_KEYS = ("serpentine", "ramp_to_zero", "field_to_zero", "faraday_comp")

# Entry setting: the Dual-Gate window's field that holds it, in the order files list them.
FIELD_WIDGETS = {
    "c1_name": "c1_name_edit", "c2_name": "c2_name_edit",
    "c1_start": "c1_start", "c1_end": "c1_end", "c1_pts": "c1_pts",
    "c2_start": "c2_start", "c2_end": "c2_end", "c2_pts": "c2_pts",
    "coeff_a": "coeff_a", "coeff_b": "coeff_b", "coeff_c": "coeff_c", "coeff_d": "coeff_d",
    "sweep_mode": "sweep_mode_combo", "serpentine": "serpentine_box", "ramp_to_zero": "ramp_zero_box",
    "exposure_time": "exposure_box", "settling_time": "settling_box",
    "filename_wavelength_nm": "filename_wavelength_box",
    "hold_name": "hold_combo", "hold_value": "hold_value_spin", "field_settle": "field_settle_spin",
    "field_to_zero": "field_zero_check", "faraday_comp": "faraday_check", "faraday_rot": "faraday_rot_spin",
}
# "gate_outputs" is recorded only to check that the tab still drives the gates the same way.
SETTING_KEYS = (*FIELD_WIDGETS, "gate_outputs")
LABELS = {"c1_name": "Axis 1 variable", "c2_name": "Axis 2 variable",
          "coeff_a": "Matrix a", "coeff_b": "Matrix b", "coeff_c": "Matrix c", "coeff_d": "Matrix d",
          "sweep_mode": "Variable order", "serpentine": "Serpentine",
          "ramp_to_zero": "Ramp gates to 0 V when complete", "exposure_time": "Exposure",
          "settling_time": "Settling time", "filename_wavelength_nm": "Filename wavelength",
          "gate_outputs": "Gate outputs", "hold_name": "Variable held for B", "hold_value": "Held value",
          "field_settle": "Field settle", "field_to_zero": "Ramp the field to 0 T when complete",
          "faraday_comp": "Faraday compensation", "faraday_rot": "Faraday rotation"}


def completed(settings):
    """An entry with the Magnetic field group's settings (9 Dec 2026) that it may predate, as it
    stands for them; anything else as it is."""
    if not isinstance(settings, dict):
        return settings
    return {**{key: value for key, value in FIELD_SETTINGS.items() if key not in settings}, **settings}


def gate_name(settings, axis):
    name = settings.get(f"c{axis}_name") if isinstance(settings, dict) else None
    return name.strip() if isinstance(name, str) and name.strip() else f"Vc{axis}"


def field_axis(settings):
    """"c1" or "c2", the entry's axis that is B, the magnet's field; "" when it has none."""
    return next((f"c{axis}" for axis in (1, 2) if gate_name(settings, axis) == FIELD_AXIS), "")


def axis_unit(settings, axis):
    return "T" if gate_name(settings, axis) == FIELD_AXIS else "V"


def matrix_names(settings):
    """The variables of the matrix's rows: the axes, with the held variable in B's place."""
    names = [gate_name(settings, 1), gate_name(settings, 2)]
    axis = field_axis(settings)
    if axis:
        names[int(axis[1]) - 1] = str(settings.get("hold_name") or "")
    return tuple(names)


def field_label(key, settings):
    if key[:3] in ("c1_", "c2_") and key[3:] in ("start", "end", "pts"):
        part = {"start": "start", "end": "end", "pts": "points"}[key[3:]]
        return f"{gate_name(settings, int(key[1]))} {part}"
    return LABELS.get(key, key)


def _number(value):
    """A finite number that is not true/false, as a float; otherwise None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _fits_decimals(value, decimals):
    return abs(round(value, decimals) - value) <= 1e-9 * max(1.0, abs(value))


def field_problems(settings):
    """Every value must be one the tab's field holds exactly: type, range and decimals."""
    problems = []
    missing = [key for key in SETTING_KEYS if key not in settings]
    if missing:
        problems.append(f"Missing setting{'s' if len(missing) > 1 else ''}: {', '.join(missing)}.")
    unknown = sorted(str(key) for key in settings if key not in SETTING_KEYS)
    if unknown:
        problems.append(f"Unknown setting{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}.")
    for key, (lowest, highest, decimals) in NUMBER_FIELDS.items():
        if key not in settings:
            continue
        label, value = field_label(key, settings), _number(settings[key])
        unit = f" {axis_unit(settings, int(key[1]))}" if key[:3] in ("c1_", "c2_") else UNITS.get(key, "")
        if value is None:
            problems.append(f"{label} must be a finite number, not {settings[key]!r}.")
        elif not lowest <= value <= highest:
            problems.append(f"{label}: {value:g}{unit} is outside its field's range, "
                            f"{lowest:g} to {highest:g}{unit}.")
        elif not _fits_decimals(value, decimals):
            problems.append(f"{label}: {value!r}{unit} has more than {decimals} decimals; "
                            f"the field would hold {round(value, decimals):g}{unit}.")
    for key, (lowest, highest) in POINT_FIELDS.items():
        if key not in settings:
            continue
        value = settings[key]
        if _number(value) is None or not float(value).is_integer():
            problems.append(f"{field_label(key, settings)} must be a whole number, not {value!r}.")
        elif not lowest <= value <= highest:
            problems.append(f"{field_label(key, settings)}: {int(value)} is outside {lowest} to {highest}.")
    for key in ("c1_name", "c2_name", "hold_name"):
        if key in settings and not isinstance(settings[key], str):
            problems.append(f"{field_label(key, settings)} must be text.")
    for key in BOOLEAN_KEYS:
        if key in settings and not isinstance(settings[key], bool):
            problems.append(f"{field_label(key, settings)} must be true or false.")
    if "sweep_mode" in settings and settings["sweep_mode"] not in SWEEP_MODES:
        problems.append(f"Variable order must be {SWEEP_MODES[0]!r} or {SWEEP_MODES[1]!r}, "
                        f"not {settings['sweep_mode']!r}.")
    return problems


def sweep_parameters(settings, gate_outputs, limits=None, fixed=None):
    """The parameters Begin passes to validate_dgs_parameters, for these settings. ``limits``:
    the channel limits (the Measurement setup's when None); ``fixed``: the other outputs'
    voltages, for difference limits."""
    return {
        'a': float(settings['coeff_a']), 'b': float(settings['coeff_b']),
        'c': float(settings['coeff_c']), 'd': float(settings['coeff_d']),
        'c1_start': float(settings['c1_start']), 'c1_end': float(settings['c1_end']),
        'c1_pts': int(settings['c1_pts']),
        'c2_start': float(settings['c2_start']), 'c2_end': float(settings['c2_end']),
        'c2_pts': int(settings['c2_pts']),
        'gate_outputs': dict(gate_outputs),
        'channel_limits': limits if limits is not None else measurement_setup.limits(),
        'fixed_setpoints': dict(fixed or {}),
        # B as an axis: the gates follow the other axis and the held variable; the magnet's window
        # is the Measurement setup's (gate_sweep_plan).
        'field_axis': field_axis(settings),
        'held_value': float(settings.get('hold_value', 0.0)),
    }


def axis_problems(settings, variables=None, keysight_only=False):
    """Why the entry's axes are not what the Measurement setup's variables of those names are
    now (their matrix and the outputs they use), or []. With B as an axis, the held variable
    takes its row of the matrix."""
    variables = measurement_setup.variables() if variables is None else variables
    names = matrix_names(settings)
    if [settings["c1_name"], settings["c2_name"]].count(FIELD_AXIS) > 1:
        return [f"Axes: only one axis can be the field {FIELD_AXIS}."]
    if field_axis(settings) and not names[int(field_axis(settings)[1]) - 1]:
        return ["Axes: B is an axis, but the entry holds no variable in its place."]
    try:
        outputs, matrix = gate_axes_matrix(variables, names, keysight_only=keysight_only)
    except ValueError as exc:
        return [f"Axes: {exc}"]
    recorded = tuple(float(settings[f"coeff_{key}"]) for key in "abcd")
    recorded_outputs = normalize_gate_outputs(settings["gate_outputs"])
    if any(abs(now - then) > 1e-9 for now, then in zip(matrix, recorded)) or outputs != recorded_outputs:
        def described(values, wiring):
            return "({:g}, {:g}; {:g}, {:g})".format(*values) + (f" on {gate_output_label(wiring[1])} and "
                                                                    f"{gate_output_label(wiring[2])}")
        return [f"{names[0]} and {names[1]} are not what they were when the entry was made: the entry has the "
                f"matrix {described(recorded, recorded_outputs)}, the Measurement setup's variables now give "
                f"{described(matrix, outputs)}. Replace the entry."]
    return []


def entry_problems(settings, *, gate_outputs, limits=None, fixed=None, source_modes=("VOLT", "VOLT"),
                   dac_connected=True, variables=None, keysight_only=False, field_axis_allowed=True,
                   magnet_problem=""):
    """Why this entry cannot run on the tab as it is set now; [] when it can.

    These are Begin's own checks, made before the first run: the whole sweep with
    validate_dgs_parameters (the channel limits of the Measurement setup, within the SMU's
    +/-210 V and the uVoltDAQ's +/-10 V; a singular matrix), voltage-source mode and a
    connected uVoltDAQ. Also every value must fit its field exactly, the tab must drive
    the gates from the outputs the entry was made with, and the setup's sweep variables of
    the entry's axis names must still give its matrix. With B as an axis, its fields must be
    within the Measurement setup's window and ``magnet_problem`` (why the tab's magnet cannot
    ramp now, as Begin checks it) must be empty. Nothing here touches an instrument.
    """
    if not isinstance(settings, dict):
        return ["The entry has no settings."]
    settings = completed(settings)
    problems = field_problems(settings)
    if problems:
        return problems
    try:
        recorded = normalize_gate_outputs(settings["gate_outputs"])
    except (AttributeError, TypeError, ValueError) as exc:
        return [f"Gate outputs: {exc}"]
    outputs = normalize_gate_outputs(gate_outputs)
    for axis in (1, 2):
        if recorded[axis] != outputs[axis]:
            problems.append(f"The entry was made with V{axis} on {gate_output_label(recorded[axis])}, but the "
                            f"tab drives V{axis} with {gate_output_label(outputs[axis])}. Check the wiring, "
                            "then set the tab's Output or replace the entry.")
    if field_axis(settings) and not field_axis_allowed:
        problems.append(f"This tab has no field axis: {FIELD_AXIS} cannot be an axis here.")
    problems.extend(axis_problems(settings, variables, keysight_only))
    if field_axis(settings) and magnet_problem:
        problems.append(magnet_problem)
    if tuple(source_modes) != ("VOLT", "VOLT"):
        problems.append("Gate sweeps require both DC sources in voltage mode.")
    if any(is_dac_output(outputs[axis]) for axis in (1, 2)) and not dac_connected:
        problems.append("The uVoltDAQ is not initialized. Connect it in the Device Manager.")
    try:
        dgs.validate_dgs_parameters(sweep_parameters(settings, outputs, limits, fixed))
    except (RuntimeError, TypeError, ValueError) as exc:
        problems.append(str(exc))
    return problems


def entry_summary(settings):
    """One line: the two axes, the matrix if it is not the identity, order, timing, end ramp;
    with B as an axis also the held variable, the field settle and Faraday compensation."""
    try:
        settings = completed(settings)

        def axis(number):
            key = f"c{number}"
            start, end, points = (float(settings[f"{key}_start"]), float(settings[f"{key}_end"]),
                                  int(settings[f"{key}_pts"]))
            name, unit = gate_name(settings, number), axis_unit(settings, number)
            return f"{name} {start:g} {unit}" if points == 1 else f"{name} {start:g} to {end:g} {unit} ({points})"
        parts = [f"{axis(1)} × {axis(2)}"]
        matrix = tuple(float(settings[f"coeff_{key}"]) for key in "abcd")
        if matrix != (1.0, 0.0, 0.0, 1.0):
            parts.append("matrix ({:g}, {:g}; {:g}, {:g})".format(*matrix))
        held = gate_name(settings, 1 if settings["sweep_mode"] == SWEEP_MODES[0] else 2)
        parts.append(f"hold {held}" + (", serpentine" if settings.get("serpentine") else ""))
        if field_axis(settings):
            parts.append(f"{settings['hold_name']} at {float(settings['hold_value']):g} V, "
                         f"{float(settings['field_settle']):g} s field settle"
                         + (f", Faraday {float(settings['faraday_rot']):g} deg/T" if settings["faraday_comp"] else ""))
        parts.append(f"{float(settings['exposure_time']):g} s exposure, "
                     f"{float(settings['settling_time']):g} s settling")
        ends = [text for key, text in (("ramp_to_zero", "0 V"), ("field_to_zero", "0 T"))
                if settings.get(key) and (key != "field_to_zero" or field_axis(settings))]
        if ends:
            parts.append("then " + " and ".join(ends))
        return " · ".join(parts)
    except (KeyError, TypeError, ValueError):
        return "(these settings cannot be read)"


def _axis_values(settings, key):
    points, start = int(settings[f"{key}_pts"]), float(settings[f"{key}_start"])
    return np.linspace(start, float(settings[f"{key}_end"]), points) if points > 1 else np.array([start])


def sweep_plan(settings, limits=None, fixed=None):
    """The sweep's plan (gate_sweep_plan) for these settings, as the sweep worker makes it."""
    params = sweep_parameters(settings, normalize_gate_outputs(settings.get("gate_outputs")), limits, fixed)
    params.update(sweep_mode=settings["sweep_mode"], serpentine=bool(settings.get("serpentine")))
    return dgs.plan_sweep(params)


def sweep_targets(settings, limits=None, fixed=None):
    """The physical (V1, V2) of every point the sweep measures, in the order the sweep worker
    visits them. Points beyond a channel limit are skipped, as in the sweep (gate_sweep_plan)."""
    plan = sweep_plan(completed(settings), limits, fixed)
    return np.array([(plan.v1[j, i], plan.v2[j, i]) for i, j in plan.order], dtype=float)


def entry_estimate(settings, start, rates, *, frames, overhead, end_ramp=False, limits=None, fixed=None,
                   field=math.nan):
    """(seconds, (V1, V2) afterwards): the Expected End model of sweep_timing, plus the end ramp.
    With B as an axis also each field ramp and settle, from ``field`` (T; NaN: the first ramp
    is not counted) at the Measurement setup's rate, and the end at 0 T."""
    settings = completed(settings)
    plan = sweep_plan(settings, limits, fixed)
    targets = np.array([(plan.v1[j, i], plan.v2[j, i]) for i, j in plan.order], dtype=float)
    extra = None
    if plan.field is not None:
        rate = measurement_setup.magnet().ramp_rate / 60.0
        extra = field_waits(plan.fields(), field, rate, float(settings["field_settle"]))
    estimate = SweepEstimate(targets, start, rates, exposure=float(settings["exposure_time"]),
                             frames=frames, settling=float(settings["settling_time"]), overhead=overhead,
                             extra=extra)
    seconds = estimate.total()
    if plan.field is not None and settings["field_to_zero"]:
        seconds += float(field_waits([0.0], plan.fields()[-1], rate, 0.0)[0])
    end = tuple(float(value) for value in targets[-1])
    if end_ramp or settings.get("ramp_to_zero"):
        # Both gates move together, each at its own rate: |V| / rate per gate.
        seconds += sum(abs(value) / rate for value, rate in zip(end, rates) if rate > 0)
        end = (0.0, 0.0)
    return seconds, end


def frames_per_point(data_root):
    """Frames per point, which Begin reads from the Single Spectra settings in value_storage."""
    try:
        with open(os.path.join(data_root, "value_storage"), "r") as f:
            stored = json.load(f)
        return max(1, int(stored.get("single_spectra", {}).get("num_spectra", stored.get("num_spectra", 1))))
    except Exception:
        return 1


class DualGateQueueAdapter(QueueAdapter):
    """The Dual-Gate Sweep tab in the queue. Begin's own path does the measuring."""
    key = DGS_TAB
    title = "Dual-Gate Sweep"

    def __init__(self, window, tab_index=1, parent=None):
        super().__init__(parent)
        self.window = window
        self.tab_index = tab_index
        self._running = False
        window.run_ended.connect(self._on_window_run_ended)

    def data_root(self):
        """The Dual-Gate module's folder for data/ and value_storage (tests redirect it)."""
        return dgs.parent_dir

    # --- Settings ---
    def capture(self):
        w = self.window
        # Text typed in a number field counts once it is read, as Enter or leaving the field does.
        for key in (*NUMBER_FIELDS, *POINT_FIELDS):
            getattr(w, FIELD_WIDGETS[key]).interpretText()
        settings = {}
        for key, name in FIELD_WIDGETS.items():
            widget = getattr(w, name)
            if key in ("c1_name", "c2_name"):
                settings[key] = widget.text()
            elif key == "hold_name":
                settings[key] = widget.name()
            elif key in POINT_FIELDS:
                settings[key] = int(widget.value())
            elif key in NUMBER_FIELDS:
                settings[key] = float(widget.value())
            elif key == "sweep_mode":
                settings[key] = widget.currentText()
            else:
                settings[key] = bool(widget.isChecked())
        settings["gate_outputs"] = {str(axis): w.gate_outputs[axis] for axis in (1, 2)}
        return settings

    def capture_problem(self):
        w = self.window
        if getattr(w, "plotter_mode", False):
            return "The Dual-Gate tab shows a saved file."
        if w.is_running or (w.ramp_worker is not None and w.ramp_worker.isRunning()):
            return "The Dual-Gate tab is measuring or ramping. Use the queue while it is idle."
        return None

    def problems(self, settings):
        w = self.window
        magnet_problem = ""
        if getattr(w.station, "magnet", None) is None:
            magnet_problem = "B is an axis, but the Oxford magnet is not initialized. Connect it in the Device Manager."
        elif completed(settings).get("faraday_comp") if isinstance(settings, dict) else False:
            missing = [name for name in ("rotator1", "rotator2") if getattr(w.station, name, None) is None]
            if missing:
                magnet_problem = f"Faraday compensation turns {' and '.join(missing)}, which is not initialized."
        return entry_problems(settings, gate_outputs=w.gate_outputs, limits=measurement_setup.limits(),
                              fixed=cl.known_setpoints(),
                              source_modes=w.known_source_modes(),
                              dac_connected=getattr(w.station, "dac", None) is not None,
                              variables=measurement_setup.variables(),
                              keysight_only=not w.allow_dac_gate_outputs,
                              field_axis_allowed=w.allow_field_axis, magnet_problem=magnet_problem)

    def summary(self, settings):
        return entry_summary(settings)

    def start_voltages(self):
        return self.window.start_voltages()

    def estimate(self, settings, start, end_ramp=False):
        try:
            root = self.data_root()
            frames = frames_per_point(root)
            stored = stored_point_overhead(os.path.join(root, "value_storage"))
            overhead = default_point_overhead(frames) if stored is None else stored
            rates = tuple(self.window.gate_ramp_rate(axis) for axis in (1, 2))
            # The field the tab last read (B as an axis: the first ramp starts there).
            field = float(getattr(self.window, "_last_polled_b", math.nan))
            return entry_estimate(settings, start, rates, frames=frames, overhead=overhead, end_ramp=end_ramp,
                                  limits=measurement_setup.limits(), fixed=cl.known_setpoints(), field=field)
        except Exception:
            return None, start

    def show(self, settings):
        """Put the settings in the fields as if typed, then save them as the fields' own handlers do.

        Only these fields change: no ramp rate, current limit, output, source mode or window,
        and no instrument command.
        """
        w = self.window
        settings = completed(settings)
        widgets = [getattr(w, name) for name in FIELD_WIDGETS.values()]
        blockers = [QtCore.QSignalBlocker(widget) for widget in widgets]
        try:
            for key, name in FIELD_WIDGETS.items():
                widget, value = getattr(w, name), settings[key]
                if key in ("c1_name", "c2_name"):
                    widget.setText(value)
                elif key == "hold_name":
                    widget.set_name(value)
                elif key in POINT_FIELDS:
                    widget.setValue(int(value))
                elif key in NUMBER_FIELDS:
                    widget.setValue(float(value))
                elif key == "sweep_mode":
                    widget.setCurrentText(value)
                else:
                    widget.setChecked(bool(value))
        finally:
            for blocker in blockers:
                blocker.unblock()
        # What on_timing_params_changed and on_sweep_range_changed do after an edit.
        w.stored_settings["exposure_time"] = w.exposure_box.value()
        w.stored_settings["settling_time"] = w.settling_box.value()
        # The axes: the setup's variables of the entry's names (problems() checks that they still
        # give the entry's matrix), which also put their coefficients in the matrix fields.
        for axis in (1, 2):
            combo = getattr(w, f"c{axis}_axis_combo")
            with QtCore.QSignalBlocker(combo):
                combo.set_name(settings[f"c{axis}_name"])
        w.remember_axes()  # the entry's axes and ranges are where a later change of unit starts
        w.apply_axis_variables()
        w.update_step_calculations()
        w.update_variable_names()
        w.update_coordinates_from_ui()
        w.reset_plot_scaling(reset_spectrum=False)
        w.save_storage()

    # --- Running ---
    def idle(self):
        w = self.window
        return not (w.is_running or w.is_paused
                    or (w.sweep_worker is not None and w.sweep_worker.isRunning())
                    or (w.ramp_worker is not None and w.ramp_worker.isRunning()))

    def start(self, settings, info, end_ramp=False):
        w = self.window
        if not self.idle():
            return "The Dual-Gate tab is busy."
        settings = completed(settings)
        if end_ramp:
            settings["ramp_to_zero"] = True
        self.show(settings)
        w.queued_run = dict(info)
        w.begin_blocked_reason = None
        try:
            w.begin_sweep()
        except Exception as exc:
            w.queued_run = None
            return f"{type(exc).__name__}: {exc}"
        if not w.is_running:
            w.queued_run = None
            return w.begin_blocked_reason or w.status_lbl.text() or "Begin did not start a run."
        self._running = True
        return None

    def stop_now(self):
        self.window.reset_sweep()

    def hold(self, held):
        w = self.window
        if held:
            w.set_inputs_enabled(False)
            w.begin_btn.setEnabled(False)
        elif not w.is_running:
            w.set_inputs_enabled(True)
            w.update_det_label()

    def progress(self):
        w = self.window
        return (int(w.progress_bar.value()), bool(w.is_paused)) if w.is_running else None

    def seconds_left(self):
        w = self.window
        return getattr(w, "sweep_seconds_left", None) if w.is_running else None

    def envelope(self):
        w = self.window
        smu = getattr(w.station, "smu", None)
        current_limits = {}
        for axis in (1, 2):
            channel = None if w.gate_is_dac(axis) else getattr(smu, f"ch{axis}", None)
            current_limits[str(axis)] = getattr(channel, "current_compliance_target", None)
        return {
            "gate_outputs": {str(axis): w.gate_outputs[axis] for axis in (1, 2)},
            "gate_limits_V": {str(axis): list(window) for axis, window in w.gate_limits().items()},
            "channel_limits": measurement_setup.limits().to_dict(),
            "sample_name": measurement_setup.sample_name(),
            "ramp_rates_V_per_s": {str(axis): w.gate_ramp_rate(axis) for axis in (1, 2)},
            "current_limits_A": current_limits,
            "source_modes": dict(zip(("1", "2"), w.known_source_modes())),
            "frames_per_point": frames_per_point(self.data_root()),
            "device_modes": measurement_device_modes(w.station),
        }

    def save_named_copy(self, complete):
        """The run under the name Save Dataset proposes, plus its start time, in data/<date>/."""
        w = self.window
        if not np.any(w.data_measured_mask):
            return None
        started = getattr(w, "measurement_started_at", None)
        directory = Path(measurement_data_dir(self.data_root(), started))
        name = dated_measurement_filename(w.default_sweep_filename(), started)
        base = name[:-3] if name.endswith(".h5") else name
        stamp = started.strftime("%H%M%S") if started is not None else time.strftime("%H%M%S")
        path = mq.unique_path(directory / f"{base.rstrip('_')}_{stamp}{'' if complete else '_interrupted'}.h5")
        return w.save_sweep_data(file_path=str(path))

    def _result(self):
        w = self.window
        targets = getattr(w, "last_gate_targets", None)
        return {"file": getattr(w, "last_autosave_path", None),
                "timing": getattr(w, "last_timing_text", None),
                "gates_after_V": list(targets) if targets is not None else None}

    def _on_window_run_ended(self, outcome, message):
        if not self._running:
            return  # A run started with the tab's own Begin.
        self._running = False
        w = self.window
        result = self._result()
        try:
            result["copy"] = self.save_named_copy(complete=outcome == "finished")
        except Exception as exc:  # The runner must still hear that the run ended.
            print(f"Measurement queue: the named copy was not saved ({exc}); the autosave holds the data.")
        finally:
            w.queued_run = None
        self.run_ended.emit(outcome, message, result)

    def abort(self, reason):
        """The dashboard closes during the run: autosave its data, as Stop would."""
        if not self._running:
            return {}
        self._running = False
        w = self.window
        try:
            w.trigger_autosave(was_interrupted=True)
            return self._result()
        finally:
            w.queued_run = None
