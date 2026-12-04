"""Electrode coordinates, sweep plans and voltage limits shared by the gate-map tabs.

The capacitance-bridge and four-probe transport tabs sweep the same three
electrodes (top gate, bottom gate, sample). This module has no Qt or instrument
dependency. The conventions are those of the qcodes-qpg scripts
(``capacitance_measurement.py`` and ``include/rotated_basis.py``):

    n0 = (1 + delta) (Vt - Vs) + (1 - delta) (Vb - Vs)   normalized density, V
    p0 = (1 + delta) (Vt - Vs) - (1 - delta) (Vb - Vs)   normalized field, V
    delta = (Ct - Cb) / (Ct + Cb)                        gate asymmetry

One electrode is held at ``v_fixed`` and the other two follow from (n0, p0),
or, in direct mode, are swept directly. Every physical target of a sweep is
built and checked before anything moves; nothing is clipped.

Since 27 Nov 2026 the tabs sweep the Measurement setup's sweep variables instead
(build_variable_plan, sweep_variables.py): any two of them or of the wired outputs as
axes, the others held at a value, solved for the outputs wired to the electrodes. The
(n0, p0, delta) coordinates above remain for the files saved before. Since 2 Dec 2026 one
axis may be the magnet's field B (FIELD_AXIS): the electrodes then follow the other axis
and the held values only, and the plan holds the field of every point as well.
"""
from dataclasses import dataclass, field
import math

import numpy as np

import channel_limits as cl
import sweep_variables as sv

ELECTRODES = ("top", "bottom", "sample")
ELECTRODE_LABELS = {"top": "Top gate", "bottom": "Bottom gate", "sample": "Sample"}
ELECTRODE_SYMBOLS = {"top": "V_top", "bottom": "V_bottom", "sample": "V_sample"}

COORDINATE_MODES = ("density", "direct")  # files saved before 27 Nov 2026; since then "variables"
FIELD_AXIS = "B"  # the magnet's field, in tesla (one of sweep_variables.OTHER_AXES)
# Field targets are rounded to 0.1 mT, as the magnet driver's goto_field does; fields closer than
# FIELD_STEP_T count as one (no ramp, no settle).
FIELD_DECIMALS = 4
FIELD_STEP_T = 5e-5
# Each field ramp adds about this much to its travel: the wait for the controller to start, and
# the polling once it holds (magnet_field.FieldRamp).
FIELD_RAMP_OVERHEAD_S = 2.0


def axis_unit(name):
    """'T' for the field axis, 'V' for a sweep variable or output."""
    return "T" if name == FIELD_AXIS else "V"


# ---------------------------------------------------------------------------
# Electrode coordinates
# ---------------------------------------------------------------------------

def validate_delta(delta):
    delta = float(delta)
    if not math.isfinite(delta) or abs(delta) >= 1:
        raise ValueError("Gate asymmetry delta must be finite with |delta| < 1.")
    return delta


def validate_electrode(name):
    if name not in ELECTRODES:
        raise ValueError(f"Unknown electrode {name!r}; expected one of {ELECTRODES}.")
    return name


def swept_electrodes(fixed):
    """The two electrodes that follow the sweep, in the original script's order.

    vb fixed -> (top, sample), vt fixed -> (bottom, sample), vs fixed -> (top, bottom).
    """
    return {"bottom": ("top", "sample"), "top": ("bottom", "sample"),
            "sample": ("top", "bottom")}[validate_electrode(fixed)]


def electrode_voltages(n0, p0, *, delta, v_fixed, fixed):
    """Return (V_top, V_bottom, V_sample) for normalized density/field coordinates."""
    delta = validate_delta(delta)
    v_fixed = float(v_fixed)
    n0 = np.asarray(n0, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    top_minus_sample = (n0 + p0) / (2.0 * (1.0 + delta))
    bottom_minus_sample = (n0 - p0) / (2.0 * (1.0 - delta))
    fixed = validate_electrode(fixed)
    if fixed == "sample":
        vs = np.full(np.broadcast(n0, p0).shape, v_fixed)
        vt = vs + top_minus_sample
        vb = vs + bottom_minus_sample
    elif fixed == "bottom":
        vb = np.full(np.broadcast(n0, p0).shape, v_fixed)
        vs = vb - bottom_minus_sample
        vt = vs + top_minus_sample
    else:
        vt = np.full(np.broadcast(n0, p0).shape, v_fixed)
        vs = vt - top_minus_sample
        vb = vs + bottom_minus_sample
    return vt, vb, vs


def density_field(vt, vb, vs, *, delta):
    """Inverse transform: normalized (n0, p0) for electrode voltages."""
    delta = validate_delta(delta)
    top = np.asarray(vt, dtype=float) - np.asarray(vs, dtype=float)
    bottom = np.asarray(vb, dtype=float) - np.asarray(vs, dtype=float)
    return (1 + delta) * top + (1 - delta) * bottom, (1 + delta) * top - (1 - delta) * bottom


def direct_voltages(x, y, *, v_fixed, fixed):
    """Direct mode: x and y are the voltages of the two swept electrodes."""
    first, second = swept_electrodes(fixed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shape = np.broadcast(x, y).shape
    values = {fixed: np.full(shape, float(v_fixed)),
              first: np.broadcast_to(x, shape).astype(float),
              second: np.broadcast_to(y, shape).astype(float)}
    return values["top"], values["bottom"], values["sample"]


def coordinate_names(mode, fixed):
    if mode == "density":
        return "n0", "p0"
    if mode == "direct":
        return tuple(ELECTRODE_SYMBOLS[name] for name in swept_electrodes(fixed))
    raise ValueError(f"Unknown coordinate mode {mode!r}.")


def transform_description(mode, fixed, delta, v_fixed):
    """One-line human-readable statement of the active transform."""
    delta = validate_delta(delta)
    fixed_text = f"{ELECTRODE_SYMBOLS[fixed]} = {v_fixed:g} V (fixed)"
    if mode == "direct":
        a, b = swept_electrodes(fixed)
        return f"{ELECTRODE_SYMBOLS[a]} = x,  {ELECTRODE_SYMBOLS[b]} = y,  {fixed_text}"
    return (f"V_top - V_sample = (n0 + p0) / {2 * (1 + delta):.4g},  "
            f"V_bottom - V_sample = (n0 - p0) / {2 * (1 - delta):.4g},  {fixed_text}")


def axis_values(start, end, points):
    points = int(points)
    start, end = float(start), float(end)
    if points < 1:
        raise ValueError("Each sweep axis needs at least one point.")
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError("Sweep start and end values must be finite.")
    return np.linspace(start, end, points) if points > 1 else np.array([start])


@dataclass
class SweepPlan:
    """Complete target grid, in row = y, column = x layout, plus acquisition order."""
    mode: str
    fixed: str
    delta: float
    v_fixed: float
    x: np.ndarray
    y: np.ndarray
    vt: np.ndarray
    vb: np.ndarray
    vs: np.ndarray
    n0: np.ndarray
    p0: np.ndarray
    fast_axis: str
    serpentine: bool
    order: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))
    # "variables" mode: the axes' names and the held (name, value) pairs; n0 and p0 then hold
    # the x and y values of every point.
    x_name: str = ""
    y_name: str = ""
    held: tuple = ()
    # With B as an axis (field_axis "x" or "y"): the field of every point, in tesla; else None.
    field: np.ndarray = None
    field_axis: str = ""

    @property
    def shape(self):
        return len(self.y), len(self.x)

    @property
    def names(self):
        if self.mode == "variables":
            return self.x_name, self.y_name
        return coordinate_names(self.mode, self.fixed)

    @property
    def units(self):
        """('V' or 'T', 'V' or 'T'): the units of the x and y axes."""
        return tuple("T" if self.field_axis == axis else "V" for axis in ("x", "y"))

    def targets(self, iy, ix):
        return {"top": float(self.vt[iy, ix]), "bottom": float(self.vb[iy, ix]),
                "sample": float(self.vs[iy, ix])}

    def field_at(self, iy, ix):
        """The field (T) at this point, or None when B is not an axis."""
        return None if self.field is None else float(self.field[iy, ix])

    def ordered_fields(self):
        """The field of every point in acquisition order, or None when B is not an axis."""
        if self.field is None:
            return None
        return self.field[self.order[:, 0], self.order[:, 1]]

    def ordered_targets(self):
        """(N, 3) array of (V_top, V_bottom, V_sample) in acquisition order."""
        iy, ix = self.order[:, 0], self.order[:, 1]
        return np.column_stack([self.vt[iy, ix], self.vb[iy, ix], self.vs[iy, ix]])

    def lines(self):
        """Acquisition order grouped by slow-axis line: [(slow_index, [(iy, ix), ...]), ...]."""
        if not len(self.order):
            return []
        slow = self.order[:, 0] if self.fast_axis == "x" else self.order[:, 1]
        breaks = np.flatnonzero(np.diff(slow)) + 1
        return [(int(chunk[0, 0] if self.fast_axis == "x" else chunk[0, 1]),
                 [(int(iy), int(ix)) for iy, ix in chunk])
                for chunk in np.split(self.order, breaks)]


def build_sweep_plan(*, mode, fixed, delta, v_fixed, x_start, x_end, x_points,
                     y_start, y_end, y_points, fast_axis="x", serpentine=False):
    """Build every physical target before any hardware access."""
    if mode not in COORDINATE_MODES:
        raise ValueError(f"Unknown coordinate mode {mode!r}.")
    if fast_axis not in ("x", "y"):
        raise ValueError("Fast axis must be 'x' or 'y'.")
    fixed = validate_electrode(fixed)
    delta = validate_delta(delta)
    v_fixed = float(v_fixed)
    if not math.isfinite(v_fixed):
        raise ValueError("The fixed electrode voltage must be finite.")
    x = axis_values(x_start, x_end, x_points)
    y = axis_values(y_start, y_end, y_points)
    if x.size * y.size > 1_000_000:
        raise ValueError("A gate map is limited to 1,000,000 points.")
    xx, yy = np.meshgrid(x, y)
    if mode == "density":
        vt, vb, vs = electrode_voltages(xx, yy, delta=delta, v_fixed=v_fixed, fixed=fixed)
        n0, p0 = xx.copy(), yy.copy()
    else:
        vt, vb, vs = direct_voltages(xx, yy, v_fixed=v_fixed, fixed=fixed)
        n0, p0 = density_field(vt, vb, vs, delta=delta)
    ny, nx = len(y), len(x)
    if fast_axis == "x":
        iy, ix = np.divmod(np.arange(ny * nx), nx)
        if serpentine:
            ix = np.where(iy % 2 == 1, nx - 1 - ix, ix)
    else:
        ix, iy = np.divmod(np.arange(ny * nx), ny)
        if serpentine:
            iy = np.where(ix % 2 == 1, ny - 1 - iy, iy)
    order = np.column_stack([iy, ix]).astype(int)
    return SweepPlan(mode, fixed, delta, v_fixed, x, y, np.array(vt), np.array(vb),
                     np.array(vs), np.array(n0), np.array(p0), fast_axis, bool(serpentine), order)


def acquisition_order(nx, ny, fast_axis, serpentine):
    """(N, 2) array of (iy, ix): the fast axis inner, every second line reversed with serpentine."""
    if fast_axis == "x":
        iy, ix = np.divmod(np.arange(ny * nx), nx)
        if serpentine:
            ix = np.where(iy % 2 == 1, nx - 1 - ix, ix)
    else:
        ix, iy = np.divmod(np.arange(ny * nx), ny)
        if serpentine:
            iy = np.where(ix % 2 == 1, ny - 1 - iy, iy)
    return np.column_stack([iy, ix]).astype(int)


def build_variable_plan(*, variables, wiring, x_axis, y_axis, held=(), v_external=0.0, x_start, x_end,
                        x_points, y_start, y_end, y_points, fast_axis="x", serpentine=False):
    """Every electrode target of a sweep of two sweep variables (or wired outputs), with the
    ``held`` (name, value) pairs, before any hardware access.

    The variables are solved together for the outputs wired to the electrodes
    (sweep_variables.solve); together they must fix every wired output. An electrode wired to
    no output ("none") is held externally at ``v_external``. One axis may be the field B
    (FIELD_AXIS, in tesla): the outputs then follow the other axis and the held values, and
    ``plan.field`` holds the field of every point, rounded to 0.1 mT.
    """
    if fast_axis not in ("x", "y"):
        raise ValueError("Fast axis must be 'x' or 'y'.")
    v_external = float(v_external)
    if not math.isfinite(v_external):
        raise ValueError("The voltage of an electrode held externally must be finite.")
    if x_axis == FIELD_AXIS and y_axis == FIELD_AXIS:
        raise ValueError(f"Only one axis can be the field {FIELD_AXIS}.")
    for name, label in ((x_axis, "X"), (y_axis, "Y")):
        if not name or (name in sv.OTHER_AXES and name != FIELD_AXIS):
            raise ValueError(f"The {label} axis must be a sweep variable of the Measurement setup, a wired output "
                             f"or the field {FIELD_AXIS}.")
    if x_axis == FIELD_AXIS:
        x_start, x_end = round(float(x_start), FIELD_DECIMALS), round(float(x_end), FIELD_DECIMALS)
    if y_axis == FIELD_AXIS:
        y_start, y_end = round(float(y_start), FIELD_DECIMALS), round(float(y_end), FIELD_DECIMALS)
    x = axis_values(x_start, x_end, x_points)
    y = axis_values(y_start, y_end, y_points)
    if x.size * y.size > 1_000_000:
        raise ValueError("A gate map is limited to 1,000,000 points.")
    driven = {role: wiring.get(role) for role in ELECTRODES if wiring.get(role) not in (None, "none")}
    outputs = tuple(output for output in cl.OUTPUTS if output in set(driven.values()))
    xx, yy = np.meshgrid(x, y)
    held = tuple((str(name), float(value)) for name, value in held)
    field_axis = "x" if x_axis == FIELD_AXIS else "y" if y_axis == FIELD_AXIS else ""
    settings = [(name, grid) for name, grid in ((x_axis, xx), (y_axis, yy)) if name != FIELD_AXIS] + list(held)
    for name, _values in settings:
        variable = variables.require(name)
        stray = [output for output in variable.outputs if output not in outputs]
        if stray:
            raise ValueError(f"{variable.name} uses {sv.output_list(stray)}, which no electrode is wired to here.")
    volts = sv.solve(variables, settings, required=outputs)
    # With a field axis, a held value is the same at every point: broadcast it to the grid.
    grids = {role: (np.broadcast_to(np.asarray(volts[driven[role]], dtype=float), xx.shape).copy()
                    if role in driven else np.full(xx.shape, v_external)) for role in ELECTRODES}
    order = acquisition_order(len(x), len(y), fast_axis, serpentine)
    field = None
    if field_axis:
        field = np.round(xx if field_axis == "x" else yy, FIELD_DECIMALS)
    return SweepPlan("variables", None, None, v_external, x, y, grids["top"], grids["bottom"], grids["sample"],
                     xx.copy(), yy.copy(), fast_axis, bool(serpentine), order,
                     x_name=str(x_axis), y_name=str(y_axis), held=held, field=field, field_axis=field_axis)


# ---------------------------------------------------------------------------
# Voltage protection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ElectrodeLimits:
    """Limits on the three electrode voltages, for scripts.

    The GUI tabs no longer use this: since 26 Nov 2026 they take the Measurement setup's
    channel limits per output (channel_limits.py), which the drivers enforce as well.
    The dielectric limits bound the voltage across each gate dielectric
    (|V_top - V_sample| and |V_bottom - V_sample|). All three are convex, so
    straight-line (coordinated) ramps between valid targets stay valid.
    """
    max_abs: float = 10.0
    max_top_sample: float = 10.0
    max_bottom_sample: float = 10.0

    def __post_init__(self):
        for name in ("max_abs", "max_top_sample", "max_bottom_sample"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Electrode voltage limits must be finite and positive.")

    def check(self, vt, vb, vs, *, output_caps=None, context="Target"):
        """Raise ValueError naming the first violation; never clip."""
        values = {"top": np.asarray(vt, dtype=float), "bottom": np.asarray(vb, dtype=float),
                  "sample": np.asarray(vs, dtype=float)}
        caps = dict(output_caps or {})
        for name, array in values.items():
            cap = min(self.max_abs, caps.get(name, math.inf))
            bad = ~np.isfinite(array) | (np.abs(array) > cap + 1e-12)
            if np.any(bad):
                value = array[bad].flat[0]
                raise ValueError(f"{context}: {ELECTRODE_LABELS[name]} would reach {value:.6g} V, "
                                 f"outside the ±{cap:g} V limit. Nothing was moved.")
        for name, limit in (("top", self.max_top_sample), ("bottom", self.max_bottom_sample)):
            difference = values[name] - values["sample"]
            bad = np.abs(difference) > limit + 1e-12
            if np.any(bad):
                value = difference[bad].flat[0]
                raise ValueError(f"{context}: |{ELECTRODE_SYMBOLS[name]} - V_sample| would reach "
                                 f"{abs(value):.6g} V, above the {limit:g} V dielectric limit. "
                                 "Nothing was moved.")


def plan_summary(plan):
    """Extremes over the whole sweep, for the pre-start preview; with B as an axis also the
    field's span ("field") and how many field ramps the sweep makes ("field_ramps")."""
    def span(array):
        return float(np.nanmin(array)), float(np.nanmax(array))
    summary = {
        "top": span(plan.vt), "bottom": span(plan.vb), "sample": span(plan.vs),
        "top_sample": float(np.nanmax(np.abs(plan.vt - plan.vs))),
        "bottom_sample": float(np.nanmax(np.abs(plan.vb - plan.vs))),
        "points": int(plan.vt.size),
    }
    fields = plan.ordered_fields()
    if fields is not None:
        summary["field"] = span(plan.field)
        summary["field_ramps"] = int(np.count_nonzero(np.abs(np.diff(fields)) > FIELD_STEP_T))
    return summary


def interpolate_path(start, target, max_step):
    """Straight-line electrode path with no component changing more than max_step."""
    max_step = float(max_step)
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("The coordinated ramp step must be positive.")
    distance = max(abs(target[name] - start[name]) for name in target)
    count = max(1, math.ceil(distance / max_step - 1e-12))
    return [{name: (target[name] if index == count else
                    start[name] + (target[name] - start[name]) * index / count)
             for name in target} for index in range(1, count + 1)]


def estimate_duration(plan, *, point_settle, line_settle, ramp_rate, point_overhead=0.15, field_rate=None,
                      field_settle=0.0):
    """Rough run time in seconds: settling, read overhead and ramp travel.

    ``ramp_rate`` is one rate (V/s) or a dict role -> rate. Coordinated moves
    ramp the electrodes in turn within each small step, so travel times add.
    With B as an axis, ``field_rate`` (T/s) and ``field_settle`` (s) add every field ramp
    between points; the ramp to the first point's field is not known before Begin.
    """
    rates = ramp_rate if isinstance(ramp_rate, dict) else {role: ramp_rate for role in ELECTRODES}
    rates = np.array([max(float(rates.get(role, math.inf)), 1e-6) for role in ELECTRODES])
    total = len(plan.order) * (float(point_settle) + point_overhead)
    if len(plan.order):
        slow = plan.order[:, 0] if plan.fast_axis == "x" else plan.order[:, 1]
        total += (1 + np.count_nonzero(np.diff(slow))) * float(line_settle)
        travel = np.abs(np.diff(plan.ordered_targets(), axis=0)).sum(axis=0)
        total += float(np.sum(travel / rates))
    fields = plan.ordered_fields()
    if fields is not None and field_rate:
        steps = np.abs(np.diff(fields))
        steps = steps[steps > FIELD_STEP_T]
        total += float(steps.sum()) / max(float(field_rate), 1e-9)
        total += len(steps) * (FIELD_RAMP_OVERHEAD_S + float(field_settle))
    return total
