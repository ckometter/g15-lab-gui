"""Which points of a dual-gate grid a sweep measures, and in what order.

Since 26 Nov 2026 a sweep whose grid crosses a channel limit still runs: it measures only
the points where both channels stay within their limits, row by row, so the measured
region need not be a rectangle. Before, any such point blocked the whole sweep. The
limits are those of the Measurement setup (channel_limits.py) for the output driving each
gate, Keysight CH1/CH2 or a uVoltDAQ DAC: its window, within the instrument's range, and
any difference limit between the two outputs or with an output that stays where it is
(``fixed_setpoints``). Together they bound a convex region, so each row's allowed points
are one run of neighbours. Between two measured points a sweep ramps V1 and then V2; with a
difference limit between them, in the order (and steps) that keep it on the way
(channel_limits.plan_moves).

Points a sweep does not measure stay NaN in its arrays. ``in_limits_mask`` records which
points it may visit and ``measured_mask`` which it did.

Since 9 Dec 2026 one axis may be the magnet's field B (``field_axis`` "c1" or "c2"), as in
Capacitance and Transport (docs/FIELD_AXIS.md). The gates then follow the other axis and one
held variable (``held_value``), whose row of the matrix takes B's place, so they are the same
at every field. Every field must be within the Measurement setup's window.
"""
from dataclasses import dataclass

import numpy as np

import measurement_setup
from dgs_gate_outputs import normalize_gate_outputs
from electrode_sweep import FIELD_AXIS, FIELD_DECIMALS, FIELD_STEP_T

LIMIT_TOLERANCE_V = 1e-9  # rounding in the matrix, as channel_limits.TOLERANCE_V
HOLD_C2 = "Hold C2, sweep C1"
FIELD_AXES = ("c1", "c2")  # the axes B can be


def transform_c_to_v(vg1, vg2, a, b, c, d):
    """
    Convert virtual gate coordinates (vg1, vg2) to physical channel voltages (ch1, ch2).

    The matrix M is defined by the user as:
      VG1 = a * ch1 + b * ch2
      VG2 = c * ch1 + d * ch2

    To sweep at a given (vg1, vg2) we need the inverse:
      ch1 = ( d * vg1 - b * vg2) / det
      ch2 = (-c * vg1 + a * vg2) / det
    where det = a*d - b*c.

    Raises ValueError if the matrix is singular (det ≈ 0).
    """
    if not np.isfinite([a, b, c, d]).all():
        raise ValueError('Gate transformation coefficients must be finite.')
    det = a * d - b * c
    if abs(det) < 1e-9:
        raise ValueError(
            f"Gate transformation matrix is singular (det={det:.2e}). "
            "Adjust coefficients so that a·d − b·c ≠ 0."
        )
    ch1 = ( d * vg1 - b * vg2) / det
    ch2 = (-c * vg1 + a * vg2) / det
    return ch1, ch2


def sweep_axes(params):
    """The c1 and c2 values of a sweep's grid, exactly as the sweep steps through them."""
    def axis(name):
        start, end, points = params[f'{name}_start'], params[f'{name}_end'], int(params[f'{name}_pts'])
        return np.linspace(start, end, points) if points > 1 else np.array([start], dtype=float)
    return axis('c1'), axis('c2')


def sweep_limits(params):
    """The ChannelLimits a sweep uses: params['channel_limits'] (the tab's snapshot of the
    Measurement setup), else the setup in use (only the instrument ranges without one)."""
    limits = params.get('channel_limits')
    return limits if limits is not None else measurement_setup.limits()


def channel_window(axis, params):
    """(lowest, highest) volts for gate V{axis}: the window of the output driving it."""
    return sweep_limits(params).window(normalize_gate_outputs(params.get('gate_outputs'))[axis])


def field_axis_of(params):
    """"c1" or "c2", the axis that is the magnet's field B, or ""."""
    axis = params.get('field_axis') or ''
    if axis not in ('',) + FIELD_AXES:
        raise ValueError(f"The field axis must be c1 or c2, not {axis!r}.")
    return axis


def magnet_settings(params):
    """The field window and ramp rate of a sweep with B as an axis: params['magnet'] (the
    MagnetSettings Begin took from the Measurement setup), else the setup's now."""
    magnet = params.get('magnet')
    if isinstance(magnet, dict):
        return measurement_setup.MagnetSettings.from_dict(magnet)
    return magnet if magnet is not None else measurement_setup.magnet()


@dataclass(frozen=True)
class SweepPlan:
    c1: np.ndarray          # coordinate values (c1_pts,)
    c2: np.ndarray          # coordinate values (c2_pts,)
    v1: np.ndarray          # channel 1 voltage at every grid point (c2_pts, c1_pts)
    v2: np.ndarray          # channel 2 voltage at every grid point (c2_pts, c1_pts)
    in_limits: np.ndarray   # True where both channels are within their limits (c2_pts, c1_pts)
    order: tuple            # (i, j) = (c1 index, c2 index) of every point to measure, in order
    # With B as an axis: the field of every grid point (T, rounded to 0.1 mT, (c2_pts, c1_pts)) and
    # which axis it is ("c1" or "c2"); else None and "".
    field: np.ndarray = None
    field_axis: str = ""

    @property
    def points(self):
        return len(self.order)

    @property
    def skipped(self):
        return int(self.in_limits.size) - self.points

    def summary(self):
        total = int(self.in_limits.size)
        if not self.skipped:
            return f"All {total} points are within the channel limits."
        return (f"{self.points} of {total} points are within the channel limits; "
                f"the other {self.skipped} are skipped.")

    def fields(self):
        """The field of every point the sweep measures, in its order; None without B."""
        if self.field is None:
            return None
        return np.array([self.field[j, i] for i, j in self.order], dtype=float)

    def field_ramps(self):
        """How many field ramps the sweep makes between its points (not the one to the first)."""
        fields = self.fields()
        if fields is None or fields.size < 2:
            return 0
        return int(np.count_nonzero(np.abs(np.diff(fields)) > FIELD_STEP_T))


def plan_sweep(params):
    """The points a sweep measures and their order; raises only when none is within the
    limits (or the matrix is singular, or the gate outputs are invalid). With B as an axis
    (``field_axis``), also when a field is outside the Measurement setup's window."""
    c1, c2 = sweep_axes(params)
    grid_c1, grid_c2 = np.meshgrid(c1, c2)
    field_axis = field_axis_of(params)
    # The gates' coordinates: B's place in the matrix is the held variable's, at its value.
    held = float(params.get('held_value', 0.0)) if field_axis else 0.0
    gate_c1 = np.full(grid_c1.shape, held) if field_axis == 'c1' else grid_c1
    gate_c2 = np.full(grid_c2.shape, held) if field_axis == 'c2' else grid_c2
    v1, v2 = transform_c_to_v(gate_c1, gate_c2, *(params[key] for key in ('a', 'b', 'c', 'd')))
    field = None
    if field_axis:
        field = np.round(grid_c1 if field_axis == 'c1' else grid_c2, FIELD_DECIMALS) + 0.0
        magnet_settings(params).check(field, context="Sweep")
    limits = sweep_limits(params)
    outputs = normalize_gate_outputs(params.get('gate_outputs'))
    targets = {outputs[1]: v1, outputs[2]: v2}
    fixed = {output: value for output, value in (params.get('fixed_setpoints') or {}).items()
             if output not in targets}
    in_limits = limits.allowed(targets, fixed=fixed)
    if not in_limits.any():
        allowed = ', '.join(f'channel {axis} {low:+g} to {high:+g} V'
                            for axis, (low, high) in ((axis, limits.window(outputs[axis])) for axis in (1, 2)))
        differences = [limit.text() for limit in limits.differences if set(limit.outputs) & set(targets)]
        if differences:
            allowed += '; ' + ', '.join(differences)
        raise ValueError(f"No point of this sweep is within the channel limits ({allowed}). "
                         "Change the sweep range, the matrix or the limits (Measurement setup).")
    hold_c2 = params.get('sweep_mode', HOLD_C2) == HOLD_C2
    rows = in_limits if hold_c2 else in_limits.T  # rows[outer, inner]
    order, visited_rows = [], 0
    for outer, row in enumerate(rows):
        inner = np.flatnonzero(row).tolist()
        if not inner:
            continue  # nothing of this row is within the limits
        # Serpentine alternates between the rows that are measured.
        if params.get('serpentine') and visited_rows % 2 == 1:
            inner.reverse()
        visited_rows += 1
        order.extend((k, outer) if hold_c2 else (outer, k) for k in inner)
    return SweepPlan(c1, c2, v1, v2, in_limits, tuple(order), field, field_axis)
