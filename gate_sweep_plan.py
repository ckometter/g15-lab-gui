"""Which points of a dual-gate grid a sweep measures, and in what order.

Since 26 Nov 2026 a sweep whose grid crosses a channel limit still runs: it measures only
the points where both channels stay within their limits, row by row, so the measured
region need not be a rectangle. Before, any such point blocked the whole sweep. A
channel's limits are its gate window (Lowest / Highest in the GUI), the SMU's
+/-210 V and, for a uVoltDAQ output, the DAC's +/-10 V: one interval per channel.
Between two measured points a sweep ramps V1 and then V2, so every intermediate
voltage lies between two allowed values of the same channel and stays within its
limits as well.

Points a sweep does not measure stay NaN in its arrays. ``in_limits_mask`` records which
points it may visit and ``measured_mask`` which it did.
"""
from dataclasses import dataclass

import numpy as np

from dgs_gate_outputs import DAC_RANGE_V, is_dac_output, normalize_gate_outputs
from gate_safety import GATE_MAX_ABS_VOLTAGE_V, validate_gate_limits

LIMIT_TOLERANCE_V = 1e-9  # rounding in the matrix, as in gate_safety.check_gate_limits
HOLD_C2 = "Hold C2, sweep C1"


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


def channel_window(axis, params):
    """(lowest, highest) volts for one channel: its gate window, the SMU range and, when
    a uVoltDAQ output drives it, the DAC range."""
    lowest, highest = -float(GATE_MAX_ABS_VOLTAGE_V), float(GATE_MAX_ABS_VOLTAGE_V)
    window = (params.get('gate_limits') or {}).get(axis)
    if window is not None:
        low, high = validate_gate_limits(*window, axis)
        lowest, highest = max(lowest, low), min(highest, high)
    if is_dac_output(normalize_gate_outputs(params.get('gate_outputs'))[axis]):
        lowest, highest = max(lowest, -DAC_RANGE_V), min(highest, DAC_RANGE_V)
    return lowest, highest


@dataclass(frozen=True)
class SweepPlan:
    c1: np.ndarray          # coordinate values (c1_pts,)
    c2: np.ndarray          # coordinate values (c2_pts,)
    v1: np.ndarray          # channel 1 voltage at every grid point (c2_pts, c1_pts)
    v2: np.ndarray          # channel 2 voltage at every grid point (c2_pts, c1_pts)
    in_limits: np.ndarray   # True where both channels are within their limits (c2_pts, c1_pts)
    order: tuple            # (i, j) = (c1 index, c2 index) of every point to measure, in order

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


def plan_sweep(params):
    """The points a sweep measures and their order; raises only when none is within the
    limits (or the matrix is singular, or a gate window is invalid)."""
    c1, c2 = sweep_axes(params)
    grid_c1, grid_c2 = np.meshgrid(c1, c2)
    v1, v2 = transform_c_to_v(grid_c1, grid_c2, *(params[key] for key in ('a', 'b', 'c', 'd')))
    windows = {axis: channel_window(axis, params) for axis in (1, 2)}
    in_limits = np.ones(v1.shape, dtype=bool)
    for axis, values in ((1, v1), (2, v2)):
        lowest, highest = windows[axis]
        in_limits &= (np.isfinite(values) & (values >= lowest - LIMIT_TOLERANCE_V)
                      & (values <= highest + LIMIT_TOLERANCE_V))
    if not in_limits.any():
        allowed = ', '.join(f'channel {axis} {low:+g} to {high:+g} V' for axis, (low, high) in windows.items())
        raise ValueError(f"No point of this sweep is within the channel limits ({allowed}). "
                         "Change the sweep range, the matrix or the limits.")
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
    return SweepPlan(c1, c2, v1, v2, in_limits, tuple(order))
