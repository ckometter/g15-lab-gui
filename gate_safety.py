"""Gate current/ramp protection and the SMU's supported voltage range.

Checks apply to physical SMU channels, after any plotted-coordinate transform.
Current and ramp settings must not be overridden by saved measurement metadata.
"""
import math

GATE_CURRENT_COMPLIANCE_A = 100e-9
GATE_MIN_CURRENT_COMPLIANCE_A = 1e-9
GATE_MAX_CURRENT_COMPLIANCE_A = 3.0
# Instrument ranges, rather than sample-specific caps; those are the channel limits of the
# Measurement setup (channel_limits.py). The uVoltDAQ's range is defined here, not in its driver,
# so that channel_limits, which the drivers call, needs no driver import.
GATE_MAX_ABS_VOLTAGE_V = 210
DAC_RANGE_V = 10.0
GATE_MAX_RAMP_STEP_V = 0.05
DEFAULT_GATE_RAMP_RATE_V_PER_S = 0.1


class GateRampCancelled(RuntimeError):
    """The ramp stopped at its last intermediate setpoint, not its target."""


def validate_current_compliance(value):
    """Validate a user-selected DC current limit before any instrument command."""
    current = float(value)
    if not math.isfinite(current) or not GATE_MIN_CURRENT_COMPLIANCE_A <= current <= GATE_MAX_CURRENT_COMPLIANCE_A:
        raise ValueError('Current compliance must be finite and between 1 nA and 3 A.')
    return current


def validate_gate_voltage(value, channel=None):
    """Return a finite physical gate voltage or fail before hardware access."""
    voltage = float(value)
    label = f"Channel {channel}" if channel is not None else "Gate channel"
    if not math.isfinite(voltage) or abs(voltage) > GATE_MAX_ABS_VOLTAGE_V:
        raise ValueError(f"{label}: voltage must be finite and within the SMU "
                         f"range of +/-{GATE_MAX_ABS_VOLTAGE_V:g} V.")
    return voltage


def validate_gate_targets(channel_1_values, channel_2_values):
    """Validate both complete physical-voltage grids before starting a sweep."""
    import numpy as np

    for channel, values in enumerate((channel_1_values, channel_2_values), 1):
        array = np.asarray(values, dtype=float)
        invalid = ~np.isfinite(array) | (np.abs(array) > GATE_MAX_ABS_VOLTAGE_V)
        if np.any(invalid):
            validate_gate_voltage(array[invalid].flat[0], channel)


def validate_positive_ramp_value(value, label):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be finite and greater than zero; "
                         "an invalid ramp cannot become a voltage jump.")
    return number


def validate_map_gate_targets(params, x_values, y_values):
    """Preflight every direct and forward-transformed map gate target.

    Map modules historically use a forward transform. Keep that convention and
    validate intermediate direct writes too when a virtual axis also appears.
    Return the physical channels used, so nongate maps need no connected SMU.
    """
    import numpy as np

    px, py = params['x_param'], params['y_param']
    x = np.asarray(x_values, dtype=float)[None, :]
    y = np.asarray(y_values, dtype=float)[:, None]
    channels = set()
    for axis, values in ((px, x), (py, y)):
        if axis in ('V1', 'V2'):
            channel = int(axis[-1])
            validate_gate_targets(values if channel == 1 else 0,
                                  values if channel == 2 else 0)
            channels.add(channel)
    c1_name, c2_name = params.get('c1_name', 'Vc1'), params.get('c2_name', 'Vc2')
    if px in ('Vc1', 'Vc2', c1_name, c2_name) or py in ('Vc1', 'Vc2', c1_name, c2_name):
        c1 = c2 = 0.0
        for axis, values in ((px, x), (py, y)):
            if axis in ('Vc1', c1_name):
                c1 = values
            elif axis in ('Vc2', c2_name):
                c2 = values
        v1 = params.get('coeff_a', 1.0) * c1 + params.get('coeff_b', 0.0) * c2
        v2 = params.get('coeff_c', 0.0) * c1 + params.get('coeff_d', 1.0) * c2
        validate_gate_targets(v1, v2)
        channels.update((1, 2))
    return channels


def map_gate_targets(params, x_values, y_values):
    """{1: V, 2: V} grids (rows = y) of where a map takes the Keysight channels it drives at each
    point, for the channel limits. A virtual-gate axis sets both channels (by the forward
    transform), after any direct V1/V2 axis, so then both end there; otherwise each direct
    axis sets its channel, the y axis last."""
    import numpy as np

    px, py = params['x_param'], params['y_param']
    x = np.asarray(x_values, dtype=float)[None, :]
    y = np.asarray(y_values, dtype=float)[:, None]
    shape = (y.shape[0], x.shape[1])
    first = ('Vc1', params.get('c1_name', 'Vc1'))
    second = ('Vc2', params.get('c2_name', 'Vc2'))
    if px in first + second or py in first + second:
        c1, c2 = np.zeros(shape), np.zeros(shape)
        for axis, values in ((px, x), (py, y)):
            if axis in first:
                c1 = np.broadcast_to(values, shape).astype(float)
            elif axis in second:
                c2 = np.broadcast_to(values, shape).astype(float)
        return {1: params.get('coeff_a', 1.0) * c1 + params.get('coeff_b', 0.0) * c2,
                2: params.get('coeff_c', 0.0) * c1 + params.get('coeff_d', 1.0) * c2}
    targets = {}
    for axis, values in ((px, x), (py, y)):
        if axis in ('V1', 'V2'):
            targets[int(axis[1])] = np.broadcast_to(values, shape).astype(float)
    return targets


# An output's (lowest, highest) voltage until the user sets it, also used in place of a
# missing or unusable saved value (channel_limits.py).
DEFAULT_GATE_LIMITS_V = (-1.0, 1.0)


def validate_gate_limits(lowest, highest, channel=None, max_abs=GATE_MAX_ABS_VOLTAGE_V, label=None):
    """A user's voltage window for one output: lowest <= 0 V <= highest, within its range.

    Both sides include 0 V: switching an output on and the optional end ramp pass through it.
    ``max_abs`` is the instrument's range (the SMU's 210 V by default, the uVoltDAQ's 10 V).
    """
    lowest, highest, max_abs = float(lowest), float(highest), float(max_abs)
    label = label or (f"Channel {channel}" if channel is not None else "Gate channel")
    if not (math.isfinite(lowest) and -max_abs <= lowest <= 0):
        raise ValueError(f"{label}: the lowest voltage must be between -{max_abs:g} V and 0 V.")
    if not (math.isfinite(highest) and 0 <= highest <= max_abs):
        raise ValueError(f"{label}: the highest voltage must be between 0 V and +{max_abs:g} V.")
    return lowest, highest
# Targets are checked against these windows by channel_limits.ChannelLimits.check().
