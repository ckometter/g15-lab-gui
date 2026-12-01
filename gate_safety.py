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
    """Preflight every gate target of a map against its output's range (the SMU's ±210 V, the
    uVoltDAQ's ±10 V), and return the outputs it drives, so a map without gate axes or held
    variables needs no gate output at all (map_gate_targets)."""
    import numpy as np
    import channel_limits as cl
    from drivers.qpg_uvoltdaq import DAC_RANGE_V

    targets = map_gate_targets(params, x_values, y_values)
    for output, values in targets.items():
        if output in ('smu:1', 'smu:2'):
            validate_gate_targets(values if output == 'smu:1' else 0.0, values if output == 'smu:2' else 0.0)
            continue
        bad = ~np.isfinite(values) | (np.abs(values) > DAC_RANGE_V)
        if np.any(bad):
            raise ValueError(f"{cl.OUTPUT_NAMES[output]}: a map target of {float(values[bad].flat[0]):g} V is outside "
                             f"its ±{DAC_RANGE_V:g} V range. Map blocked before any output changed.")
    return set(targets)


def map_gate_targets(params, x_values, y_values):
    """{output: V grid} (rows = y) of where a map takes the gates at each point.

    Its gate axes, sweep variables of the Measurement setup (params['variables']) or outputs
    (CH1 ... DAC3; V1 and V2 were CH1 and CH2 until 27 Nov 2026), and the variables it holds
    (params['held'], [(name, value)]) are solved together (sweep_variables.solve), so every
    point fixes each output they use: Keysight channels or uVoltDAQ DACs, at most two, which
    drive the gates V1 and V2 (dgs_gate_outputs.gate_slots). An output none of them uses is
    left out: it stays where it is. Until 27 Nov 2026 the maps applied the Dual-Gate matrix the
    wrong way round (V1 = a*Vc1 + b*Vc2), held the other virtual gate at 0 and drove only the
    Keysight. Raises ValueError when the variables do not fix their outputs, or use more than two.
    """
    import numpy as np
    import sweep_variables as sv
    from dgs_gate_outputs import gate_slots

    variables = params.get('variables')
    variables = variables if variables is not None else sv.Variables()
    x = np.asarray(x_values, dtype=float)[None, :]
    y = np.asarray(y_values, dtype=float)[:, None]
    shape = (y.shape[0], x.shape[1])
    settings = [(axis, np.broadcast_to(values, shape))
                for axis, values in ((params['x_param'], x), (params['y_param'], y)) if axis not in sv.OTHER_AXES]
    settings += [(name, float(value)) for name, value in params.get('held') or ()]
    if not settings:
        return {}
    volts = sv.solve(variables, settings)
    gate_slots(volts)  # at most two outputs
    return {output: np.broadcast_to(values, shape).astype(float) for output, values in volts.items()}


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
