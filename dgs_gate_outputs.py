"""Dual-gate sweep outputs: a Keysight channel or a uVoltDAQ DAC output per gate.

V1 is driven by Keysight CH1 or one uVoltDAQ DAC output, V2 by Keysight CH2
or another DAC output. A DAC output is wrapped in ``DacGateChannel``, which
offers the Keysight channel calls the DGS uses, so the sweep's ramp,
pause/resume, stop and final ramp to 0 V logic runs unchanged. The uVoltDAQ
only sources voltage: it has no current measurement, output switch or current
compliance. Its current therefore reads NaN, and its voltage readback is the
DAC setpoint (``GET_DAC``), not a measured voltage.
"""
import math

import numpy as np

import channel_limits as cl
from drivers.qpg_uvoltdaq import DAC_RANGE_V, validate_dac_voltage
from gate_safety import (DEFAULT_GATE_RAMP_RATE_V_PER_S, validate_gate_voltage,
                         validate_positive_ramp_value)

DEFAULT_GATE_OUTPUTS = {1: "smu:1", 2: "smu:2"}
DAC_CHANNELS = (0, 1, 2, 3)


def gate_output_options(axis):
    """(key, label) choices for gate V1 or V2. Keysight channels keep their gate."""
    return ([(f"smu:{axis}", f"Keysight CH{axis}")]
            + [(f"dac:{number}", f"uVoltDAQ DAC{number}") for number in DAC_CHANNELS])


def gate_output_label(key):
    kind, _, number = str(key).partition(":")
    return f"Keysight CH{number}" if kind == "smu" else f"uVoltDAQ DAC{number}"


def is_dac_output(key):
    return str(key).startswith("dac:")


def dac_number(key):
    return int(str(key).partition(":")[2])


def normalize_gate_outputs(outputs=None):
    """Return {1: key, 2: key}; reject unknown outputs and one DAC driving both gates."""
    outputs = outputs or {}
    result = {}
    for axis in (1, 2):
        key = outputs.get(axis, outputs.get(str(axis), DEFAULT_GATE_OUTPUTS[axis]))
        if key not in dict(gate_output_options(axis)):
            raise ValueError(f"V{axis}: unknown gate output {key!r}.")
        result[axis] = key
    if result[1] == result[2]:
        raise ValueError(f"V1 and V2 cannot both be driven by {gate_output_label(result[1])}.")
    return result


def gate_axes_matrix(variables, names, keysight_only=False):
    """({1: output, 2: output}, (a, b, c, d)) for the Dual-Gate axes called ``names``.

    Each axis is a sweep variable of the Measurement setup or an output (sweep_variables.py);
    together they must use exactly two outputs, one able to drive V1 (Keysight CH1 or a DAC)
    and one V2 (Keysight CH2 or a DAC). Then axis 1 = a*V1 + b*V2 and axis 2 = c*V1 + d*V2,
    the matrix the sweep inverts. Raises ValueError naming what is wrong.
    """
    import sweep_variables as sv

    first, second = (variables.require(name) for name in names)
    if first.name == second.name:
        raise ValueError(f"Both axes are {first.name}; choose two different variables.")
    used = sv.used_outputs((first, second))
    if len(used) != 2:
        uses = ("only " if len(used) < 2 else "") + sv.output_list(used)
        raise ValueError(f"A dual-gate sweep drives two outputs, but {first.name} and {second.name} use {uses}.")
    if keysight_only and set(used) != {"smu:1", "smu:2"}:
        raise ValueError(f"Position scans drive both gates with the Keysight only, but {first.name} and "
                         f"{second.name} use {sv.output_list(used)}.")
    outputs = normalize_gate_outputs(gate_slots(used))
    if not sv.independent((first, second)):
        raise ValueError(f"{first.name} and {second.name} depend on each other, so they do not fix "
                         f"{sv.output_list(used)}.")
    matrix = (first.coefficient(outputs[1]), first.coefficient(outputs[2]),
              second.coefficient(outputs[1]), second.coefficient(outputs[2]))
    return outputs, matrix


def gate_slots(outputs):
    """{1: key, 2: key}: the gates V1 and V2 for the outputs a sweep drives, at most two, routed as
    the Dual-Gate sweep routes them: Keysight CH1 drives V1 and CH2 drives V2, DAC outputs take
    the free gates in order. A gate that no output takes keeps its Keysight channel, which is
    then only read, never written. Raises ValueError for more than two outputs."""
    used = tuple(output for output in cl.OUTPUTS if output in set(outputs))
    if len(used) > 2:
        names = ", ".join(cl.SHORT_NAMES[output] for output in used)
        raise ValueError(f"A gate sweep drives at most two outputs, but these variables use {names}.")
    slots = {axis: key for axis, key in ((1, "smu:1"), (2, "smu:2")) if key in used}
    rest = [key for key in used if key not in slots.values()]
    for axis in (1, 2):
        if axis not in slots:
            slots[axis] = rest.pop(0) if rest else f"smu:{axis}"
    return slots


def slot_channels(station, slots, driven, ramp_rates=None):
    """{axis: channel} for the gates of ``slots``: a driven DAC output as a DacGateChannel at its
    ramp rate (``ramp_rates`` {output: V/s}, the Measurement setup's), a Keysight output as its
    channel. A gate that drives nothing is read through its Keysight channel when there is an
    SMU, else None."""
    ramp_rates = ramp_rates or {}
    channels = {}
    for axis in (1, 2):
        key = slots[axis]
        if key in driven or getattr(station, "smu", None) is not None:
            channels[axis] = resolve_gate_channel(station, key, axis,
                                                  ramp_rates.get(key, DEFAULT_GATE_RAMP_RATE_V_PER_S))
        else:
            channels[axis] = None
    return channels


def require_driven_gates_ready(channels, slots, driven):
    """Before any write: each driven Keysight gate in voltage mode at a valid voltage, each driven
    DAC setpoint readable and within range; then the current compliance of the driven Keysight
    channels. A gate that drives nothing is left untouched."""
    for axis in (1, 2):
        if slots[axis] not in driven:
            continue
        channel = channels[axis]
        if is_dac_output(slots[axis]):
            channel.validate_setpoint()
        else:
            if channel.source_mode() != "VOLT":
                raise RuntimeError(f"{gate_output_label(slots[axis])} is not in voltage-source mode. "
                                   "Gate sweep blocked.")
            validate_gate_voltage(channel.volt(), axis)
    for axis in (1, 2):
        if slots[axis] in driven and not is_dac_output(slots[axis]):
            channels[axis].enforce_current_compliance()


def read_gate_point(channel, label="gate"):
    """(current A, voltage V) of a map's gate at a point (slot_channels gives the channel). A
    Keysight channel is read while its output is on; while it is off both are 0, as the Dual-Gate
    sweep records them. A DAC gives its setpoint and a NaN current: it has no current readback.
    Without a channel (no Keysight, and the gate drives nothing), or when the reading fails, the
    current is NaN and the voltage 0. Until 8 Dec 2026 those currents were recorded as 0 A."""
    if channel is None:
        return math.nan, 0.0
    try:
        if not bool(channel.output()):
            return 0.0, 0.0
        return channel.measure_curr(), channel.measure_volt()
    except Exception as e:
        print(f"{label}: could not be read ({e}); its current is recorded as NaN.")
        return math.nan, 0.0


def uses_keysight(outputs):
    return any(not is_dac_output(key) for key in outputs.values())


def validate_gate_output_targets(v1, v2, outputs):
    """Reject any DAC-driven gate target outside the DAC range, before any write."""
    for axis, values in ((1, v1), (2, v2)):
        if not is_dac_output(outputs[axis]):
            continue
        array = np.asarray(values, dtype=float)
        invalid = ~np.isfinite(array) | (np.abs(array) > DAC_RANGE_V)
        if np.any(invalid):
            raise ValueError(
                f"V{axis} is driven by {gate_output_label(outputs[axis])}: a target of "
                f"{float(array[invalid].flat[0]):g} V is outside its ±{DAC_RANGE_V:g} V range. "
                "Sweep blocked before any output changed.")


class _DacRampedSet:
    """``channel.set_r.volt(target)``, as for a Keysight channel."""

    def __init__(self, gate):
        self._gate = gate

    def volt(self, target, callback=None):
        self._gate.ramp_to(target, callback=callback)


class _NoFrontPanel:
    """The DAC has no front-panel remote lock to release."""

    def return_to_local(self):
        pass


class DacGateChannel:
    """A uVoltDAQ DAC output standing in for a Keysight channel in the DGS.

    Ramps use the DAC driver's protected ramp (steps of at most the gate-safety
    step at this gate's ramp rate, final setpoint confirmed). Its stop flag is
    the DAC channel's own, so a sweep's pause/stop cancels the ramp.
    """

    def __init__(self, dac, number, axis, ramp_rate=DEFAULT_GATE_RAMP_RATE_V_PER_S):
        self.dac = dac
        self.number = int(number)
        self.channel_num = int(axis)  # The gate (1 or 2), as a Keysight channel reports it.
        self.ramp_rate_value = validate_positive_ramp_value(ramp_rate, f"V{axis} ramp rate")
        self.label = f"uVoltDAQ DAC{self.number}"
        self.set_r = _DacRampedSet(self)
        self.parent = _NoFrontPanel()

    @property
    def channel(self):
        return self.dac.dac(self.number)

    @property
    def simulated(self):
        return bool(getattr(self.dac, "simulated", False))

    @property
    def ramp_stop_requested(self):
        return bool(self.channel.ramp_stop_requested)

    @ramp_stop_requested.setter
    def ramp_stop_requested(self, value):
        self.channel.ramp_stop_requested = bool(value)

    @property
    def ramping(self):
        return bool(self.channel.ramping)

    def ramp_to(self, target, callback=None):
        channel = self.channel
        channel.ramp_rate(self.ramp_rate_value)
        channel.ramp_to(target, callback=callback)

    def volt(self):
        return float(self.channel.voltage())

    def latest_volt(self):
        value = self.channel.voltage.get_latest()
        return 0.0 if value is None else float(value)

    def measure_volt(self):
        # The DAC outputs have no voltmeter: this is the confirmed setpoint.
        return self.volt()

    def measure_curr(self):
        return math.nan

    def output(self, *args):
        if args:
            raise RuntimeError(f"{self.label} has no output switch; it always drives its setpoint.")
        return True

    def source_mode(self, *args):
        if args and args[0] != "VOLT":
            raise RuntimeError(f"{self.label} can only source voltage.")
        return "VOLT"

    def validate_setpoint(self):
        """The present setpoint must be readable and within the DAC range."""
        return validate_dac_voltage(self.volt(), self.number)


def find_dac(station):
    dac = getattr(station, "dac", None)
    if dac is None:
        raise RuntimeError("The uVoltDAQ is not initialized. Connect it in the Device Manager.")
    return dac


def resolve_gate_channel(station, key, axis, ramp_rate=DEFAULT_GATE_RAMP_RATE_V_PER_S):
    """The channel driving gate V{axis}: ``smu.ch{axis}`` or a DacGateChannel."""
    if is_dac_output(key):
        return DacGateChannel(find_dac(station), dac_number(key), axis, ramp_rate)
    return getattr(station.smu, f"ch{axis}")


def require_gate_outputs_ready(gate, outputs):
    """Check both gates, then confirm Keysight compliance, before any voltage write.

    ``gate(axis)`` returns the channel driving that gate. Keysight channels must
    be in voltage mode at a valid voltage; DAC setpoints must be readable and
    within range. Only Keysight channels that drive a gate get their current
    compliance confirmed: an unused channel is left untouched.
    """
    for axis in (1, 2):
        channel = gate(axis)
        if is_dac_output(outputs[axis]):
            channel.validate_setpoint()
        else:
            if channel.source_mode() != "VOLT":
                raise RuntimeError(f"Channel {axis} is not in voltage-source mode. Gate sweep blocked.")
            validate_gate_voltage(channel.volt(), axis)
    for axis in (1, 2):
        if not is_dac_output(outputs[axis]):
            gate(axis).enforce_current_compliance()
