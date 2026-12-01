"""QPG uVoltDAQ 4O4I (four DAC outputs, four ADC inputs) with protected ramps.

Command set as in qcodes-qpg ``QPG_uVoltDAQ_4O4I.py``: ``GET_DAC,ch``,
``SET,ch,value`` and ``GET_ADC,ch``. Unlike that driver, a voltage write never
jumps: every write (``dac0.voltage(v)`` or ``ramp_to``) re-reads the actual
setpoint, moves in increments no larger than the gate-safety step at the
channel's ramp rate, and confirms the final setpoint. ``INITIALIZE`` is never
sent automatically, so existing output voltages are retained on connection;
``initialize_outputs()`` sends it only when asked (Device Manager button).
The optional ramp before it, ``ramp_outputs_to_zero()``, moves all outputs
together at ``INITIALIZE_RAMP_RATE_V_PER_S`` in the same small steps, reading
the setpoints only before and after.
"""
import contextlib
import math
import random
import threading
import time

import pyvisa
from qcodes.instrument import Instrument, InstrumentChannel, VisaInstrument

import channel_limits
from gate_safety import (DAC_RANGE_V, DEFAULT_GATE_RAMP_RATE_V_PER_S, GATE_MAX_RAMP_STEP_V,
                         GateRampCancelled, validate_positive_ramp_value)
READBACK_TOLERANCE_V = 1e-3
# The reply to INITIALIZE is not documented: wait this long for one line, then go on without.
INITIALIZE_REPLY_TIMEOUT_MS = 1500
# The ramp to 0 V before INITIALIZE: all outputs together, steps of at most GATE_MAX_RAMP_STEP_V
# (20 per second at 1 V/s), so 10 V takes about 10 s. At the 0.1 V/s gate default it took 100 s
# and more, as each output's step also waited and read back in turn (17 Nov 2026).
INITIALIZE_RAMP_RATE_V_PER_S = 1.0


class UVoltDacChannel(InstrumentChannel):
    def __init__(self, parent, name, channel):
        super().__init__(parent, name)
        self.channel = channel
        self.ramping = False
        self.ramp_stop_requested = False
        self._ramp_lock = threading.RLock()
        self._ramp_rate = DEFAULT_GATE_RAMP_RATE_V_PER_S
        self._ramp_step = GATE_MAX_RAMP_STEP_V
        self._sim_voltage = 0.0
        self.add_parameter("voltage", label=f"DAC {channel} voltage", unit="V",
                           get_cmd=self._get_voltage, set_cmd=lambda value: self.ramp_to(value))
        self.add_parameter("ramp_rate", label=f"DAC {channel} ramp rate", unit="V/s",
                           get_cmd=lambda: self._ramp_rate, set_cmd=self._set_ramp_rate)
        self.add_parameter("ramp_step", label=f"DAC {channel} ramp step", unit="V",
                           get_cmd=lambda: self._ramp_step, set_cmd=self._set_ramp_step)
        # This output in the channel limits of the Measurement setup (channel_limits.py).
        self.output_key = f"dac:{channel}"
        channel_limits.register_output(self.output_key, self, lambda dac: dac._get_voltage())

    def _set_ramp_rate(self, value):
        self._ramp_rate = validate_positive_ramp_value(value, "DAC ramp rate")

    def _set_ramp_step(self, value):
        value = validate_positive_ramp_value(value, "DAC ramp step")
        self._ramp_step = min(value, GATE_MAX_RAMP_STEP_V)

    def _get_voltage(self):
        if self.root_instrument.simulated:
            return self._sim_voltage
        return float(self.root_instrument.ask(f"GET_DAC,{self.channel}"))

    def _write_step(self, value):
        """Every voltage write passes here, so every one is checked against the channel limits."""
        value = validate_dac_voltage(value, self.channel)
        channel_limits.check_write(self.output_key, value)
        if self.root_instrument.simulated:
            self._sim_voltage = value
            channel_limits.note_setpoint(self.output_key, value)
            return
        response = self.root_instrument.ask(f"SET,{self.channel},{value:.9e}")
        if "ERR" in str(response).upper():
            raise RuntimeError(f"DAC {self.channel} rejected SET {value:g} V: {response!r}")
        channel_limits.note_setpoint(self.output_key, value)

    def _wait(self, seconds, keep_running):
        end = time.monotonic() + seconds
        while True:
            if self.ramp_stop_requested or not keep_running():
                raise GateRampCancelled(f"DAC {self.channel}: ramp stopped at its last setpoint.")
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.02))

    def ramp_to(self, target, *, keep_running=None, callback=None):
        """Ramp from the actual setpoint; cancellation keeps the last written step."""
        keep_running = keep_running or (lambda: True)
        target = validate_dac_voltage(target, self.channel)
        rate = validate_positive_ramp_value(self._ramp_rate, "DAC ramp rate")
        step = min(validate_positive_ramp_value(self._ramp_step, "DAC ramp step"), GATE_MAX_RAMP_STEP_V)
        with self._ramp_lock:
            self.ramping = True
            try:
                start = float(self._get_voltage())
                if not math.isfinite(start):
                    raise RuntimeError(f"DAC {self.channel}: non-finite setpoint readback; ramp blocked.")
                # The channel limits refuse the target before the first step, too.
                channel_limits.note_setpoint(self.output_key, start)
                channel_limits.check_write(self.output_key, target, present=start)
                count = math.ceil(abs(target - start) / step - 1e-12)
                previous = start
                for index in range(1, count + 1):
                    value = target if index == count else start + (target - start) * index / count
                    if not self.root_instrument.simulated:
                        self._wait(abs(value - previous) / rate, keep_running)
                    elif self.ramp_stop_requested or not keep_running():
                        raise GateRampCancelled(f"DAC {self.channel}: ramp stopped at its last setpoint.")
                    self._write_step(value)
                    self.voltage.cache.set(value)
                    previous = value
                    if callback is not None:
                        callback(value)
                if count:
                    actual = float(self._get_voltage())
                    if not math.isfinite(actual) or abs(actual - target) > READBACK_TOLERANCE_V:
                        raise RuntimeError(f"DAC {self.channel}: final setpoint not confirmed "
                                           f"(requested {target:g} V, read {actual:g} V). Operation blocked.")
            finally:
                self.ramping = False


class UVoltAdcChannel(InstrumentChannel):
    def __init__(self, parent, name, channel):
        super().__init__(parent, name)
        self.channel = channel
        self.add_parameter("voltage", label=f"ADC {channel} voltage", unit="V",
                           get_cmd=self._get_voltage)

    def _get_voltage(self):
        if self.root_instrument.simulated:
            return random.gauss(0.0, 2e-6)
        return float(self.root_instrument.ask(f"GET_ADC,{self.channel}"))


def validate_dac_voltage(value, channel=None):
    value = float(value)
    if not math.isfinite(value) or abs(value) > DAC_RANGE_V:
        label = f"DAC {channel}" if channel is not None else "DAC"
        raise ValueError(f"{label}: voltage must be finite and within ±{DAC_RANGE_V:g} V.")
    return value


class QPGuVoltDAQ(VisaInstrument):
    """Four protected DAC outputs (``dac0``..``dac3``) and four ADC inputs (``adc0``..``adc3``)."""

    def __init__(self, name, address, timeout=5.0, **kwargs):
        self._lock = threading.RLock()
        self.simulated = address == "simulated"
        if self.simulated:
            Instrument.__init__(self, name)
        else:
            kwargs.setdefault("terminator", "\r\n")
            super().__init__(name, address, timeout=timeout, **kwargs)
        for channel in range(4):
            self.add_submodule(f"dac{channel}", UVoltDacChannel(self, f"dac{channel}", channel))
        for channel in range(4):
            self.add_submodule(f"adc{channel}", UVoltAdcChannel(self, f"adc{channel}", channel))
        if self.simulated:
            print(f"Initialized QPG uVoltDAQ '{name}' in Simulation Mode.")
        else:
            self.connect_message()

    def dac(self, channel):
        return getattr(self, f"dac{int(channel)}")

    def adc(self, channel):
        return getattr(self, f"adc{int(channel)}")

    def setpoints(self):
        """{output: setpoint in V} for all four outputs, as the DAC reports them."""
        values = {channel: float(self.dac(channel).voltage()) for channel in range(4)}
        for channel, value in values.items():
            channel_limits.note_setpoint(f"dac:{channel}", value)
        return values

    @staticmethod
    def zero_ramp_seconds(setpoints):
        """How long ramp_outputs_to_zero() takes from these setpoints, apart from the DAC's replies."""
        largest = max((abs(value) for value in setpoints.values() if abs(value) > READBACK_TOLERANCE_V), default=0.0)
        return largest / INITIALIZE_RAMP_RATE_V_PER_S

    @staticmethod
    def _zero_ramp_order(state, targets):
        """The order of one step's writes: each SET moves one output, so with a difference limit
        between two moving outputs the order decides whether it holds in between."""
        guard = channel_limits.guard()
        if guard is not None:
            order = channel_limits.order_writes(guard.limits, state, targets,
                                                fixed=channel_limits.known_setpoints())
            if order is not None:
                return order + [key for key in targets if key not in order]
        return list(targets)

    def _wait_until(self, deadline, channels):
        while True:
            if any(channel.ramp_stop_requested for channel in channels):
                raise GateRampCancelled("uVoltDAQ: the ramp to 0 V stopped at its last setpoint.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.02))

    def ramp_outputs_to_zero(self, callback=None):
        """Ramp every nonzero output to 0 V together, along a straight line, before INITIALIZE.

        All moving outputs step at once, the largest by at most GATE_MAX_RAMP_STEP_V,
        at INITIALIZE_RAMP_RATE_V_PER_S, so the voltage between outputs only shrinks.
        Each step is one SET per moving output, sent on schedule so that the DAC's
        reply time overlaps the wait; the setpoints are read only before and after.
        callback(step, steps) after each step. Returns the start values.
        """
        start = self.setpoints()
        moving = {channel: value for channel, value in start.items() if abs(value) > READBACK_TOLERANCE_V}
        if not moving:
            return start
        largest = max(abs(value) for value in moving.values())
        steps = math.ceil(largest / GATE_MAX_RAMP_STEP_V - 1e-12)
        step_seconds = largest / steps / INITIALIZE_RAMP_RATE_V_PER_S
        channels = [self.dac(channel) for channel in sorted(moving)]
        with contextlib.ExitStack() as held:
            for channel in channels:
                held.enter_context(channel._ramp_lock)
                channel.ramping = True
            try:
                began = time.monotonic()
                state = {f"dac:{channel}": value for channel, value in moving.items()}
                for index in range(1, steps + 1):
                    if not self.simulated:
                        self._wait_until(began + index * step_seconds, channels)
                    elif any(channel.ramp_stop_requested for channel in channels):
                        raise GateRampCancelled("uVoltDAQ: the ramp to 0 V stopped at its last setpoint.")
                    targets = {f"dac:{channel}": 0.0 if index == steps else value * (1 - index / steps)
                               for channel, value in moving.items()}
                    for key in self._zero_ramp_order(state, targets):
                        channel = int(key.partition(":")[2])
                        self.dac(channel)._write_step(targets[key])
                        self.dac(channel).voltage.cache.set(targets[key])
                    state = targets
                    if callback is not None:
                        callback(index, steps)
                for channel in moving:
                    actual = float(self.dac(channel)._get_voltage())
                    if not math.isfinite(actual) or abs(actual) > READBACK_TOLERANCE_V:
                        raise RuntimeError(f"DAC{channel} reads {actual:g} V after the ramp to 0 V; "
                                           "INITIALIZE was not sent.")
            finally:
                for channel in channels:
                    channel.ramping = False
        return start

    def initialize_outputs(self):
        """Send INITIALIZE: the outputs leave tri-state (their state after power-on) for
        normal mode, and all four go to 0 V at once, without a ramp.

        A one-line reply and no reply are both accepted; stray bytes are discarded so
        later queries stay in step. Returns the reply ('' if none). Raises if any output
        does not read 0 V afterwards, naming it.
        """
        if self.simulated:
            for channel in range(4):
                self.dac(channel)._sim_voltage = 0.0
                self.dac(channel).voltage.cache.set(0.0)
                channel_limits.note_setpoint(f"dac:{channel}", 0.0)
            return ""
        with self._lock:
            if any(self.dac(channel).ramping for channel in range(4)):
                raise RuntimeError("A uVoltDAQ output is ramping; INITIALIZE was not sent.")
            self.write("INITIALIZE")
            handle = self.visa_handle
            previous = handle.timeout
            handle.timeout = INITIALIZE_REPLY_TIMEOUT_MS
            try:
                reply = str(handle.read()).strip()
            except pyvisa.errors.VisaIOError as exc:
                if exc.error_code != pyvisa.constants.StatusCode.error_timeout:
                    raise
                reply = ""
            finally:
                handle.timeout = previous
            waiting = getattr(handle, "bytes_in_buffer", 0) or 0
            if waiting:
                handle.read_bytes(waiting)
        readings = self.setpoints()
        for channel, value in readings.items():
            self.dac(channel).voltage.cache.set(value)
        wrong = {channel: value for channel, value in readings.items()
                 if not math.isfinite(value) or abs(value) > READBACK_TOLERANCE_V}
        if wrong:
            raise RuntimeError("INITIALIZE was sent, but " + ", ".join(
                f"DAC{channel} reads {value:g} V" for channel, value in wrong.items()) + " instead of 0 V.")
        return reply

    def ask(self, cmd: str) -> str:
        if self.simulated:
            raise RuntimeError("Raw queries are unavailable for the simulated DAC.")
        with self._lock:
            return super().ask(cmd)

    def write(self, cmd: str) -> None:
        if self.simulated:
            return
        with self._lock:
            super().write(cmd)

    def get_idn(self) -> dict:
        if self.simulated:
            return {"vendor": "QPG", "model": "uVoltDAQ 4O4I", "serial": "simulated", "firmware": "sim"}
        return super().get_idn()

    def snapshot_base(self, update=False, params_to_skip_update=None):
        if self.simulated:
            return Instrument.snapshot_base(self, update=update, params_to_skip_update=params_to_skip_update)
        return super().snapshot_base(update=update, params_to_skip_update=params_to_skip_update)

    def close(self) -> None:
        if getattr(self, "simulated", False):
            Instrument.close(self)
        else:
            super().close()
