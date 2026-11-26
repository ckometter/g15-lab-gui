"""Voltage limits for every DC output: set once, in the Measurement setup, and checked everywhere.

Every tab drives the same physical outputs: Keysight CH1 and CH2 and the uVoltDAQ's DAC0 to
DAC3. Each output has a lowest and a highest voltage, both including 0 V (switching an output
on and the end ramps pass through it) and within the instrument's range. Optional difference
limits bound |A - B| for two outputs: the voltage between two overlapping gates, or across a
gate dielectric when the sample is driven. The limits belong to the outputs, so every tab that
drives an output obeys the same window. Until 26 Nov 2026 each tab kept its own limits, and
B/V Sweep and the maps had none but the SMU's +/-210 V.

One ChannelLimits is used at three levels:

* Planning: ``allowed()`` and ``check()`` say which sweep targets are within the limits.
* Ramps: ``plan_moves()`` orders the single-output ramps between two points, and splits the
  move into small steps when needed, so that a difference limit holds the whole way and not
  only at both ends (V1 ramping first while V2 waits can break |V1 - V2| on the way).
* The drivers: the Keysight and uVoltDAQ drivers call ``check_write()`` before every voltage
  step. A step must keep every limit; an output already outside one (after the limits were
  narrowed) may only move back toward it. Until the user confirms an instrument's limits in
  the Measurement setup (when the dashboard opens, and again after the instrument connects),
  its outputs may only move toward 0 V.

The drivers' check is installed by the dashboard (``install()``). Without it, as in the tests
and in scripts, only the instrument ranges apply in the drivers.
"""
import itertools
import math
import threading
import weakref
from dataclasses import dataclass

import numpy as np

from gate_safety import (DAC_RANGE_V, DEFAULT_GATE_LIMITS_V, GATE_MAX_ABS_VOLTAGE_V,
                         GATE_MAX_RAMP_STEP_V, validate_gate_limits)

OUTPUTS = ("smu:1", "smu:2", "dac:0", "dac:1", "dac:2", "dac:3")
OUTPUT_NAMES = {"smu:1": "Keysight CH1", "smu:2": "Keysight CH2",
                **{f"dac:{number}": f"uVoltDAQ DAC{number}" for number in range(4)}}
SHORT_NAMES = {"smu:1": "CH1", "smu:2": "CH2", **{f"dac:{number}": f"DAC{number}" for number in range(4)}}
INSTRUMENTS = ("smu", "dac")
INSTRUMENT_NAMES = {"smu": "Keysight B2902B", "dac": "uVoltDAQ"}
INSTRUMENT_RANGE_V = {"smu": float(GATE_MAX_ABS_VOLTAGE_V), "dac": float(DAC_RANGE_V)}
# Rounding in a gate matrix or a linspace may put a target this far past a limit.
TOLERANCE_V = 1e-9


class ChannelLimitError(ValueError):
    """A target or a voltage step beyond the channel limits; nothing was written."""


def validate_output(output):
    if output not in OUTPUT_NAMES:
        raise ValueError(f"Unknown output {output!r}; expected one of {', '.join(OUTPUTS)}.")
    return output


def instrument_of(output):
    """'smu' or 'dac'."""
    return validate_output(output).partition(":")[0]


def outputs_of(instrument):
    return tuple(output for output in OUTPUTS if output.startswith(instrument + ":"))


def output_range(output):
    return INSTRUMENT_RANGE_V[instrument_of(output)]


def volts_text(value):
    """'+4.7 V', '-4 V', '0 V'."""
    return "0 V" if value == 0 else f"{value:+g} V"


@dataclass(frozen=True)
class DifferenceLimit:
    """|first - second| <= max_v. The two outputs are kept in OUTPUTS order."""
    first: str
    second: str
    max_v: float

    def __post_init__(self):
        first, second = validate_output(self.first), validate_output(self.second)
        if first == second:
            raise ValueError("A difference limit needs two different outputs.")
        if OUTPUTS.index(first) > OUTPUTS.index(second):
            first, second = second, first
        value = float(self.max_v)
        largest = output_range(first) + output_range(second)
        if not (math.isfinite(value) and 0 < value <= largest):
            raise ValueError(f"|{SHORT_NAMES[first]} - {SHORT_NAMES[second]}|: the limit must be more "
                             f"than 0 V and at most {largest:g} V.")
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "max_v", value)

    @property
    def outputs(self):
        return self.first, self.second

    def other(self, output):
        return self.second if output == self.first else self.first

    def pair_text(self):
        return f"|{SHORT_NAMES[self.first]} - {SHORT_NAMES[self.second]}|"

    def text(self):
        return f"|{SHORT_NAMES[self.first]} − {SHORT_NAMES[self.second]}| ≤ {self.max_v:g} V"


class ChannelLimits:
    """Each output's (lowest, highest) window and label, and the difference limits. Immutable.

    An output without a window gets DEFAULT_GATE_LIMITS_V, -1 V to +1 V.
    """

    def __init__(self, windows=None, labels=None, differences=()):
        windows, labels = dict(windows or {}), dict(labels or {})
        for output in list(windows) + list(labels):
            validate_output(output)
        self._windows = {}
        for output in OUTPUTS:
            low, high = windows.get(output, DEFAULT_GATE_LIMITS_V)
            self._windows[output] = validate_gate_limits(low, high, max_abs=output_range(output),
                                                         label=OUTPUT_NAMES[output])
        self._labels = {output: " ".join(str(labels.get(output) or "").split()) for output in OUTPUTS}
        result, pairs = [], set()
        for limit in differences:
            if not isinstance(limit, DifferenceLimit):
                limit = DifferenceLimit(**limit) if isinstance(limit, dict) else DifferenceLimit(*limit)
            if limit.outputs in pairs:
                raise ValueError(f"{limit.pair_text()}: a pair of outputs has at most one difference limit.")
            pairs.add(limit.outputs)
            result.append(limit)
        self._differences = tuple(result)

    @classmethod
    def instrument_ranges(cls):
        """Only the instruments' own ranges: what applies without a Measurement setup."""
        return cls({output: (-output_range(output), output_range(output)) for output in OUTPUTS})

    def window(self, output):
        return self._windows[validate_output(output)]

    def label(self, output):
        return self._labels[validate_output(output)]

    def name(self, output):
        """'Keysight CH1 (top gate)', or 'Keysight CH1' without a label."""
        label = self.label(output)
        return f"{OUTPUT_NAMES[output]} ({label})" if label else OUTPUT_NAMES[output]

    @property
    def differences(self):
        return self._differences

    def differences_of(self, output):
        return tuple(limit for limit in self._differences if output in limit.outputs)

    def window_text(self, output):
        low, high = self.window(output)
        return f"{volts_text(low)} to {volts_text(high)}"

    def summary(self, outputs=None):
        """'CH1 -4 V to +4.7 V · CH2 -5 V to +4.2 V · |CH1 − CH2| ≤ 6 V' for these outputs."""
        outputs = OUTPUTS if outputs is None else tuple(outputs)
        parts = [f"{SHORT_NAMES[output]} {self.window_text(output)}" for output in outputs]
        parts += [limit.text() for limit in self._differences if set(limit.outputs) & set(outputs)]
        return " · ".join(parts)

    def to_dict(self):
        return {"outputs": {output: {"lowest_V": low, "highest_V": high, "label": self._labels[output]}
                            for output, (low, high) in self._windows.items()},
                "differences": [{"first": limit.first, "second": limit.second, "max_V": limit.max_v}
                                for limit in self._differences]}

    @classmethod
    def from_dict(cls, data):
        """The inverse of to_dict(); raises ValueError for anything unusable."""
        if not isinstance(data, dict):
            raise ValueError("The channel limits are not a table.")
        outputs, differences = data.get("outputs", {}), data.get("differences", [])
        if not isinstance(outputs, dict) or not isinstance(differences, list):
            raise ValueError("The channel limits are not readable.")
        windows, labels = {}, {}
        for output, entry in outputs.items():
            validate_output(output)
            try:
                windows[output] = (float(entry["lowest_V"]), float(entry["highest_V"]))
                labels[output] = str(entry.get("label", ""))
            except (KeyError, TypeError, ValueError, AttributeError):
                raise ValueError(f"{OUTPUT_NAMES[output]}: its limits are not readable.") from None
        limits = []
        for entry in differences:
            try:
                limits.append(DifferenceLimit(entry["first"], entry["second"], float(entry["max_V"])))
            except (KeyError, TypeError, AttributeError):
                raise ValueError("A difference limit is not readable.") from None
        return cls(windows, labels, limits)

    def __eq__(self, other):
        return isinstance(other, ChannelLimits) and self.to_dict() == other.to_dict()

    __hash__ = None

    def __repr__(self):
        return f"ChannelLimits({self.summary()})"

    # -- targets -----------------------------------------------------------------
    def allowed(self, targets, fixed=None):
        """True where every target is within its output's window and every difference limit
        between two targets, or between a target and a ``fixed`` output, holds.

        ``targets``: {output: voltages}, broadcast together. ``fixed``: {output: voltage} of
        outputs that stay where they are; a difference limit with an output in neither is not
        checked here (the drivers check it with that output's actual voltage).
        """
        arrays = {validate_output(output): np.asarray(values, dtype=float) for output, values in targets.items()}
        shape = np.broadcast_shapes(*(values.shape for values in arrays.values())) if arrays else ()
        allowed = np.ones(shape, dtype=bool)
        for output, values in arrays.items():
            low, high = self._windows[output]
            allowed &= np.isfinite(values) & (values >= low - TOLERANCE_V) & (values <= high + TOLERANCE_V)
        fixed = fixed or {}
        for limit in self._differences:
            first, second = limit.outputs
            if first not in arrays and second not in arrays:
                continue
            a, b = arrays.get(first, fixed.get(first)), arrays.get(second, fixed.get(second))
            if a is None or b is None:
                continue
            allowed &= np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) <= limit.max_v + TOLERANCE_V
        return allowed

    def check(self, targets, fixed=None, context=""):
        """Raise ChannelLimitError naming the target farthest beyond a limit (as in allowed())."""
        arrays = {validate_output(output): np.asarray(values, dtype=float) for output, values in targets.items()}
        prefix = f"{context}: " if context else ""
        worst = (0.0, "")
        for output, values in arrays.items():
            if not values.size:
                continue
            if not np.all(np.isfinite(values)):
                raise ChannelLimitError(f"{prefix}{self.name(output)}: a target is not a finite voltage.")
            low, high = self._windows[output]
            top, bottom = float(values.max()), float(values.min())
            if top > high + TOLERANCE_V and top - high > worst[0]:
                worst = (top - high, f"{self.name(output)} would reach {top:+.4g} V, "
                                     f"above its highest allowed {volts_text(high)}.")
            if bottom < low - TOLERANCE_V and low - bottom > worst[0]:
                worst = (low - bottom, f"{self.name(output)} would reach {bottom:+.4g} V, "
                                       f"below its lowest allowed {volts_text(low)}.")
        fixed = fixed or {}
        for limit in self._differences:
            first, second = limit.outputs
            if first not in arrays and second not in arrays:
                continue
            a, b = arrays.get(first, fixed.get(first)), arrays.get(second, fixed.get(second))
            if a is None or b is None:
                continue
            difference = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
            largest = float(difference.max()) if difference.size else 0.0
            if largest > limit.max_v + TOLERANCE_V and largest - limit.max_v > worst[0]:
                worst = (largest - limit.max_v, f"{limit.pair_text()} would reach {largest:.4g} V, "
                                                f"above its limit of {limit.max_v:g} V.")
        if worst[1]:
            raise ChannelLimitError(prefix + worst[1])


# -- ramps between two targets ------------------------------------------------------
def _window_excess(value, low, high):
    return max(low - value, value - high, 0.0)


def _step_keeps_limits(limits, before, after, moved, fixed):
    """Moving ``moved`` from before[moved] to after[moved], with the other outputs where they are,
    keeps every limit it touches, or makes none that is already broken worse."""
    low, high = limits.window(moved)
    if _window_excess(after[moved], low, high) > _window_excess(before[moved], low, high) + TOLERANCE_V:
        return False
    for limit in limits.differences_of(moved):
        other = limit.other(moved)
        value = after.get(other, fixed.get(other))
        if value is None:
            continue
        new = max(abs(after[moved] - value) - limit.max_v, 0.0)
        old = max(abs(before[moved] - value) - limit.max_v, 0.0)
        if new > old + TOLERANCE_V:
            return False
    return True


def order_writes(limits, start, target, *, fixed=None, order=None):
    """The order in which to ramp each output from start to target, one after the other, so
    that every voltage on the way keeps the limits; the given order when it does, None when no
    order does. Each ramp moves one output along a straight line, so its two ends decide."""
    fixed = dict(fixed or {})
    order = list(order or target)
    moving = [output for output in order
              if not math.isclose(target[output], start[output], rel_tol=0.0, abs_tol=1e-12)]
    for candidate in itertools.permutations(moving):
        state = dict(start)
        for output in candidate:
            after = dict(state)
            after[output] = target[output]
            if not _step_keeps_limits(limits, state, after, output, fixed):
                break
            state = after
        else:
            return list(candidate)
    return None


def _state_text(state):
    return ", ".join(f"{SHORT_NAMES[output]} {value:+.4g} V" for output, value in state.items())


def plan_moves(limits, start, target, *, fixed=None, order=None, max_step=GATE_MAX_RAMP_STEP_V):
    """[(output, voltage), ...]: ramps of one output at a time, from start to target, that keep
    the limits at every voltage on the way.

    Without a difference limit between two of the moving outputs, each moving output ramps once,
    in the given order (as the tabs always did). Otherwise the order is chosen; if no order of
    whole ramps works, the move is split along the straight line into 2, 4, 8, ... equal steps,
    each with its own order, the fewest that work (steps about as large as the difference limit
    usually do). Raises ChannelLimitError when even steps of a quarter of ``max_step`` fail,
    which cannot happen when both ends keep the limits and no difference limit is below a step.
    """
    order = list(order or target)
    start = {output: float(start[output]) for output in order}
    target = {output: float(target[output]) for output in order}
    moving = [output for output in order
              if not math.isclose(target[output], start[output], rel_tol=0.0, abs_tol=1e-12)]
    coupled = limits is not None and any(set(limit.outputs) <= set(moving) for limit in limits.differences)
    if not coupled:
        return [(output, target[output]) for output in moving]
    chosen = order_writes(limits, start, target, fixed=fixed, order=moving)
    if chosen is not None:
        return [(output, target[output]) for output in chosen]
    max_step = float(max_step)
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("The ramp step must be positive.")
    distance = max(abs(target[output] - start[output]) for output in moving)
    finest, count = 4 * max(2, math.ceil(distance / max_step - 1e-12)), 2
    while count <= finest:
        moves, state = [], dict(start)
        for index in range(1, count + 1):
            waypoint = {output: (target[output] if index == count else
                                 start[output] + (target[output] - start[output]) * index / count)
                        for output in order}
            chosen = order_writes(limits, state, waypoint, fixed=fixed, order=moving)
            if chosen is None:
                break
            moves.extend((output, waypoint[output]) for output in chosen)
            state = waypoint
        else:
            return moves
        count *= 2
    raise ChannelLimitError(f"No order of the ramps from {_state_text(start)} to {_state_text(target)} "
                            "keeps the difference limits on the way. Nothing was moved.")


# -- the drivers' check ---------------------------------------------------------------
# output -> (weak reference to the driver object, function reading its setpoint)
_readers = {}
_readers_lock = threading.Lock()
_guard = None


def register_output(output, owner, read):
    """A driver offers its output's setpoint for difference checks; a new instrument replaces
    the old one (and its remembered setpoint). Weak, so a closed instrument can go away."""
    validate_output(output)
    with _readers_lock:
        _readers[output] = (weakref.ref(owner), read)
    guard = _guard
    if guard is not None:
        guard.forget(output)


def read_setpoint(output):
    """The output's setpoint as its driver reports it, or None (no driver, or no answer)."""
    with _readers_lock:
        entry = _readers.get(output)
    if entry is None:
        return None
    owner = entry[0]()
    if owner is None:
        return None
    try:
        value = float(entry[1](owner))
    except Exception:
        return None
    return value if math.isfinite(value) else None


class LimitGuard:
    """The limits the drivers enforce, which instruments' limits the user has confirmed, and the
    last known setpoint of every output (for difference limits)."""

    def __init__(self, limits, confirmed=()):
        self._lock = threading.RLock()
        self._limits = limits
        self._confirmed = {instrument for instrument in confirmed if instrument in INSTRUMENTS}
        self._setpoints = {}

    @property
    def limits(self):
        return self._limits

    def set_limits(self, limits):
        with self._lock:
            self._limits = limits

    def confirm(self, *instruments):
        with self._lock:
            self._confirmed.update(instrument for instrument in instruments if instrument in INSTRUMENTS)

    def unconfirm(self, instrument):
        with self._lock:
            self._confirmed.discard(instrument)

    def is_confirmed(self, instrument):
        return instrument in self._confirmed

    def unconfirmed(self):
        return tuple(instrument for instrument in INSTRUMENTS if instrument not in self._confirmed)

    def note(self, output, value):
        value = float(value)
        if math.isfinite(value):
            with self._lock:
                self._setpoints[output] = value

    def forget(self, output=None):
        with self._lock:
            if output is None:
                self._setpoints.clear()
            else:
                self._setpoints.pop(output, None)

    def setpoint(self, output, read=True):
        """The last known setpoint, else (read=True) what the driver reports now, else None."""
        with self._lock:
            value = self._setpoints.get(output)
        if value is None and read:
            value = read_setpoint(output)
            if value is not None:
                self.note(output, value)
        return value

    def window(self, output):
        """The window a write must keep: the limits', or 0 V while the instrument is unconfirmed."""
        if instrument_of(output) not in self._confirmed:
            return 0.0, 0.0
        return self._limits.window(output)

    def check_write(self, output, value, present=None):
        """Raise ChannelLimitError unless setting ``output`` to ``value`` (from ``present``, its
        voltage now, when known) keeps every limit or makes no broken one worse."""
        value = float(value)
        if present is None:
            present = self.setpoint(output)
        limits = self._limits
        name = limits.name(output)
        low, high = self.window(output)
        new = _window_excess(value, low, high)
        old = _window_excess(present, low, high) if present is not None else 0.0
        if new > old + TOLERANCE_V:
            instrument = instrument_of(output)
            if instrument not in self._confirmed:
                raise ChannelLimitError(
                    f"{name}: the {INSTRUMENT_NAMES[instrument]}'s channel limits are not confirmed yet, so its "
                    "outputs may only move toward 0 V. Confirm them in the Measurement setup. Nothing was written.")
            if old > 0:
                raise ChannelLimitError(
                    f"{name} is at {present:+.4g} V, outside its limits ({limits.window_text(output)}); "
                    f"it may only move back toward them, not to {value:+.4g} V. Nothing was written.")
            side = (f"above its highest allowed {volts_text(high)}" if value > high else
                    f"below its lowest allowed {volts_text(low)}")
            raise ChannelLimitError(f"{name}: {value:+.4g} V is {side} (Measurement setup). Nothing was written.")
        for limit in limits.differences_of(output):
            other = limit.other(output)
            other_value = self.setpoint(other)
            if other_value is None:
                continue
            new = max(abs(value - other_value) - limit.max_v, 0.0)
            old = max(abs(present - other_value) - limit.max_v, 0.0) if present is not None else 0.0
            if new > old + TOLERANCE_V:
                raise ChannelLimitError(
                    f"{name}: {value:+.4g} V would put {limit.pair_text()} at {abs(value - other_value):.4g} V, "
                    f"above its limit of {limit.max_v:g} V ({SHORT_NAMES[other]} is at {other_value:+.4g} V). "
                    "Nothing was written.")

    def voltage_compliance_cap(self, output):
        """The largest voltage compliance that keeps a current-sourcing output within its limits:
        the output then stays within +/-cap, which must fit its window and its difference limits."""
        low, high = self.window(output)
        cap = min(-low, high)
        for limit in self._limits.differences_of(output):
            other_value = self.setpoint(limit.other(output))
            if other_value is not None:
                cap = min(cap, limit.max_v - abs(other_value))
        return max(cap, 0.0)


def install(limits, confirmed=()):
    """Make the drivers enforce these limits (the dashboard does this at startup)."""
    global _guard
    _guard = LimitGuard(limits, confirmed)
    return _guard


def uninstall():
    global _guard
    _guard = None


def guard():
    return _guard


def check_write(output, value, present=None):
    """The drivers call this before every voltage step; without install() it does nothing."""
    current = _guard
    if current is not None:
        current.check_write(output, value, present)


def note_setpoint(output, value):
    """The drivers report every setpoint they write or read."""
    current = _guard
    if current is not None:
        current.note(output, value)


def voltage_compliance_cap(output):
    """See LimitGuard.voltage_compliance_cap; None without install()."""
    current = _guard
    return None if current is None else current.voltage_compliance_cap(output)


def known_setpoints(outputs=OUTPUTS, *, read=False):
    """{output: setpoint} of the outputs whose voltage is known; read=True asks the drivers
    for the others. A plan uses these as its fixed outputs."""
    current = _guard
    result = {}
    for output in outputs:
        if current is not None:
            value = current.setpoint(output, read=read)
        else:
            value = read_setpoint(output) if read else None
        if value is not None:
            result[output] = value
    return result
