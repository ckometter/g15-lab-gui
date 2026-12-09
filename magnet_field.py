"""The magnet's field in the gate-map sweeps: B as an axis of Capacitance and Transport (since
2 Dec 2026, electrode_sweep.FIELD_AXIS), and the field every point records.

A sweep's worker thread calls FieldRamp.go_to(B) before the electrodes move to a point whose
field differs from the last one. It sets the Measurement setup's ramp rate and the target,
starts the ramp (goto_set), waits until the magnet reports that it is no longer sweeping, checks
the field it reads there, holds, then waits the field settle time. As the Dashboard's ramp
(measurements/position_tab.py), it looks only after START_WAIT_S: the controller reports
sweeping a moment after goto_set.

Stop holds the field where it is (the magnet's hold) and raises MeasurementStopped, as for the
electrodes. Interrupt holds it too; Resume ramps on to the same field. A magnet that stops short
of the field, or takes far longer than the rate allows, is held and raises FieldRampError, which
ends the run with an error; the electrodes hold their voltages. No GUI access here.
"""
import math
import time

from electrode_sweep import FIELD_DECIMALS, FIELD_STEP_T

FIELD_TOLERANCE_T = 2e-3    # once the magnet holds, its field must be this close to the target
START_WAIT_S = 1.0          # after goto_set, before the first check
POLL_S = 0.2                # how often a ramp is checked
STALL_S = 3.0               # not sweeping and not at the field this long: the magnet stopped
TIMEOUT_MARGIN_S = 60.0     # a ramp may take 1.5 times its time at the rate, plus this


class FieldRampError(RuntimeError):
    """The magnet did not reach the field; it holds where it is."""


def field_target(value):
    """A field as the magnet is sent it: rounded to 0.1 mT, never -0.0 (the driver writes J<value>)."""
    return round(float(value), FIELD_DECIMALS) + 0.0


def read_field(magnet):
    """The magnet's field (T), or NaN when it cannot be read."""
    try:
        return float(magnet.output_field())
    except Exception:
        return math.nan


class FieldRamp:
    """Takes the magnet to the fields of one sweep. ``rate``: T/min; ``settle``: s after each
    ramp; ``status(text)`` shows progress; ``control``: the run's RunControl; ``holding``: what
    keeps its voltages when a ramp fails, for the message ("the gates" in the Dual-Gate Sweep)."""

    def __init__(self, magnet, rate, settle, control, status=None, holding="the electrodes"):
        self.magnet = magnet
        self.rate = float(rate)
        self.settle = float(settle)
        self.control = control
        self.status = status or (lambda text: None)
        self.holding = holding
        self.field = None   # the field the magnet holds at for this sweep, None before its first ramp

    def read(self):
        return float(self.magnet.output_field())

    def hold_quietly(self):
        try:
            self.magnet.hold()
        except Exception:
            pass

    def go_to(self, field, on_pause=None, settle=True):
        """Take the field to ``field`` (T) and let it settle, unless it is there already.
        Returns True when it ramped."""
        target = field_target(field)
        if self.field is not None and abs(target - self.field) <= FIELD_STEP_T:
            return False
        try:
            start = self._ramp(target)
            self.magnet.hold()
        except BaseException:
            self.hold_quietly()  # Stop, Interrupt's end or an error: the field holds where it is
            raise
        self.field = target
        if settle and self.settle > 0 and abs(target - start) > FIELD_STEP_T:
            self.status(f"Status: Field settling at {target:+.4f} T...")
            self.control.sleep(self.settle, on_pause)
        return True

    def _ramp(self, target):
        """Ramp until the magnet holds at ``target``; returns the field it started from."""
        first = None
        while True:
            self.control.check()
            start = self.read()
            first = start if first is None else first
            self.magnet.field_sweep_rate(self.rate)
            self.magnet.target_field_param(target)
            self.magnet.goto_set()
            if self._wait(target, start):
                return first
            # Interrupted and resumed: ramp on from where it held.

    def _wait(self, target, start):
        """True once the magnet holds at ``target``; False after an Interrupt and Resume."""
        control = self.control
        started = time.monotonic()
        travel = abs(target - start) / (self.rate / 60.0)
        deadline = started + START_WAIT_S + 1.5 * travel + TIMEOUT_MARGIN_S
        stalled = None
        while True:
            control.check()
            if control.paused:
                self.magnet.hold()
                held = read_field(self.magnet)
                # Raises MeasurementStopped on Stop.
                control.wait_if_paused(lambda: self.status(f"Status: Paused; the field holds at {held:+.4f} T"))
                return False
            now = time.monotonic()
            if now - started >= START_WAIT_S:
                field = self.read()
                self.status(f"Status: Ramping the field to {target:+.4f} T (now {field:+.4f} T)...")
                if self.magnet.is_sweeping():
                    stalled = None
                elif abs(field - target) <= FIELD_TOLERANCE_T:
                    return True
                else:
                    stalled = now if stalled is None else stalled
                    if now - stalled >= STALL_S:
                        raise FieldRampError(
                            f"The magnet stopped at {field:+.4f} T, short of {target:+.4f} T "
                            f"(activity: {self._activity()}). It holds there; {self.holding} hold their voltages.")
                if now > deadline:
                    raise FieldRampError(
                        f"The field ramp to {target:+.4f} T takes longer than {deadline - started:.0f} s at "
                        f"{self.rate:g} T/min; it is at {field:+.4f} T and now holds there.")
            time.sleep(POLL_S)

    def _activity(self):
        try:
            return str(self.magnet.activity())
        except Exception:
            return "unknown"
