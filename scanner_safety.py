"""Shared, cancellable scanner motion policy for dashboard and measurements."""
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time

STORAGE_PATH = Path(__file__).resolve().parent / 'value_storage'
# Fastest ramp rate the Dashboard accepts (1 V/s until 18 Nov 2026). Position DGS rates share it.
MAX_RAMP_RATE = 5.0
# Largest step the Dashboard accepts (0.05 V until 18 Nov 2026, 1 V until 6 Dec 2026). Ramps move
# in equal steps of at most the applied increment, and every step also exchanges 4 commands with
# the ANC300 (9 until 18 Nov 2026), so a tiny increment makes long moves crawl. Each step is one
# jump of the output: the rate sets only the wait before it, so a large increment moves in jumps.
MAX_INCREMENT = 10.0
READBACK_TOLERANCE_V = 0.001  # an offset readback must match the expected value this closely
RECHECK_S = 0.05              # pause before reading an offset that did not match once more


@dataclass(frozen=True)
class ScannerSettings:
    minimum: float = 0.0
    maximum: float = 60.0
    rate: float = 0.2
    increment: float = 0.01

    def __post_init__(self):
        values = (self.minimum, self.maximum, self.rate, self.increment)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Scanner settings must be finite.')
        if not 0 <= self.minimum < self.maximum <= 150:
            raise ValueError('Scanner limits must satisfy 0 <= minimum < maximum <= 150 V.')
        if not 0.001 <= self.rate <= MAX_RAMP_RATE:
            raise ValueError(f'Scanner rate must be 0.001 to {MAX_RAMP_RATE:g} V/s.')
        if not 0.001 <= self.increment <= MAX_INCREMENT:
            raise ValueError(f'Scanner increment must be 0.001 to {MAX_INCREMENT:g} V.')

    def validate(self, value):
        value = float(value)
        if not math.isfinite(value) or not self.minimum <= value <= self.maximum:
            raise ValueError(f'Scanner voltage {value:g} V is outside the configured '
                             f'{self.minimum:g} to {self.maximum:g} V limits.')
        return value

    @classmethod
    def load(cls):
        try:
            data = json.loads(STORAGE_PATH.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict) or not isinstance(data.get('position', {}), dict):
            raise ValueError('Saved position settings must be a JSON object.')
        saved = data.get('position', {}).get('scanner_safety', {})
        if not isinstance(saved, dict):
            raise ValueError('Saved scanner safety settings must be a JSON object.')
        return cls(**saved)


def wait_for_motion(seconds, keep_running):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not keep_running():
            return False
        time.sleep(min(0.02, max(0, end - time.monotonic())))
    return keep_running()


def _offset_close(value, expected):
    return math.isfinite(value) and math.isclose(value, expected, abs_tol=READBACK_TOLERANCE_V, rel_tol=0)


def _ready_at(state, expected):
    return state['mode'] == 'off' and _offset_close(float(state['offset']), expected)


def _state_text(state):
    return f"{float(state['offset']):.4f} V in mode {state['mode']!r}"


def _verified_step(scanner, axis, previous, value, check, write, keep_running):
    """One step of one axis: check its mode and offset, write, read back. Returns the offset read
    back, or None when stopped before the write."""
    with getattr(scanner, 'comm_lock', nullcontext()):
        state = check(axis)
        if not _ready_at(state, previous):
            time.sleep(RECHECK_S)
            again = check(axis)
            if not _ready_at(again, previous):
                raise RuntimeError(
                    f'Scanner axis {axis} changed during ramp: expected {previous:.4f} V in offset '
                    f"mode 'off', read {_state_text(state)}, then {_state_text(again)}; stopped.")
            print(f'Scanner axis {axis}: read {_state_text(state)} where {previous:.4f} V was '
                  f'expected; a second read gave {_state_text(again)}, so the ramp continued.')
        if not keep_running():
            return None
        write(axis, value)
        actual = float(scanner.get_voltage(axis))
        if not _offset_close(actual, value):
            time.sleep(RECHECK_S)
            again = float(scanner.get_voltage(axis))
            if not _offset_close(again, value):
                raise RuntimeError(
                    f'Scanner axis {axis} readback mismatch: requested {value:.4f} V, read back '
                    f'{actual:.4f} V, then {again:.4f} V; ramp stopped.')
            print(f'Scanner axis {axis}: read back {actual:.4f} V after requesting {value:.4f} V; '
                  f'a second read gave {again:.4f} V, so the ramp continued.')
            actual = again
    return actual


def _ramp_together(scanner, targets, starts, settings, rate, keep_running, progress, write, wait, check):
    """Every axis at once, along the straight line from where they are to their targets: each
    step moves every axis by its share, at most the increment on any of them, after waiting for
    the largest share at the rate, so no axis moves faster than the rate."""
    moving = [axis for axis in targets
              if abs(targets[axis] - starts[axis]) / settings.increment > 1e-9]
    if not moving:
        return keep_running()
    distance = max(abs(targets[axis] - starts[axis]) for axis in moving)
    count = math.ceil(distance / settings.increment - 1e-9)
    previous = {axis: starts[axis] for axis in moving}
    for index in range(1, count + 1):
        values = {axis: targets[axis] if index == count
                  else starts[axis] + (targets[axis] - starts[axis]) * index / count for axis in moving}
        step = max(abs(values[axis] - previous[axis]) for axis in moving)
        if not keep_running() or not wait(step / rate) or not keep_running():
            return False
        for axis in moving:
            actual = _verified_step(scanner, axis, previous[axis], values[axis], check, write, keep_running)
            if actual is None:
                return False
            previous[axis] = values[axis]
            if progress:
                progress(axis, actual)
    return keep_running()


def ramp_offsets(scanner, targets, settings, *, rate=None, keep_running=lambda: True,
                 progress=None, write=None, wait=None, together=False):
    """Validate every target before motion; never catch up with a larger step.

    Move in equal steps no larger than the increment, and wait step / rate BEFORE
    each one, including the first and last. Each step checks the axis mode and
    offset, writes, and reads the offset back. A reading that does not match is
    read once more before the ramp stops, so one stray reply does not end a scan;
    both readings go into the error. Cancellation leaves the last verified voltage
    in place. No rollback or automatic write retries.

    The axes move one after the other (X completes before Y starts), or with ``together``
    (since 6 Dec 2026, for moves and scans at an angle) all at once along the straight line
    between where they are and their targets, in steps of at most the increment on every axis.
    """
    rate = settings.rate if rate is None else float(rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('Scanner ramp rate must be finite and positive.')
    rate = min(rate, settings.rate)
    targets = {axis: settings.validate(value) for axis, value in targets.items()}
    if not targets or any(type(axis) is not int or axis not in range(1, 8) for axis in targets):
        raise ValueError('Scanner axes must be integers from 1 to 7.')
    starts = {}
    for axis in targets:
        state = scanner.get_axis_status(axis)
        start = float(state['offset'])
        if not math.isfinite(start) or not 0 <= start <= 150:
            raise RuntimeError('Invalid scanner offset readback; movement blocked.')
        if state['mode'] != 'off':
            raise RuntimeError(f'Scanner axis {axis} is not in DC offset mode.')
        # A tightened limit must still permit a slow return into its range.
        starts[axis] = start
    write = write or scanner.set_voltage
    wait = wait or (lambda seconds: wait_for_motion(seconds, keep_running))
    # The ANC300 driver skips the output readback here: 2 commands instead of 3.
    check = getattr(scanner, 'get_offset_and_mode', scanner.get_axis_status)
    if together and len(targets) > 1:
        return _ramp_together(scanner, targets, starts, settings, rate, keep_running, progress, write, wait, check)
    for axis, target in targets.items():
        start = starts[axis]
        distance = abs(target - start)
        # The rate sets only the waits: steps used to be capped at 0.05 s of travel too,
        # which kept them at 0.05 V even at 1 V/s. A rounding error adds no extra step.
        count = math.ceil(distance / settings.increment - 1e-9) if distance else 0
        previous = start
        for index in range(1, count + 1):
            value = target if index == count else start + (target - start) * index / count
            if not keep_running() or not wait(abs(value - previous) / rate) or not keep_running():
                return False
            actual = _verified_step(scanner, axis, previous, value, check, write, keep_running)
            if actual is None:
                return False
            previous = value
            if progress:
                progress(axis, actual)
    return keep_running()


class SafeScannerMotion:
    """Driver entry points; a single motion owns the scanner until it finishes."""
    def init_motion_safety(self):
        self.motion_lock = threading.Lock()
        self.scanner_settings_error = ''
        try:
            self.scanner_settings = ScannerSettings.load()
        except (ValueError, TypeError, OSError) as exc:
            self.scanner_settings = ScannerSettings()
            self.scanner_settings_error = f'Invalid saved scanner settings: {exc}. Apply valid settings before moving.'

    def get_offset_and_mode(self, axis):
        """Offset and mode, checked before every ramp step; drivers may skip slower readbacks."""
        return self.get_axis_status(axis)

    def configure_motion(self, settings):
        if not isinstance(settings, ScannerSettings):
            raise TypeError('Expected validated scanner settings.')
        if not self.motion_lock.acquire(blocking=False):
            raise RuntimeError('Scanner is moving; settings cannot change.')
        try:
            self.scanner_settings = settings
            self.scanner_settings_error = ''
        finally:
            self.motion_lock.release()

    def ramp_voltages(self, targets, *, relative=False, **kwargs):
        """Ramp to ``targets`` ({axis: V}, deltas with ``relative``); kwargs: rate, keep_running,
        progress, wait and together (ramp_offsets)."""
        if not self.motion_lock.acquire(blocking=False):
            raise RuntimeError('Scanner is already moving.')
        try:
            if self.scanner_settings_error:
                raise RuntimeError(self.scanner_settings_error)
            if relative:
                targets = {axis: self.get_voltage(axis) + delta for axis, delta in targets.items()}
            return ramp_offsets(self, targets, self.scanner_settings,
                                write=self._write_voltage_step, **kwargs)
        finally:
            self.motion_lock.release()

    def set_voltage(self, axis, val):
        self.ramp_voltages({axis: val})


def move_scanner(scanner, targets, *, keep_running=lambda: True, rate=None, progress=None, relative=False,
                 together=False):
    """Ramp the scanner to ``targets`` ({axis: V}, or deltas with ``relative``). ``together``:
    all axes at once along the straight line (moves at an angle); otherwise one after the other."""
    if scanner is None:
        raise RuntimeError('Scanner is not connected.')
    if isinstance(scanner, SafeScannerMotion):
        return scanner.ramp_voltages(targets, keep_running=keep_running, rate=rate, progress=progress,
                                     relative=relative, together=together)
    if relative:
        targets = {axis: scanner.get_voltage(axis) + delta for axis, delta in targets.items()}
    return ramp_offsets(scanner, targets, ScannerSettings(), keep_running=keep_running,
                        rate=rate, progress=progress, together=together)


def read_offsets(scanner):
    """The X and Y offsets (V) now; nothing moves."""
    with getattr(scanner, 'comm_lock', nullcontext()):
        values = [float(scanner.get_voltage(axis)) for axis in (1, 2)]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError('The scanner returned an offset that is not a number.')
    return values


def validate_map_scanner_targets(scanner, params, x_values, y_values, present=None):
    """Check where a Vector or Scalar Map takes the scanner, every point, before anything moves.

    The map's position axes may be in µm (the Measurement setup's calibration) and turned by an
    angle (scanner_frame.MapScannerPlan); every point's X and Y outputs must be within the
    scanner limits. A turned map with one position axis also moves the other scanner axis: its
    Start point takes that axis's present offset (read here unless ``present``, (X, Y) in V, is
    given). Returns the plan, or None when no axis moves the scanner."""
    from scanner_frame import MapScannerPlan, POSITION_PARAMS
    if not any(params.get(key) in POSITION_PARAMS for key in ('x_param', 'y_param')):
        return None
    if scanner is None:
        raise RuntimeError('Scanner is not connected.')
    if isinstance(scanner, SafeScannerMotion) and scanner.scanner_settings_error:
        raise RuntimeError(scanner.scanner_settings_error)
    settings = scanner.scanner_settings if isinstance(scanner, SafeScannerMotion) else ScannerSettings()
    if present is None and MapScannerPlan.needs_present(params):
        present = read_offsets(scanner)
    plan = MapScannerPlan(params, present=present)
    plan.check(x_values, y_values, settings.minimum, settings.maximum)
    return plan
