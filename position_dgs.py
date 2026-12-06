"""Bounded ANC300 raster motion and disk-backed position/dual-gate acquisition.

Since 6 Dec 2026 a scan's positions may be in µm (the Measurement setup's µm per V) and its axes
turned by an angle about the Start point (scanner_frame.ScanFrame). plan_position_scan() then
gives the scanner's X and Y volts at every pixel, all checked before anything moves, and the
worker moves X and Y together along straight lines. At 0° without a calibration a scan runs in
volts along the scanner's X and Y exactly as before.
"""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import shutil
import threading
import time

import h5py
import numpy as np
from PyQt6 import QtCore

from measurements.Dual_gate_sweep_gui import SweepWorker, validate_dgs_parameters
from dgs_gate_outputs import normalize_gate_outputs, require_gate_outputs_ready
from scanner_frame import (ANGLE_LIMIT, MICRON, ScanFrame, ScannerCalibration, angle_text, check_targets,
                           convert_lengths, convert_positions)
from scanner_safety import MAX_RAMP_RATE, SafeScannerMotion, ScannerSettings, ramp_offsets

# The PSDGS scanner safety limit lives here. Applies to X/Y offsets, NOT gates.
SCANNER_MAX_VOLTAGE = 60.0
SCANNER_MIN_VOLTAGE = 0.0
SCANNER_RAMP_STEP_V = 0.05
MAX_SCAN_POSITIONS = 1_000_000


def validate_voltage(value):
    value = float(value)
    if not math.isfinite(value) or not SCANNER_MIN_VOLTAGE <= value <= SCANNER_MAX_VOLTAGE:
        raise ValueError(f"Scanner voltage {value:g} V is outside {SCANNER_MIN_VOLTAGE:g}–{SCANNER_MAX_VOLTAGE:g} V. Scan blocked.")
    return value


def scan_axis(start, size, step):
    """Inclusive regular grid; reject a nonintegral size/step rather than overshoot."""
    start = validate_voltage(start)
    size, step = float(size), float(step)
    if not math.isfinite(size) or size < 0 or not math.isfinite(step) or step <= 0:
        raise ValueError("Scan size must be nonnegative and step must be positive.")
    validate_voltage(start + size)
    intervals = size / step
    if not math.isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-7):
        raise ValueError("Scan size must be an exact multiple of its voltage step.")
    if intervals > 100000:
        raise ValueError("Too many scanner points on one axis (maximum 100001).")
    return np.linspace(start, start + size, int(round(intervals)) + 1)


def scan_steps(start, size, step):
    """Inclusive regular grid in any unit (µm or V), like scan_axis but without its voltage
    check: plan_position_scan checks the volts of every point once the angle and the calibration
    have made them outputs."""
    start, size, step = float(start), float(size), float(step)
    if not math.isfinite(start):
        raise ValueError("Scan start must be a finite number.")
    if not math.isfinite(size) or size < 0 or not math.isfinite(step) or step <= 0:
        raise ValueError("Scan size must be nonnegative and step must be positive.")
    intervals = size / step
    if not math.isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-7):
        raise ValueError("Scan size must be an exact multiple of its step.")
    if intervals > 100000:
        raise ValueError("Too many scanner points on one axis (maximum 100001).")
    return np.linspace(start, start + size, int(round(intervals)) + 1)


def converted_scan(scan, old, new, decimals=4):
    """Start, Size and Step of a scan typed for calibration ``old`` (µm or V), for calibration
    ``new``: through volts, so the scan stays where it was on the scanner, rounded to the boxes'
    ``decimals``. Size keeps its number of steps, so it stays a multiple of Step."""
    scan = dict(scan)
    if old == new:
        return scan
    for axis in ('x', 'y'):
        start, size, step = (float(scan[f'{axis}_{name}']) for name in ('start', 'size', 'step'))
        new_step = round(float(convert_lengths(step, axis, old, new)), decimals)
        intervals = size / step if step > 0 else math.nan
        if new_step > 0 and math.isfinite(intervals) and math.isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-7):
            new_size = round(round(intervals) * new_step, decimals)
        else:
            new_size = round(float(convert_lengths(size, axis, old, new)), decimals)
        scan[f'{axis}_start'] = round(float(convert_positions(start, axis, old, new)), decimals)
        scan[f'{axis}_size'], scan[f'{axis}_step'] = new_size, new_step
    return scan


def scan_coordinates(scan, unit='V'):
    """The scan's X and Y coordinates without its volts (queue summaries and estimates): a plain
    scan with scan_axis's checks, any other with scan_steps."""
    grid = scan_axis if plain_scan(scan.get('angle', 0.0), unit) else scan_steps
    return (grid(scan['x_start'], scan['x_size'], scan['x_step']),
            grid(scan['y_start'], scan['y_size'], scan['y_step']))


def plain_scan(angle=0.0, unit='V'):
    """True for a scan in volts along the scanner's X and Y: everything as before 6 Dec 2026."""
    return unit == 'V' and not ScanFrame(angle).turned


def scan_limits(settings=None):
    """The volts a position scan may use: 0 to SCANNER_MAX_VOLTAGE, within the Dashboard's
    scanner limits when ``settings`` (ScannerSettings) are given."""
    low, high = SCANNER_MIN_VOLTAGE, SCANNER_MAX_VOLTAGE
    if settings is not None:
        low, high = max(low, settings.minimum), min(high, settings.maximum)
    return low, high


def plan_position_scan(scan, calibration=None, angle=0.0):
    """Where a scan takes the scanner; nothing is read or moved.

    ``scan``: x_start, x_size, x_step, y_start, y_size and y_step in the calibration's unit (µm,
    or V without one). ``angle`` (degrees, from scanner +X towards +Y) turns the scan's axes
    about its Start point: its X runs along the angle, its Y at 90° to it. Returns a dict:
    'x' and 'y', the scan's coordinates; 'x_V' and 'y_V', the scanner's X and Y volts at every
    pixel [iy, ix]; 'frame' (scanner_frame.ScanFrame), 'unit' and 'angle'. Every pixel is
    checked against 0 to SCANNER_MAX_VOLTAGE (check_scan_volts); at 0° without a calibration
    with the checks and messages of before (scan_axis)."""
    calibration = ScannerCalibration.from_dict(calibration or {})
    frame = ScanFrame(angle, calibration, (scan['x_start'], scan['y_start']))
    grid = scan_axis if plain_scan(frame.angle, calibration.unit) else scan_steps
    x = grid(scan['x_start'], scan['x_size'], scan['x_step'])
    y = grid(scan['y_start'], scan['y_size'], scan['y_step'])
    if len(x) * len(y) > MAX_SCAN_POSITIONS:
        raise ValueError(f'Scan has too many position pixels (maximum {MAX_SCAN_POSITIONS:,}). Increase the step size.')
    x_volts, y_volts = frame.volts(*np.meshgrid(x, y))
    plan = {'x': x, 'y': y, 'x_V': np.array(x_volts, dtype=float), 'y_V': np.array(y_volts, dtype=float),
            'frame': frame, 'unit': calibration.unit, 'angle': frame.angle}
    check_scan_volts(plan)
    return plan


def check_scan_volts(plan, settings=None):
    """Every pixel's X and Y output within 0 to SCANNER_MAX_VOLTAGE and, given ``settings``, the
    Dashboard's scanner limits; a ValueError names the first that is not. A plain scan (in volts
    at 0°) gives the messages of before 6 Dec 2026."""
    x, y = plan['x'], plan['y']
    angle, unit = plan.get('angle', 0.0), plan.get('unit', 'V')
    if plain_scan(angle, unit):
        for value in np.concatenate((plan['x_V'][0], plan['y_V'][:, 0])):
            validate_voltage(value)
            if settings is not None:
                settings.validate(value)
        return
    low, high = scan_limits(settings)
    def where(_axis, index):
        iy, ix = index
        return f"the position {pixel_text(x, y, iy, ix, angle, unit, plan['x_V'], plan['y_V'])}"
    check_targets(plan['x_V'], plan['y_V'], low, high, where=where, context='Scan blocked')


def pixel_text(x, y, iy, ix, angle=0.0, unit='V', x_volts=None, y_volts=None):
    """A pixel for status lines: 'scanner X=9 V, Y=32 V' for a plain scan, as before 6 Dec 2026;
    otherwise 'X along 30° = 1.5 µm, Y along 120° = 2 µm (scanner 12.2000 V, 16.1000 V)'."""
    if plain_scan(angle, unit):
        return f'scanner X={x[ix]:g} V, Y={y[iy]:g} V'
    names = ScanFrame(angle)
    text = f"{names.axis_name('x')} = {x[ix]:g} {unit}, {names.axis_name('y')} = {y[iy]:g} {unit}"
    if x_volts is not None and y_volts is not None:
        text += f' (scanner {x_volts[iy, ix]:.4f} V, {y_volts[iy, ix]:.4f} V)'
    return text


def recorded_scan_axes(f):
    """(angle, unit, scanner X volts, scanner Y volts) of an open PSDGS file. A file from before
    6 Dec 2026 gives (0.0, 'V', None, None): its positions are the scanner's X and Y in volts."""
    try:
        angle = float(f.attrs.get('scan_angle_deg', 0.0))
    except (TypeError, ValueError):
        angle = 0.0
    if not math.isfinite(angle) or abs(angle) > ANGLE_LIMIT:
        angle = 0.0
    unit = f.attrs.get('scanner_unit', 'V')
    unit = unit.decode() if isinstance(unit, bytes) else str(unit)
    unit = unit if unit in ('V', MICRON) else 'V'
    grids = [f[name][()] if name in f else None for name in ('scanner_x_V', 'scanner_y_V')]
    return angle, unit, grids[0], grids[1]


def read_scanner_offsets(scanner):
    """Read configured X/Y offsets only; movement readiness is checked separately.

    A valid readback must remain visible even when the present controller mode
    or voltage would prevent a scan. Never use cached values or substitute zero.
    """
    with getattr(scanner, 'comm_lock', nullcontext()):
        values = [float(scanner.get_voltage(axis)) for axis in (1, 2)]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError('Scanner returned a non-finite offset; start values were not updated.')
    return values


def scanner_state(scanner):
    states = []
    with getattr(scanner, 'comm_lock', nullcontext()):
        for axis in (1, 2):
            state = scanner.get_axis_status(axis)
            validate_voltage(state['offset'])
            if state['mode'] != 'off':
                raise RuntimeError(f"Scanner axis {axis} is not in DC offset mode. Set the controller mode manually before scanning.")
            states.append(float(state['offset']))
    return states


def ramp_scanner(scanner, axis, target, rate, keep_running, wait=None):
    """Read the actual offset, ramp in small increments and verify every write."""
    target = validate_voltage(target)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Scanner ramp rate must be positive.")
    if isinstance(scanner, SafeScannerMotion):
        return scanner.ramp_voltages({axis: target}, rate=rate, keep_running=keep_running, wait=wait)
    if wait is None:
        def wait(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                if not keep_running():
                    return False
                time.sleep(min(0.02, max(0, end - time.monotonic())))
            return keep_running()
    with getattr(scanner, 'comm_lock', nullcontext()):
        state = scanner.get_axis_status(axis)
        start = validate_voltage(state['offset'])
        if state['mode'] != 'off':
            raise RuntimeError(f"Scanner axis {axis} is not in DC offset mode.")
        distance = abs(target - start)
        if distance < 1e-9:
            return keep_running()
        count = int(math.ceil(distance / min(SCANNER_RAMP_STEP_V, rate * 0.05)))
        previous = start
        for value in np.linspace(start, target, count + 1)[1:]:
            validate_voltage(value)
            if not keep_running() or not wait(abs(value - previous) / rate):
                return False
            scanner.set_voltage(axis, float(value))
            actual = validate_voltage(scanner.get_voltage(axis))
            if not math.isclose(actual, value, abs_tol=0.011, rel_tol=0):
                raise RuntimeError(f"Scanner axis {axis} readback mismatch: requested {value:g}, received {actual:g} V.")
            previous = value
        return True


def ramp_scanner_together(scanner, targets, rate, keep_running, wait=None):
    """X and Y at once, along the straight line to ``targets`` ({axis: V}), for scans at an angle.
    Like ramp_scanner: every target is checked first and every step is read back."""
    targets = {axis: validate_voltage(value) for axis, value in targets.items()}
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Scanner ramp rate must be positive.")
    if isinstance(scanner, SafeScannerMotion):
        return scanner.ramp_voltages(targets, rate=rate, keep_running=keep_running, wait=wait, together=True)
    # A scanner without the Dashboard's settings: this module's limits and steps.
    settings = ScannerSettings(minimum=SCANNER_MIN_VOLTAGE, maximum=SCANNER_MAX_VOLTAGE,
                               rate=MAX_RAMP_RATE, increment=SCANNER_RAMP_STEP_V)
    return ramp_offsets(scanner, targets, settings, rate=rate, keep_running=keep_running,
                        wait=wait, together=True)


class PositionScanStore:
    """One HDF5 file with labelled (Y, X, gate2, gate1, [frame], energy) axes.

    Persist every measured point; never allocate the whole position scan in RAM.
    A shared lock also permits browsing completed positions during acquisition.
    """
    fields = ('spectra', 'raw_intensities', 'current_ch1', 'current_ch2',
              'measured_volt_ch1', 'measured_volt_ch2', 'measured_b', 'measured_mask')

    def __init__(self, path):
        self.path = str(path)
        self.lock = threading.RLock()

    def create(self, *, x, y, c1, c2, wavelengths, frames, v1, v2, metadata,
               background=None, reference=None, in_limits=None, scanner=None):
        """``scanner``: the scan's plan_position_scan(); without one the positions are volts
        along the scanner's X and Y. A plain scan keeps the position scales x_voltages and
        y_voltages; a turned or calibrated one names them x_coords and y_coords, in its unit.
        Either way the file records the angle, the unit and every pixel's X and Y volts."""
        wavelengths = np.asarray(wavelengths, dtype=float)
        if wavelengths.ndim != 1 or not wavelengths.size or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0):
            raise ValueError('A valid camera wavelength calibration is required before scanning.')
        energy = 1239.84193 / np.asarray(wavelengths)
        self.order = np.argsort(energy)
        shape = (len(y), len(x), len(c2), len(c1))
        frame = scanner.get('frame') if scanner else None
        unit = scanner.get('unit', 'V') if scanner else 'V'
        plain = frame is None or plain_scan(frame.angle, unit)
        with self.lock, h5py.File(self.path, 'x') as f:
            f.attrs['schema'] = 'PSDGS-1'
            if frame is not None and frame.turned:
                f.attrs['scan_order'] = (f"X along {angle_text(frame.direction('x'))} forward; slow return along "
                                         f"the line to its start; then a step along {angle_text(frame.direction('y'))}; "
                                         "X and Y move together")
            else:
                f.attrs['scan_order'] = 'X forward; slow X return to start; then Y step'
            f.attrs['scanner_max_voltage_V'] = SCANNER_MAX_VOLTAGE
            for key, value in metadata.items():
                f.attrs[key] = json.dumps(value) if isinstance(value, (dict, list)) else value
            names = ('y_voltages', 'x_voltages') if plain else ('y_coords', 'x_coords')
            axes = [(names[0], y, unit), (names[1], x, unit),
                    ('c2_coords', c2, 'V'), ('c1_coords', c1, 'V'),
                    ('frame', np.arange(frames), 'index'), ('energy_axis', energy[self.order], 'eV')]
            for name, values, units in axes:
                ds = f.create_dataset(name, data=values)
                ds.attrs['units'] = units
                ds.make_scale(name)
            if frame is not None:
                # The angle, the unit and the turn (the calibration itself is the Measurement
                # setup's, scanner_calibration_json), and every pixel's scanner X and Y.
                f.attrs['scan_angle_deg'] = frame.angle
                f.attrs['scanner_unit'] = unit
                f.attrs['scan_pivot'] = np.asarray(frame.start if frame.turned else [], dtype=float)
                f.attrs['scan_frame'] = frame.describe()
                for axis, name in (('x', names[1]), ('y', names[0])):
                    f[name].attrs['axis'] = f'scanner {frame.axis_name(axis)}'
                for name, grid in (('scanner_x_V', scanner['x_V']), ('scanner_y_V', scanner['y_V'])):
                    ds = f.create_dataset(name, data=np.asarray(grid, dtype=float))
                    ds.attrs['units'] = 'V'
                    ds.attrs['axis_order'] = f'{names[0]},{names[1]}'
                    ds.attrs['note'] = ('The scanner output at each position [y, x]: the target, read back '
                                        'within 1 mV before the position was measured (position_readback_V).')
            f.create_dataset('wavelength_axis', data=np.asarray(wavelengths)[self.order]).attrs['units'] = 'nm'
            f.create_dataset('v1_grid', data=v1).attrs['units'] = 'V'
            f.create_dataset('v2_grid', data=v2).attrs['units'] = 'V'
            # The gate points within the channel limits, measured at every position; the others
            # are skipped and stay NaN (gate_sweep_plan, since 26 Nov 2026).
            in_limits = np.ones((len(c2), len(c1)), dtype=bool) if in_limits is None else np.asarray(in_limits, dtype=bool)
            if in_limits.shape != (len(c2), len(c1)):
                raise ValueError('The gate limit mask does not match the gate grid.')
            f.create_dataset('in_limits_mask', data=in_limits).attrs['axis_order'] = 'c2_coords,c1_coords'
            for name in self.fields:
                tail = (frames, len(energy)) if name == 'raw_intensities' else (len(energy),) if name == 'spectra' else ()
                dimensions = shape + tail
                labels = [a[0] for a in axes[:4]]
                if name == 'raw_intensities': labels += ['frame', 'energy_axis']
                elif name == 'spectra': labels += ['energy_axis']
                ds = f.create_dataset(name, shape=dimensions,
                                      dtype=bool if name == 'measured_mask' else 'f8',
                                      chunks=(1, 1, 1, 1) + tuple(1 if n == 0 and len(tail) == 2 else size for n, size in enumerate(tail)),
                                      compression='gzip', fillvalue=False if name == 'measured_mask' else np.nan)
                ds.attrs['axis_order'] = ','.join(labels)
                ds.attrs['units'] = ('counts' if name in ('spectra', 'raw_intensities') else
                                     'A' if name.startswith('current') else 'V' if name.startswith('measured_volt') else
                                     'T' if name == 'measured_b' else 'boolean')
                for i, label in enumerate(labels):
                    ds.dims[i].label = label
                    ds.dims[i].attach_scale(f[label])
            f.create_dataset('position_complete', shape=shape[:2], dtype=bool)
            f.create_dataset('position_readback_V', shape=shape[:2] + (2,), dtype='f8', fillvalue=np.nan)
            f['position_readback_V'].attrs['axis_order'] = 'y,x,scanner_axis(X,Y)'
            f.create_dataset('position_signal', shape=shape[:2], dtype='f8', fillvalue=np.nan)
            f.attrs['status'] = 'ready'
            for name, data in [('background', background), ('reference', reference)]:
                if data is not None:
                    group = f.create_group(name)
                    for key, values in data.items(): group.create_dataset(key, data=values)

    def write_point(self, iy, ix, point):
        i, j, c1, c2, v1, v2, spectrum, cur1, cur2, mv1, mv2, field, raw = point
        values = (np.asarray(spectrum)[self.order], np.asarray(raw)[:, self.order],
                  cur1, cur2, mv1, mv2, field)
        with self.lock, h5py.File(self.path, 'r+') as f:
            key = (iy, ix, j, i)
            for name, value in zip(self.fields[:-1], values): f[name][key] = value
            f.flush()
            f['measured_mask'][key] = True

    def position_started(self, iy, ix, readback):
        with self.lock, h5py.File(self.path, 'r+') as f:
            f['position_readback_V'][iy, ix] = readback

    def position_finished(self, iy, ix):
        with self.lock, h5py.File(self.path, 'r+') as f:
            mask = f['measured_mask'][iy, ix]
            # Complete when every gate point within the channel limits was measured.
            in_limits = f['in_limits_mask'][()] if 'in_limits_mask' in f else np.ones(mask.shape, dtype=bool)
            complete = bool(np.all(mask[in_limits]))
            f['position_complete'][iy, ix] = complete
            if np.any(mask):
                f['position_signal'][iy, ix] = np.mean(np.sum(f['spectra'][iy, ix][mask], axis=-1))
            return complete

    def set_status(self, status, error=''):
        with self.lock, h5py.File(self.path, 'r+') as f:
            f.attrs['status'], f.attrs['error'] = status, error

    def read_position(self, iy, ix):
        with self.lock, h5py.File(self.path, 'r') as f:
            return {name: f[name][iy, ix] for name in self.fields}

    def copy_to(self, path):
        with self.lock:
            if Path(path).resolve() != Path(self.path).resolve():
                shutil.copyfile(self.path, path)


class PositionSweepWorker(SweepWorker):
    """Raster positions outside a complete, unchanged standalone DGS per pixel.

    Only SweepWorker sets gate voltages. Only ramp_scanner (along the scanner's axes) and
    ramp_scanner_together (a turned scan) set scanner offsets. The blocking gate run must
    finish before the next move or slow line return.
    """
    position_started = QtCore.pyqtSignal(int, int)
    position_point = QtCore.pyqtSignal(int, int, object)
    position_finished = QtCore.pyqtSignal(int, int)

    def __init__(self, station, params, scan, store):
        super().__init__(station, params)
        self.scan, self.store = scan, store
        self.failure = ''
        self.completed = False

    def run(self):
        try:
            x, y = self.scan['x'], self.scan['y']
            angle, unit = self.scan.get('angle', 0.0), self.scan.get('unit', 'V')
            turned = ScanFrame(angle).turned
            # Every pixel's scanner X and Y [iy, ix] (plan_position_scan); a scan given in volts
            # along the scanner's X and Y without them (as before 6 Dec 2026) is its own grid.
            if 'x_V' in self.scan:
                x_volts = np.asarray(self.scan['x_V'], dtype=float)
                y_volts = np.asarray(self.scan['y_V'], dtype=float)
            else:
                x_volts, y_volts = np.meshgrid(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
            scanner = self.station.piezo300
            settings = scanner.scanner_settings if isinstance(scanner, SafeScannerMotion) else None
            if turned:
                def where(_axis, index):
                    return f'the position {pixel_text(x, y, *index, angle, unit, x_volts, y_volts)}'
                check_targets(x_volts, y_volts, *scan_limits(settings), where=where, context='Scan blocked')
            else:
                # Along the scanner's axes: X by column, Y by row.
                for value in np.concatenate((x_volts[0], y_volts[:, 0])): validate_voltage(value)
                if settings is not None:
                    for value in np.concatenate((x_volts[0], y_volts[:, 0])):
                        settings.validate(value)
            plan = validate_dgs_parameters(self.params)
            outputs = normalize_gate_outputs(self.params.get('gate_outputs'))
            scanner_state(self.station.piezo300)  # Both axes before any write.
            # The gates as the Dual-Gate sweep checks them: a Keysight channel in voltage mode with
            # its compliance confirmed, a uVoltDAQ DAC's setpoint within range (DAC gates since
            # 27 Nov 2026; before, Position DGS drove both gates with the Keysight only).
            require_gate_outputs_ready(self.gate, outputs)
            self.store.set_status('running')
            count = 0
            gate_points = plan.points  # only the gate points within the channel limits
            total = len(x) * len(y) * gate_points
            move_rate, return_rate = self.scan['move_rate'], self.scan['return_rate']
            keep_running = self.check_pause_and_stop
            if turned:
                # X and Y together along straight lines: slowly from where the scanner is to the
                # first position, along each line, back along it slowly, then a step to the next.
                def together(iy, ix, rate):
                    return ramp_scanner_together(scanner, {1: x_volts[iy, ix], 2: y_volts[iy, ix]}, rate, keep_running)
                def to_line(iy):
                    return together(iy, 0, return_rate if iy == 0 else move_rate)
                def to_pixel(iy, ix):
                    return together(iy, ix, move_rate)
                def back(iy):
                    return together(iy, 0, return_rate)
                line_status = 'Status: Moving to the line start...'
            else:
                def move(axis, target, rate):
                    return ramp_scanner(scanner, axis, target, rate, keep_running)
                def to_line(iy):
                    # This return is deliberately completed BEFORE changing Y.
                    return move(1, x_volts[0, 0], return_rate) and move(2, y_volts[iy, 0], move_rate)
                def to_pixel(iy, ix):
                    return move(1, x_volts[iy, ix], move_rate)
                def back(iy):
                    return move(1, x_volts[iy, 0], return_rate)
                line_status = 'Status: Slowly returning X to the line start...'
            for iy in range(len(y)):
                self.status_updated.emit(line_status)
                if not to_line(iy): break
                for ix in range(len(x)):
                    if not to_pixel(iy, ix): break
                    end = time.monotonic() + self.scan['settle']
                    while time.monotonic() < end and self.check_pause_and_stop(): time.sleep(0.02)
                    if not self.check_pause_and_stop(): break
                    self.store.position_started(iy, ix, scanner_state(scanner))
                    self.position_started.emit(iy, ix)
                    where_now = pixel_text(x, y, iy, ix, angle, unit, x_volts, y_volts)
                    position_status = (f'Status: DGS at {where_now} '
                                       f'(pixel {iy * len(x) + ix + 1}/{len(x) * len(y)})')
                    self.status_updated.emit(f'{position_status}: 0/{gate_points} gate points')
                    gate = SweepWorker(self.station, self.params)
                    gate._control = self
                    gate.check_pause_and_stop = self.check_pause_and_stop
                    errors = []
                    def gate_progress(current, per_pixel_total):
                        self.status_updated.emit(f'{position_status}: {current}/{per_pixel_total} gate points')
                    def record(*point):
                        nonlocal count
                        try:
                            self.store.write_point(iy, ix, point)
                            self.position_point.emit(iy, ix, point)
                            count += 1
                            self.progress_updated.emit(count, total)
                        except Exception as exc:
                            errors.append(str(exc))
                            self.stop()
                    gate.point_measured.connect(record, QtCore.Qt.ConnectionType.DirectConnection)
                    gate.error_occurred.connect(errors.append, QtCore.Qt.ConnectionType.DirectConnection)
                    gate.progress_updated.connect(gate_progress, QtCore.Qt.ConnectionType.DirectConnection)
                    gate.voltage_updated.connect(self.voltage_updated.emit, QtCore.Qt.ConnectionType.DirectConnection)
                    gate._do_run()
                    if errors: raise RuntimeError(errors[0])
                    complete = self.store.position_finished(iy, ix)
                    if self._is_running and not complete:
                        raise RuntimeError(f'Incomplete DGS at {where_now}. '
                                           'Scan stopped before moving to another position; partial data retained.')
                    self.position_finished.emit(iy, ix)
                    if not self.check_pause_and_stop(): break
                if not self.check_pause_and_stop(): break
                # Also return slowly after the final line. Leave Y (the line) where it is.
                if turned: self.status_updated.emit('Status: Slowly returning along the line to its start...')
                if not back(iy): break
            self.completed = self._is_running and count == total
            self.store.set_status('complete' if self.completed else 'interrupted')
        except Exception as exc:
            self.failure = str(exc)
            try: self.store.set_status('error', self.failure)
            except Exception: pass
        finally:
            try: self.station.smu.return_to_local()
            except Exception: pass
            # One completion signal for the entire scan, including errors/stops.
            self.finished.emit()
