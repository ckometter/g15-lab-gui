"""Position scan with a complete dual-gate sweep at each ANC300 X/Y offset.

Since 6 Dec 2026 Start, Size and Step are in µm when the Measurement setup has the scanner's
µm per V (in V without), and an Angle turns the scan about its Start point (position_dgs).
"""
import json
import math
import os
from pathlib import Path
import uuid
from datetime import datetime
from types import SimpleNamespace

import h5py
import numpy as np
import pyqtgraph as pg
from pyvisa.errors import InvalidSession
from PyQt6 import QtCore, QtWidgets

import measurement_setup as ms
from measurements import Dual_gate_sweep_gui as dual_gate_gui
from measurements.Dual_gate_sweep_gui import MainWindow, transform_c_to_v
from measurements.utils import configure_plot_axes
from measurement_data_paths import dated_measurement_filename, dated_measurement_path, move_recovery_file
from measurement_data_paths import measurement_data_dir, measurement_start_text
from measurement_filenames import dgs_filename
from position_dgs import (SCANNER_MAX_VOLTAGE, PositionScanStore, PositionSweepWorker, check_scan_volts,
                          converted_scan, pixel_text, plain_scan, plan_position_scan, recorded_scan_axes,
                          scanner_state, read_scanner_offsets)
from scanner_frame import ANGLE_DECIMALS, ANGLE_LIMIT, ScanFrame, angle_text
from scanner_safety import MAX_RAMP_RATE

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The scanner motion settings this tab remembers between starts (since 2 Dec 2026; before, every
# start began at the defaults; the angle since 6 Dec 2026). They have a section of their own in
# value_storage: the Dual-Gate settings this tab inherits are the Dual-Gate tab's, and it never
# saves those.
STORAGE_SECTION = 'position_dgs'
REMEMBERED_KEYS = ('move_rate', 'return_rate', 'settle', 'angle')
# Start, Size and Step: their tips, in the unit of the boxes (µm or V).
SCAN_TIPS = {
    'start': ('First position to measure ({unit}). Reading offsets fills this field without moving '
              'the scanner. A turned scan turns about this Start point.'),
    'size': ("Total span ({unit}): end = start + size, along the scan's own axis (the Angle turns "
             "it). Zero keeps this axis fixed."),
    'step': ('Spacing between measured positions ({unit}). Example: size 0.2 and step 0.1 give 3 '
             'positions, including both endpoints.'),
}


def storage_path():
    """The value_storage that the inherited Dual-Gate settings are read from (its load_storage)."""
    return Path(dual_gate_gui.parent_dir) / 'value_storage'


def remembered_motion():
    """The saved forward/Y rate, slow X return, position settling and angle; only finite numbers."""
    try:
        with open(storage_path(), encoding='utf-8') as f:
            section = json.load(f).get(STORAGE_SECTION)
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(section, dict):
        return {}
    return {key: float(value) for key, value in section.items() if key in REMEMBERED_KEYS
            and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}


class PositionDGSWindow(MainWindow):
    editable_current_compliance = False
    # The gates are the outputs the axis variables use, Keysight or uVoltDAQ, as in Dual-Gate
    # (until 27 Nov 2026 Position DGS drove both gates with the Keysight only).
    # Expected End shows the gate point count across all positions instead (on_progress_updated).
    estimate_sweep_time = False
    # No B axis (the Dual-Gate Sweep's Magnetic field group): an axis that tab keeps as B is the
    # variable it holds in B's place here (MainWindow.replace_field_axis).
    allow_field_axis = False

    def __init__(self, station, embed=False):
        self.store = None
        self._recorded_calibration = None
        self._scan_origin_loaded = False
        self.selected_position = None
        self._pending_scan = None
        # Start, Size and Step are in the Measurement setup's unit: µm with its µm per V, V without.
        # The scan shown keeps the angle, the unit and the scanner volts it ran with.
        self.scanner_calibration = ms.scanner_calibration()
        self.scan_angle, self.scan_unit, self.scan_x_V, self.scan_y_V = 0.0, 'V', None, None
        super().__init__(station, embed=embed)
        self.setWindowTitle('Position Dual-Gate Sweep')
        self.live_status_worker.pause()
        self.scan_box = QtWidgets.QGroupBox('Position scan · ANC300 X/Y')
        layout = QtWidgets.QGridLayout(self.scan_box)
        self.scan_inputs = {}
        self.scan_headers = {}  # their units: apply_scan_units
        for col, (key, text) in enumerate((('axis', 'Axis'), ('start', 'Start'), ('size', 'Size / span'),
                                           ('step', 'Step'))):
            self.scan_headers[key] = QtWidgets.QLabel(text)
            layout.addWidget(self.scan_headers[key], 0, col)
        for row, axis in enumerate(('x', 'y'), 1):
            layout.addWidget(QtWidgets.QLabel(axis.upper()), row, 0)
            for col, (name, default) in enumerate((('start', 0), ('size', 0.1), ('step', 0.1)), 1):
                box = QtWidgets.QDoubleSpinBox()
                box.setDecimals(4)
                # Permit invalid requests to be entered, then reject explicitly;
                # never silently clamp a requested scan at the safety limit.
                box.setRange(-1000 if name == 'start' else 0.0001 if name == 'step' else 0, 1000)
                box.setValue(default)
                box.setKeyboardTracking(False)
                self.scan_inputs[axis + '_' + name] = box
                layout.addWidget(box, row, col)
        # Read before the boxes exist: a save while they show their defaults would replace these.
        remembered = remembered_motion()
        # The angle that turns the scan about its Start point (since 6 Dec 2026).
        angle = QtWidgets.QDoubleSpinBox()
        angle.setRange(-ANGLE_LIMIT, ANGLE_LIMIT)
        angle.setDecimals(ANGLE_DECIMALS)
        angle.setSingleStep(15.0)
        angle.setSuffix('°')
        angle.setKeyboardTracking(False)
        angle.setValue(remembered.get('angle', 0.0) if abs(remembered.get('angle', 0.0)) <= ANGLE_LIMIT else 0.0)
        angle.setToolTip("Turns the scan about its Start point, from scanner +X towards +Y: the scan's X runs "
                         "along this angle and its Y at 90° to it, and X and Y move together. 0°: along the "
                         "scanner's X and Y, as before. Every position's X and Y outputs are checked against "
                         "the limits before anything moves. Remembered for the next start.")
        self.scan_inputs['angle'] = angle
        layout.addWidget(QtWidgets.QLabel('Angle'), 3, 0)
        layout.addWidget(angle, 3, 1)
        for row, (key, title, default) in enumerate((
                ('move_rate', 'Forward / Y rate (V/s)', 0.5),
                ('return_rate', 'Slow X return (V/s)', 0.2),
                ('settle', 'Position settling (s)', 0.2)), 4):
            box = QtWidgets.QDoubleSpinBox()
            box.setDecimals(3)
            box.setRange(0 if key == 'settle' else 0.001, 10 if key == 'settle' else MAX_RAMP_RATE)
            if key != 'settle':
                box.setSingleStep(0.1)  # the default step of 1 V/s per arrow click is too coarse
            # The last session's value, unless it is outside the box's range: then the default.
            value = remembered.get(key, default)
            box.setValue(value if box.minimum() <= value <= box.maximum() else default)
            self.scan_inputs[key] = box
            layout.addWidget(QtWidgets.QLabel(title), row, 0, 1, 2)
            layout.addWidget(box, row, 2, 1, 2)
        self.scan_inputs['settle'].setToolTip('Wait after reaching each scanner position, before starting its complete dual-gate sweep. Gate settling is set separately below. Remembered for the next start.')
        for key in ('move_rate', 'return_rate'):
            self.scan_inputs[key].setToolTip('Also capped by the scanner safety rate saved in the Dashboard. On a turned scan '
                                             'no axis moves faster than this. Remembered for the next start.')
        self.serpentine_box.setToolTip('Applies to the gate sweep within each scanner pixel. Scanner lines always run forward '
                                       'along X (the Angle turns it), return slowly, then step along Y.')
        # The Dual-Gate end ramp is not offered here: per-pixel sweeps keep their gates.
        with QtCore.QSignalBlocker(self.ramp_zero_box):
            self.ramp_zero_box.setChecked(False)
        self.ramp_zero_box.hide()
        self.read_origin_btn = QtWidgets.QPushButton('Use current scanner offsets')
        self.read_origin_btn.setToolTip('Read the connected ANC300 X/Y offsets into the Start fields. Does not move either axis or change Size or Step.')
        self.read_origin_btn.clicked.connect(self.read_scan_origin)
        layout.addWidget(self.read_origin_btn, 7, 0, 1, 4)
        self.scan_info = QtWidgets.QLabel(f'Limit: 0–{SCANNER_MAX_VOLTAGE:g} V. Read current offsets before starting.')
        self.scan_info.setWordWrap(True)
        layout.addWidget(self.scan_info, 8, 0, 1, 4)
        self.load_scan_btn = QtWidgets.QPushButton('Open saved position scan…')
        self.load_scan_btn.clicked.connect(self.open_scan)
        layout.addWidget(self.load_scan_btn, 9, 0, 1, 4)

        scroll = self.centralWidget().layout().itemAt(0).widget()
        scroll.widget().layout().insertWidget(0, self.scan_box)

        # Separate small position box, leaving the existing DGS plots intact.
        right_layout = self.tab1.layout()
        self.position_plot = pg.PlotWidget(title='Scan completion · click a pixel to load its DGS')
        self.position_plot.setFixedHeight(180)
        self.position_plot.setLabel('bottom', 'Scanner X offset', units='V')
        self.position_plot.setLabel('left', 'Scanner Y offset', units='V')
        configure_plot_axes(self.position_plot)
        self.position_image = pg.ImageItem(axisOrder='row-major')
        self.position_image.setColorMap(pg.colormap.get('viridis'))
        self.position_plot.addItem(self.position_image)
        self.position_grid = pg.PlotCurveItem(pen=pg.mkPen('#64748b', width=1), connect='finite')
        self.position_plot.addItem(self.position_grid)
        self.position_plot.getViewBox().setAspectLocked(True)
        self.position_marker = pg.ScatterPlotItem(size=14, pen=pg.mkPen('r', width=2), brush=None)
        self.position_plot.addItem(self.position_marker)
        # The DGS optical tab uses a grid; add the position selector below it.
        right_layout.addWidget(self.position_plot, right_layout.rowCount(), 0, 1, right_layout.columnCount())
        self.position_plot.scene().sigMouseClicked.connect(self.position_clicked)
        self.follow_position = QtWidgets.QCheckBox('Follow current scan pixel')
        self.follow_position.setChecked(True)
        layout.addWidget(self.follow_position, 10, 0, 1, 4)
        self.selected_label = QtWidgets.QLabel('No scan data yet')
        self.selected_label.setWordWrap(True)
        layout.addWidget(self.selected_label, 11, 0, 1, 4)
        self.scan_preview = QtWidgets.QLabel()
        self.scan_preview.setWordWrap(True)
        layout.addWidget(self.scan_preview, 12, 0, 1, 4)
        self.apply_scan_units()
        for key, box in self.scan_inputs.items():
            if key.startswith(('x_', 'y_')) or key == 'angle':
                box.valueChanged.connect(self.update_scan_preview)
        self.update_scan_preview()
        # A new µm per V in the Measurement setup converts Start, Size and Step, keeping their volts.
        from measurements.setup_window import hub as setup_hub
        setup_hub().changed.connect(self.on_scanner_setup_changed)
        self.reset_btn.setText('Stop scan')
        self.begin_btn.setText('Begin position scan')
        self.status_lbl.setWordWrap(True)
        self.lbl_expected_end.setWordWrap(True)

    def apply_scan_units(self):
        """Headers, ranges and tips of Start, Size and Step in the Measurement setup's unit."""
        unit = self.scanner_calibration.unit
        for key, text in (('start', 'Start'), ('size', 'Size / span'), ('step', 'Step')):
            self.scan_headers[key].setText(f'{text} ({unit})')
        # Wide ranges: a request outside the limits can be typed, and is refused, never clamped.
        span = 1000.0 if unit == 'V' else 1e6
        for axis in ('x', 'y'):
            for name, low in (('start', -span), ('size', 0.0), ('step', 0.0001)):
                box = self.scan_inputs[f'{axis}_{name}']
                box.setRange(low, span)
                box.setToolTip(SCAN_TIPS[name].format(unit=unit))

    def on_scanner_setup_changed(self):
        """A new µm per V in the Measurement setup: Start, Size and Step keep their volts, so the
        scan stays where it was on the scanner, and Size keeps its number of steps."""
        if getattr(self, 'plotter_mode', False) or not hasattr(self, 'scan_inputs'):
            return
        new, old = ms.scanner_calibration(), self.scanner_calibration
        if new == old:
            return
        keys = [f'{axis}_{name}' for axis in ('x', 'y') for name in ('start', 'size', 'step')]
        converted = converted_scan(self.scan_values(), old, new, self.scan_inputs['x_start'].decimals())
        values = {key: converted[key] for key in keys}
        self.scanner_calibration = new
        blockers = [QtCore.QSignalBlocker(self.scan_inputs[key]) for key in values]
        try:
            self.apply_scan_units()
            for key, value in values.items():
                self.scan_inputs[key].setValue(value)
        finally:
            for blocker in blockers:
                blocker.unblock()
        self.update_scan_preview()

    def scan_values(self):
        return {key: box.value() for key, box in self.scan_inputs.items()}

    def apply_position_plot_labels(self):
        """The position plot's axes: the scanner's X and Y offsets in V, or the scan's own axes."""
        if plain_scan(self.scan_angle, self.scan_unit):
            self.position_plot.setLabel('bottom', 'Scanner X offset', units='V')
            self.position_plot.setLabel('left', 'Scanner Y offset', units='V')
            return
        names = ScanFrame(self.scan_angle)
        self.position_plot.setLabel('bottom', f"Scanner {names.axis_name('x')} ({self.scan_unit})")
        self.position_plot.setLabel('left', f"Scanner {names.axis_name('y')} ({self.scan_unit})")

    def position_text(self, iy, ix):
        """'scanner X=9 V, Y=32 V', or 'X along 30° = 1 µm, Y along 120° = 0 µm (scanner …)'."""
        return pixel_text(self.scan_x, self.scan_y, iy, ix, self.scan_angle, self.scan_unit,
                          self.scan_x_V, self.scan_y_V)

    def save_storage(self):
        """Remember the scanner motion settings, in this tab's own section of value_storage.

        This independent panel must not overwrite the ordinary DGS settings: it writes nothing
        else. A value_storage that cannot be read is left as it is."""
        if getattr(self, 'plotter_mode', False):
            return
        if not all(key in getattr(self, 'scan_inputs', {}) for key in REMEMBERED_KEYS):
            return  # called by the Dual-Gate window while this one is still being built
        path = storage_path()
        try:
            data = {}
            if path.exists():
                with open(path, encoding='utf-8') as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError('it holds no settings')
            section = data.get(STORAGE_SECTION)
            section = dict(section) if isinstance(section, dict) else {}
            section.update({key: self.scan_inputs[key].value() for key in REMEMBERED_KEYS})
            data[STORAGE_SECTION] = section
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
        except (OSError, ValueError) as exc:
            print(f'Position DGS settings not saved in {path}: {exc}')

    def reload_gui_from_storage(self):
        if getattr(self, "plotter_mode", False):
            return
        # Retain this panel's gate settings and displayed data across tab changes.
        if hasattr(self, 'scan_inputs') and not self._scan_origin_loaded and not self.is_running:
            self.read_scan_origin()

    def read_scan_origin(self):
        if getattr(self, "plotter_mode", False):
            return
        if self.is_running:
            return
        try:
            x, y = read_scanner_offsets(self.station.piezo300)
            calibration = self.scanner_calibration
            self.scan_inputs['x_start'].setValue(float(calibration.to_unit('x', x)))
            self.scan_inputs['y_start'].setValue(float(calibration.to_unit('y', y)))
            self._scan_origin_loaded = True
            mode = 'SIMULATED' if self.station.piezo300.simulated else 'Physical'
            read_time = datetime.now().strftime('%H:%M:%S')
            if calibration.calibrated:
                where = (f"X={float(calibration.to_unit('x', x)):g} µm ({x:g} V), "
                         f"Y={float(calibration.to_unit('y', y)):g} µm ({y:g} V)")
            else:
                where = f'X={x:g} V, Y={y:g} V'
            self.scan_info.setText(f'{mode} ANC300 offsets copied to Start at {read_time}: {where}. No movement commanded.')
            self.scan_info.setStyleSheet('color: #7c3aed;' if mode == 'SIMULATED' else 'color: #047857;')
            if mode == 'SIMULATED':
                self.scan_info.setText(self.scan_info.text() + ' To read physical offsets, reconnect ANC300 in Devices / Errors.')
        except Exception as exc:
            self._scan_origin_loaded = False
            if isinstance(exc, InvalidSession) or 'invalid session handle' in str(exc).lower():
                self.scan_info.setText('ANC300 connection is closed. In Devices / Errors, use Connect / Retry for Attocube ANC300 while idle. Start values were not updated; no movement was commanded.')
            else:
                self.scan_info.setText(f'Scanner readback unavailable: {exc}. Start values were not updated. Check ANC300 in Devices / Errors, then retry.')
            self.scan_info.setStyleSheet('color: #b91c1c;')
        self.update_scan_preview()

    def update_scan_preview(self):
        """Preview geometry without asking any device for a value."""
        if not hasattr(self, 'scan_preview'):
            return  # still building the tab
        try:
            scan = self.scan_values()
            plan = plan_position_scan(scan, self.scanner_calibration, scan['angle'])
            x, y, unit, frame = plan['x'], plan['y'], plan['unit'], plan['frame']
            total = len(x) * len(y)
            totals = f'{total} positions total; one complete DGS at each. Limit: 0–{SCANNER_MAX_VOLTAGE:g} V.'
            lines = 'Finish DGS → next X. End of line → slow X return → step Y.'
            if plain_scan(plan['angle'], unit):
                parts = [f'{axis.upper()}: {coords[0]:g} → {coords[-1]:g} V ({len(coords)} positions)'
                         for axis, coords in (('x', x), ('y', y))]
            else:
                parts = [f'{frame.axis_name(axis)}: {coords[0]:g} → {coords[-1]:g} {unit} ({len(coords)} positions)'
                         for axis, coords in (('x', x), ('y', y))]
                parts.append(f"Scanner X {plan['x_V'].min():.4f} to {plan['x_V'].max():.4f} V, "
                             f"Y {plan['y_V'].min():.4f} to {plan['y_V'].max():.4f} V "
                             f"(calibration {frame.calibration.text()}).")
                if frame.turned:
                    lines = (f"Finish DGS → next position along {angle_text(frame.direction('x'))}. End of line → "
                             f"slow return along it → step along {angle_text(frame.direction('y'))}. "
                             "X and Y move together.")
            self.scan_preview.setText('\n'.join(parts + [totals, lines]))
            self.scan_preview.setStyleSheet('color: #475569;')
        except ValueError as exc:
            self.scan_preview.setText(f'Scan settings invalid: {exc}')
            self.scan_preview.setStyleSheet('color: #b91c1c;')

    def begin_sweep(self):
        if getattr(self, "plotter_mode", False):
            return
        if self.ramp_worker is not None and self.ramp_worker.isRunning():
            return
        if self.is_running:
            if self.is_paused: self.pause_sweep()
            return
        dashboard = getattr(self, 'dashboard', None)
        # A queued scan: the running queue counts as a measurement, so it is not asked about.
        others = dashboard is not None and self.queued_run is None and dashboard.measurement_active()
        if (self.ramp_worker and self.ramp_worker.isRunning()) or others:
            self.begin_blocked_reason = 'Finish the active measurement or movement before starting a position scan.'
            self.tell_user('warning', 'Device busy', self.begin_blocked_reason)
            return
        try:
            if not self._scan_origin_loaded:
                raise ValueError('Read the current scanner offsets before starting, then choose the scan origin and size.')
            self.on_scanner_setup_changed()  # Start, Size and Step in the Measurement setup's unit
            scan = self.scan_values()
            # Every position's X and Y volts, after the angle and the µm per V (position_dgs).
            scan.update(plan_position_scan(scan, self.scanner_calibration, scan['angle']))
            if scan['return_rate'] > scan['move_rate']:
                raise ValueError('The slow return rate must not exceed the forward rate.')
            check_scan_volts(scan, self.station.piezo300.scanner_settings)
            scanner_state(self.station.piezo300)
            transform_c_to_v(0, 0, self.coeff_a.value(), self.coeff_b.value(), self.coeff_c.value(), self.coeff_d.value())
            self.require_voltage_mode()
            self._pending_scan = scan
            self.save_storage()  # a scan's settings are remembered even if the GUI never closes normally
            super().begin_sweep()
        except Exception as exc:
            self.is_running = False
            self.station.live_status_paused = False
            self.set_inputs_enabled(True)
            self.begin_btn.setEnabled(True)
            self.pause_btn.setEnabled(False)
            text = str(exc)
            self.status_lbl.setText(text if text.startswith('Scan blocked') else f'Scan blocked: {text}')
            self.begin_blocked_reason = text
            self.tell_user('critical', 'Position scan blocked', text)

    def create_sweep_worker(self, params):
        scan = self._pending_scan
        self.scan_x, self.scan_y = scan['x'], scan['y']
        self.scan_angle, self.scan_unit = scan['angle'], scan['unit']
        self.scan_x_V, self.scan_y_V = scan['x_V'], scan['y_V']
        self.apply_position_plot_labels()
        self.position_counts = np.zeros((len(self.scan_y), len(self.scan_x)))
        self.selected_position = None
        directory = measurement_data_dir(parent_dir, self.measurement_started_at, autosave=True)
        path = Path(directory) / dated_measurement_filename(('autosave_PSDGS_' + self.measurement_started_at.strftime('%H%M%S') + '_' + uuid.uuid4().hex[:8] + '.h5'), self.measurement_started_at)
        store = PositionScanStore(path)
        metadata = {
            'measurement_started_at': measurement_start_text(self.measurement_started_at),
            'device_modes': self.measurement_device_modes,
            'exposure_time': params['exposure_time'], 'num_acquisitions': params['num_spectra'],
            'c1_name': self.c1_name_edit.text(), 'c2_name': self.c2_name_edit.text(),
            'filename_central_wavelength_nm': self.filename_wavelength_box.value(),
            'filename_wavelength_source': 'manual',
            'initial_field_T': self._filename_context['field'],
            'gate_coefficients': [params[k] for k in ('a', 'b', 'c', 'd')],
            'gate_sweep_mode': params['sweep_mode'], 'gate_serpentine': params['serpentine'],
            'gate_settling_s': params['settling_time'],
            'scanner_move_rate_V_s': scan['move_rate'], 'scanner_return_rate_V_s': scan['return_rate'],
            'position_settling_s': scan['settle'],
            # The sample name and every channel limit of this run (Measurement setup).
            **self.measurement_setup_snapshot.file_attributes(),
            # A queued scan: its record, entry number and note (docs/MEASUREMENT_QUEUE.md).
            **{f"queue_{key}": value for key, value in (self.queued_run or {}).items()},
        }
        storage = Path(parent_dir) / 'value_storage'
        if storage.exists(): metadata['value_storage'] = storage.read_text(encoding='utf-8')
        def calibration(prefix):
            window = self.single_spectra_window
            x, y = getattr(window, prefix + '_x', None), getattr(window, prefix + '_y', None)
            if x is None or y is None: return None
            raw = getattr(window, prefix + '_y_raw', None)
            return {'wavelength': x, 'intensity': y, 'raw_intensities': np.asarray([y]) if raw is None else raw}
        store.create(x=self.scan_x, y=self.scan_y, c1=self.c1_coords, c2=self.c2_coords,
                     wavelengths=params['wl_axis'], frames=params['num_spectra'],
                     v1=self.v1_grid, v2=self.v2_grid, metadata=metadata,
                     background=calibration('bg'), reference=calibration('ref'),
                     in_limits=self.sweep_plan.in_limits, scanner=scan)
        self.store = store
        self.load_recorded_calibration()
        worker = PositionSweepWorker(self.station, params, scan, store)
        worker.position_started.connect(self.on_position_started)
        worker.position_point.connect(self.on_position_point)
        worker.position_finished.connect(self.on_position_finished)
        self.update_position_map()
        return worker

    def set_inputs_enabled(self, enabled):
        super().set_inputs_enabled(enabled)
        self.c1_name_edit.setEnabled(enabled)
        self.c2_name_edit.setEnabled(enabled)
        if hasattr(self, 'scan_inputs'):
            for box in self.scan_inputs.values(): box.setEnabled(enabled)
            self.read_origin_btn.setEnabled(enabled)
            self.load_scan_btn.setEnabled(enabled)
        self.filename_wavelength_box.setEnabled(enabled)

    def on_position_started(self, iy, ix):
        if self.follow_position.isChecked() or self.selected_position is None:
            self.select_position(iy, ix)

    def on_position_point(self, iy, ix, point):
        self.position_counts[iy, ix] += 1
        self.update_position_map()
        if self.selected_position == (iy, ix):
            self.on_point_measured(*point)
            self.update_selected_label()

    def on_position_finished(self, iy, ix):
        if self.selected_position == (iy, ix): self.select_position(iy, ix)

    def on_progress_updated(self, current, total):
        self.progress_bar.setValue(int(100 * current / total))
        self.lbl_expected_end.setText(f'{current}/{total} gate points across {len(self.scan_x) * len(self.scan_y)} positions')

    def update_position_map(self):
        self.position_image.setImage(self.position_counts, levels=(0, max(1, len(self.c1_coords) * len(self.c2_coords))))
        dx = self.scan_x[1] - self.scan_x[0] if len(self.scan_x) > 1 else self.scan_inputs['x_step'].value()
        dy = self.scan_y[1] - self.scan_y[0] if len(self.scan_y) > 1 else self.scan_inputs['y_step'].value()
        self.position_image.setRect(QtCore.QRectF(self.scan_x[0] - dx/2, self.scan_y[0] - dy/2, len(self.scan_x)*dx, len(self.scan_y)*dy))
        signature = (id(self.scan_x), id(self.scan_y), dx, dy)
        if signature != getattr(self, '_grid_signature', None):
            self._grid_signature = signature
            xe = np.r_[self.scan_x - dx/2, self.scan_x[-1] + dx/2]
            ye = np.r_[self.scan_y - dy/2, self.scan_y[-1] + dy/2]
            gx, gy = [], []
            for edge in xe:
                gx.extend((edge, edge, np.nan)); gy.extend((ye[0], ye[-1], np.nan))
            for edge in ye:
                gx.extend((xe[0], xe[-1], np.nan)); gy.extend((edge, edge, np.nan))
            self.position_grid.setData(gx, gy)
            self.position_plot.autoRange()

    def position_clicked(self, event):
        if self.store is None or event.button() != QtCore.Qt.MouseButton.LeftButton: return
        if not self.position_plot.getViewBox().sceneBoundingRect().contains(event.scenePos()): return
        point = self.position_plot.getViewBox().mapSceneToView(event.scenePos())
        ix, iy = int(np.argmin(abs(self.scan_x - point.x()))), int(np.argmin(abs(self.scan_y - point.y())))
        self.follow_position.setChecked(False)
        self.select_position(iy, ix)

    def select_position(self, iy, ix):
        if self.store is None: return
        try:
            data = self.store.read_position(iy, ix)
        except Exception as exc:
            self.status_lbl.setText(f'Cannot read selected position: {exc}')
            return
        names = {'raw_intensities': 'data_raw_spectra', 'spectra': 'data_spectra'}
        for name, values in data.items():
            setattr(self, names.get(name, 'data_' + name), np.nan_to_num(values))
        if self.plotter_mode:
            from data_plotter import mask_unmeasured
            mask_unmeasured(self)
        self.selected_position = (iy, ix)
        self.position_marker.setData([self.scan_x[ix]], [self.scan_y[iy]])
        self.update_selected_label()
        # Clear stale plots even if the selected pixel has no measured gates yet.
        if not np.any(self.data_measured_mask):
            for img in (self.gatemap_img, self.vslice_img, self.hslice_img, self.t2_heatmap_img, self.t3_heatmap_img): img.clear()
            self.spectrum_curve.clear()
        elif self.plotter_mode:
            from data_plotter import redraw_gate_data
            redraw_gate_data(self)
        else:
            self.update_heatmaps_and_slices()
            self.reset_plot_scaling(reset_spectrum=True)
            self.on_crosshair_moved()
            self.on_tab2_crosshair_moved()
            self.on_tab3_crosshair_moved()

    def update_selected_label(self):
        iy, ix = self.selected_position
        measured = np.count_nonzero(self.data_measured_mask)
        total = len(self.c1_coords) * len(self.c2_coords)
        self.selected_label.setText(f'Displayed DGS at {self.position_text(iy, ix)} · {measured}/{total} gate points')

    def pause_sweep(self):
        if not self.is_running: return
        self.is_paused = not self.is_paused
        if self.is_paused: self.sweep_worker.pause()
        else: self.sweep_worker.resume()
        self.pause_btn.setText('Resume' if self.is_paused else 'Interrupt')
        self.status_lbl.setText('Pause requested; the current acquisition may finish.' if self.is_paused else 'Status: Scanning...')
        # Keep all manual movement and competing polling locked while paused.

    def reset_sweep(self):
        if self.is_running:
            self.sweep_worker.stop()
            self.pause_btn.setEnabled(False)
            self.reset_btn.setEnabled(False)
            self.status_lbl.setText('Stopping after the current operation; no return movement will be commanded.')

    def on_sweep_finished(self):
        worker = self.sweep_worker
        self.is_running = self.is_paused = False
        self.station.live_status_paused = False
        self.begin_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText('Interrupt')
        self.reset_btn.setEnabled(True)
        self.save_btn.setEnabled(self.store is not None)
        self.set_inputs_enabled(True)
        if self.selected_position is not None: self.select_position(*self.selected_position)
        state = 'complete' if worker.completed else 'interrupted'
        # The scan streamed into its recovery file on this computer when the data folder is on a
        # network drive (so that a network drop could not stop it); now the file moves there.
        with self.store.lock:
            self.store.path = move_recovery_file(self.store.path, parent_dir)
        self.status_lbl.setText(f'Position scan {state}. All acquired points saved automatically.')
        self.status_lbl.setToolTip(self.store.path)
        if worker.failure:
            self.status_lbl.setText(f'Position scan error: {worker.failure}. Partial data retained.')
            self.tell_user('critical', 'Position scan error', worker.failure)
            self.run_ended.emit('error', worker.failure)
        else:
            self.run_ended.emit('finished' if worker.completed else 'stopped',
                                '' if worker.completed else 'Stopped with Stop scan.')

    def trigger_autosave(self, was_interrupted=False):
        if getattr(self, "plotter_mode", False):
            return
        # Acquisition streams directly into the recovery file after each point.
        pass

    def default_sweep_filename(self):
        return dgs_filename(**self._filename_context,
                            wavelength=self.filename_wavelength_box.value(),
                            positions=(self.scan_x, self.scan_y),
                            position_unit=self.scan_unit, angle=self.scan_angle)

    def save_sweep_data(self, file_path=None):
        if getattr(self, "plotter_mode", False):
            return
        if self.store is None: return
        if isinstance(file_path, bool): file_path = None
        if file_path is None:
            directory = measurement_data_dir(parent_dir, getattr(self, 'measurement_started_at', None))
            file_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save entire position scan', str(Path(directory) / dated_measurement_filename(self.default_sweep_filename(), getattr(self, "measurement_started_at", None))), 'HDF5 (*.h5)')
            if not file_path: return
            file_path = dated_measurement_path(file_path, getattr(self, "measurement_started_at", None))
        try:
            self.store.copy_to(file_path)
            with self.store.lock, h5py.File(file_path, 'r+') as f:
                f.attrs['filename_central_wavelength_nm'] = self.filename_wavelength_box.value()
            self.status_lbl.setText(f'Saved all positions: {Path(file_path).name}')
            self.status_lbl.setToolTip(str(file_path))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, 'Save error', str(exc))

    def open_scan(self, file_path=None):
        if self.is_running: return
        if not file_path or isinstance(file_path, bool):
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open position scan', measurement_data_dir(parent_dir), 'HDF5 (*.h5)')
            if not file_path: return
        try:
            with h5py.File(file_path, 'r') as f:
                if f.attrs.get('schema') != 'PSDGS-1': raise ValueError('This file is not a PSDGS dataset.')
                # A turned or calibrated scan (since 6 Dec 2026): its own coordinates, in its unit.
                x_key = 'x_coords' if 'x_coords' in f else 'x_voltages'
                y_key = 'y_coords' if 'y_coords' in f else 'y_voltages'
                for attr, key in [('scan_x', x_key), ('scan_y', y_key),
                                  ('c1_coords', 'c1_coords'), ('c2_coords', 'c2_coords'),
                                  ('v1_grid', 'v1_grid'), ('v2_grid', 'v2_grid'),
                                  ('energy_axis', 'energy_axis'), ('wavelength_axis', 'wavelength_axis')]:
                    setattr(self, attr, f[key][:])
                self.linear_energy_axis = np.linspace(self.energy_axis[0], self.energy_axis[-1], len(self.energy_axis))
                self.scan_angle, self.scan_unit, self.scan_x_V, self.scan_y_V = recorded_scan_axes(f)
                self.position_counts = np.zeros((len(self.scan_y), len(self.scan_x)))
                for iy in range(len(self.scan_y)):
                    for ix in range(len(self.scan_x)):
                        self.position_counts[iy, ix] = np.count_nonzero(f['measured_mask'][iy, ix])
                self._filename_context = {'exposure': f.attrs['exposure_time'], 'acquisitions': f.attrs['num_acquisitions'],
                    'field': f.attrs.get('initial_field_T', 0),
                    'axes': [(f.attrs['c1_name'], self.c1_coords.copy()), (f.attrs['c2_name'], self.c2_coords.copy())]}
                self.filename_wavelength_box.setValue(f.attrs.get('filename_central_wavelength_nm', 1090))
                self.measurement_started_at = datetime.fromisoformat(f.attrs['measurement_started_at'])
                for edit, name in ((self.c1_name_edit, f.attrs['c1_name']), (self.c2_name_edit, f.attrs['c2_name'])):
                    with QtCore.QSignalBlocker(edit): edit.setText(name)
                for axis, coords in ((1, self.c1_coords), (2, self.c2_coords)):
                    for suffix, value in [('start', coords[0]), ('end', coords[-1]), ('pts', len(coords))]:
                        box = getattr(self, f'c{axis}_{suffix}')
                        with QtCore.QSignalBlocker(box): box.setValue(value)
                self.update_variable_names()
                # Restore the recorded transform after the normal name handler,
                # which can otherwise force physical-channel names to identity.
                for key, value in zip(('a', 'b', 'c', 'd'), json.loads(f.attrs['gate_coefficients'])):
                    box = getattr(self, 'coeff_' + key)
                    with QtCore.QSignalBlocker(box): box.setValue(value)
                self.update_coordinates_from_ui()
            self.store = PositionScanStore(file_path)
            self.load_recorded_calibration()
            self.apply_position_plot_labels()
            self.update_position_map()
            self.select_position(0, 0)
            self.save_btn.setEnabled(True)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, 'Open scan error', str(exc))

    def load_recorded_calibration(self):
        recorded = SimpleNamespace()
        with self.store.lock, h5py.File(self.store.path, 'r') as f:
            for group, prefix in [('background', 'bg'), ('reference', 'ref')]:
                for suffix, key in [('x', 'wavelength'), ('y', 'intensity')]:
                    setattr(recorded, prefix + '_' + suffix, f[group][key][:] if group in f else None)
        self._recorded_calibration = recorded

    def get_processed_spectra(self):
        # Display recorded calibration even if Single Spectra has since changed.
        live = self.single_spectra_window
        if self._recorded_calibration is not None:
            self.single_spectra_window = self._recorded_calibration
        try:
            return super().get_processed_spectra()
        finally:
            self.single_spectra_window = live
