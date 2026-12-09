"""Scans and moves at any angle, and the scanner's µm per V (since 6 Dec 2026).

Simulated controllers and fakes only: nothing here opens a port or moves a real scanner.
"""
import json
import math
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from dataclasses import replace
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from PyQt6 import QtCore, QtTest, QtWidgets

# The lab GUI imports the dual-gate window before it builds its tabs, and that module makes every
# QDoubleSpinBox its ScientificDoubleSpinBox: importing it first tests the boxes the GUI shows.
from measurements.Dual_gate_sweep_gui import ScientificDoubleSpinBox, SweepWorker
import measurement_setup as ms
import position_dgs
from drivers.attocube_anc150 import AttocubeANC150
from drivers.attocube_anc300 import AttocubeANC300
from limits_helpers import use_setup
from measurement_filenames import dgs_filename
from measurements import setup_window as sw
from measurements.photoluminescence_map_gui import PLMapWorker
from measurements.position_tab import PositionTab
from measurements.scalar_map_gui import ScalarMapWorker
from measurements.scanner_calibration_dialog import calibration_from_marks
from position_dgs import (PositionScanStore, PositionSweepWorker, check_scan_volts, converted_scan,
                          pixel_text, plan_position_scan, recorded_scan_axes)
from scanner_frame import (MICRON, MapScannerPlan, ScanFrame, ScannerCalibration, angle_text,
                           check_targets, convert_positions, normal_angle, polar_delta,
                           position_axis_label)
from scanner_safety import ScannerSettings, validate_map_scanner_targets

CALIBRATED = ScannerCalibration(0.5, 0.25)  # µm per V of X and of Y
COS30, SIN30 = math.cos(math.radians(30)), math.sin(math.radians(30))


def type_and_enter(box, text):
    """Type into a spin box as a user does: replace its number, then press Enter (ASCII only)."""
    box.selectAll()
    QtTest.QTest.keyClicks(box, text)
    QtTest.QTest.keyClick(box, QtCore.Qt.Key.Key_Return)


class ScannerFrameTests(unittest.TestCase):
    def test_a_turned_scan_turns_about_its_start_point_with_each_axis_factor(self):
        frame = ScanFrame(30, CALIBRATED, (5.0, 4.0))  # Start point X 5 µm (10 V), Y 4 µm (16 V)
        self.assertEqual(tuple(float(value) for value in frame.volts(5.0, 4.0)), (10.0, 16.0))
        # 2 µm along the scan's X run along 30° on the sample, 1 µm along its Y along 120°.
        x, y = frame.volts(7.0, 4.0)
        self.assertAlmostEqual(float(x), (5 + 2 * COS30) / 0.5)
        self.assertAlmostEqual(float(y), (4 + 2 * SIN30) / 0.25)
        x, y = frame.volts(5.0, 5.0)
        self.assertAlmostEqual(float(x), (5 - SIN30) / 0.5)
        self.assertAlmostEqual(float(y), (4 + COS30) / 0.25)
        u, v = frame.scan_coords(*frame.volts(np.array([7.0, 6.5]), np.array([4.0, 3.0])))
        np.testing.assert_allclose(u, [7.0, 6.5])
        np.testing.assert_allclose(v, [4.0, 3.0])
        self.assertEqual((frame.axis_name('x'), frame.axis_name('y')), ('X along 30°', 'Y along 120°'))
        self.assertEqual(frame.point_text(7.0, 4.0), f'X along 30° = 7 µm, Y along 120° = 4 µm '
                                                     f'(scanner {(5 + 2 * COS30) / 0.5:.4f} V, 20.0000 V)')
        # Quarter turns are exact: a scan along 90° leaves X at its Start, to the last bit.
        x, _ = ScanFrame(90, CALIBRATED, (5.0, 4.0)).volts(np.linspace(5, 9, 5), 4.0)
        self.assertTrue(np.all(x == 10.0))
        # 0° (or a whole turn) without a calibration: the scanner's X and Y in volts, as before.
        frame = ScanFrame(360)
        self.assertFalse(frame.turned)
        self.assertEqual(tuple(float(value) for value in frame.volts(9.0, 32.0)), (9.0, 32.0))
        self.assertEqual(frame.point_text(9.0, 32.0), 'X = 9 V, Y = 32 V')

    def test_angles_and_calibrations_are_checked(self):
        self.assertEqual([normal_angle(angle) for angle in (390, -190, 180, -180, 360, -30)],
                         [30.0, 170.0, 180.0, 180.0, 0.0, -30.0])
        self.assertEqual(angle_text(-390), '-30°')
        for angle in (361, -400, math.nan, True, '30'):
            with self.subTest(angle=angle), self.assertRaisesRegex(ValueError, 'scan angle'):
                ScanFrame(angle)
        with self.assertRaisesRegex(ValueError, 'for both X and Y, or none for either'):
            ScannerCalibration(0.5, None)
        with self.assertRaisesRegex(ValueError, '1e-05 to 100 µm/V'):
            ScannerCalibration(0.5, 200)
        self.assertEqual(ScannerCalibration.from_dict({}).unit, 'V')
        self.assertEqual(ScannerCalibration.from_dict(CALIBRATED.to_dict()), CALIBRATED)
        self.assertEqual(CALIBRATED.unit, MICRON)
        self.assertEqual(CALIBRATED.text(), 'X 0.5 µm/V, Y 0.25 µm/V')
        self.assertEqual(ScannerCalibration(0.4, 0.4).text(), '0.4 µm/V (X and Y)')
        # A new factor keeps the volts: a position stays where it was on the scanner.
        self.assertAlmostEqual(float(convert_positions(10.0, 'x', ScannerCalibration(), CALIBRATED)), 5.0)
        self.assertAlmostEqual(float(convert_positions(5.0, 'y', CALIBRATED, ScannerCalibration(0.5, 0.5))), 10.0)

    def test_moves_towards_a_direction_labels_and_target_checks(self):
        self.assertEqual(polar_delta(1.0, 90, CALIBRATED), {1: 0.0, 2: 4.0})
        self.assertEqual(polar_delta(1.0, 180, ScannerCalibration()), {1: -1.0, 2: 0.0})
        delta = polar_delta(2.0, 30, CALIBRATED)
        self.assertAlmostEqual(delta[1], 2 * COS30 / 0.5)
        self.assertAlmostEqual(delta[2], 2 * SIN30 / 0.25)
        with self.assertRaises(ValueError):
            polar_delta(math.inf, 0, CALIBRATED)
        with self.assertRaisesRegex(ValueError, r'^Scan blocked: scanner Y would be 61\.0000 V at row 1, outside its '
                                                r'0 to 60 V limits\. Nothing was moved\.$'):
            check_targets(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[10.0, 20.0], [61.0, 62.0]]), 0, 60,
                          where=lambda axis, index: f'row {index[0]}')
        self.assertEqual(position_axis_label('position X'), 'position X')  # as before 6 Dec 2026
        self.assertEqual(position_axis_label('position Y', 0, MICRON), 'position Y (µm)')
        self.assertEqual(position_axis_label('position X', 30, MICRON), 'position X along 30° (µm)')
        self.assertEqual(position_axis_label('position Y', -30, 'V'), 'position Y along 60° (V)')
        self.assertEqual(position_axis_label('B', 30, MICRON), 'B')


class SimulatedScannerTestCase(unittest.TestCase):
    """A simulated ANC300 with the default safety settings (0 to 60 V)."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        guard = patch('pyvisa.ResourceManager', side_effect=AssertionError('Hardware access forbidden'))
        guard.start()
        self.addCleanup(guard.stop)
        settings = patch('scanner_safety.ScannerSettings.load', return_value=ScannerSettings())
        settings.start()
        self.addCleanup(settings.stop)
        self.scanner = AttocubeANC300('angle_scanner_test', 'simulated')
        self.addCleanup(self.scanner.close)

    def at(self, x, y):
        """Put the simulated outputs at (x, y) V without a ramp."""
        self.scanner._write_voltage_step(1, float(x))
        self.scanner._write_voltage_step(2, float(y))

    def voltages(self):
        return round(self.scanner.get_voltage(1), 6), round(self.scanner.get_voltage(2), 6)

    def recorded_writes(self):
        """(writes, patch): the patch records each write as (axis, V) and still makes it."""
        writes = []
        original = self.scanner._write_voltage_step

        def write(axis, value):
            writes.append((axis, round(float(value), 9)))
            original(axis, value)
        return writes, patch.object(self.scanner, '_write_voltage_step', side_effect=write)

    @staticmethod
    def fast_wait():
        return patch('scanner_safety.wait_for_motion', side_effect=lambda seconds, keep_running: keep_running())

    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(10)
        self.assertTrue(predicate())
        self.app.processEvents()


class TogetherRampTests(SimulatedScannerTestCase):
    def test_together_ramps_keep_both_outputs_on_the_line_and_check_every_step(self):
        self.at(10, 10)
        self.scanner.configure_motion(ScannerSettings(rate=0.5, increment=1.0))
        events = []
        original = self.scanner._write_voltage_step

        def write(axis, value):
            events.append(('write', axis, round(float(value), 9)))
            original(axis, value)

        def wait(seconds, keep_running):
            events.append(('wait', round(seconds, 9)))
            return keep_running()
        with patch('scanner_safety.wait_for_motion', side_effect=wait), \
                patch.object(self.scanner, '_write_voltage_step', side_effect=write), \
                patch.object(self.scanner, 'get_offset_and_mode', wraps=self.scanner.get_offset_and_mode) as check:
            self.assertTrue(self.scanner.ramp_voltages({1: 13.0, 2: 11.5}, together=True))
        # Every step moves both by their share, at most the 1 V increment, after largest share / rate.
        self.assertEqual(events, [('wait', 2.0), ('write', 1, 11.0), ('write', 2, 10.5),
                                  ('wait', 2.0), ('write', 1, 12.0), ('write', 2, 11.0),
                                  ('wait', 2.0), ('write', 1, 13.0), ('write', 2, 11.5)])
        self.assertEqual(check.call_count, 6)  # each axis's mode and offset before each of its steps
        self.assertEqual(self.voltages(), (13.0, 11.5))

    def test_a_stopped_together_ramp_holds_both_on_the_line_and_targets_are_checked_first(self):
        self.at(10, 10)
        self.scanner.configure_motion(ScannerSettings(rate=0.5, increment=1.0))
        writes, recording = self.recorded_writes()
        waits = []

        def wait(seconds, keep_running):
            waits.append(seconds)
            return len(waits) < 2  # Stop during the second wait
        with patch('scanner_safety.wait_for_motion', side_effect=wait), recording:
            self.assertFalse(self.scanner.ramp_voltages({1: 13.0, 2: 11.5}, together=True))
            self.assertEqual(writes, [(1, 11.0), (2, 10.5)])
            with self.assertRaisesRegex(ValueError, 'outside the configured 0 to 60 V limits'):
                self.scanner.ramp_voltages({1: 12.0, 2: 61.0}, together=True)
        self.assertEqual(writes, [(1, 11.0), (2, 10.5)])
        self.assertEqual(self.voltages(), (11.0, 10.5))


class MapScannerTests(SimulatedScannerTestCase):
    TURNED = dict(x_param='position X', y_param='position Y', x_start=5.0, y_start=10.0, angle=90.0,
                  scanner_calibration={'x_um_per_V': 0.5, 'y_um_per_V': 0.5})

    def test_a_turned_map_checks_every_point_in_volts_after_the_turn(self):
        plan = MapScannerPlan(self.TURNED)
        self.assertTrue(plan.turned)
        self.assertEqual(plan.targets(5.5, 10.0), {1: 10.0, 2: 21.0})  # the map's X runs along +Y
        x_grid, y_grid = plan.check([5.0, 5.5], [10.0, 10.5], 0, 60)
        np.testing.assert_allclose(x_grid, [[10, 10], [9, 9]])
        np.testing.assert_allclose(y_grid, [[20, 21], [20, 21]])
        with self.assertRaisesRegex(ValueError, r'^Map blocked: scanner Y would be 21\.0000 V at the point X along '
                                                r'90° = 5\.5 µm, Y along 180° = 10 µm \(scanner 10\.0000 V, '
                                                r'21\.0000 V\), outside its 0 to 20\.5 V limits\. Nothing was moved\.$'):
            plan.check([5.0, 5.5], [10.0, 10.5], 0, 20.5)
        self.assertEqual(plan.axis_label('position X'), 'position X along 90° (µm)')
        self.assertEqual(plan.file_attributes(), {
            'scan_angle_deg': 90.0, 'scanner_unit': 'µm', 'scan_pivot': [5.0, 10.0],
            'scan_frame': 'turned 90° about the Start point X 5 µm, Y 10 µm; calibration 0.5 µm/V (X and Y)'})

    def test_a_map_at_0_degrees_in_volts_moves_its_swept_axes_as_before(self):
        plan = MapScannerPlan(dict(x_param='position X', y_param='B', x_start=9.0, y_start=0.0))
        self.assertFalse(plan.turned)
        self.assertEqual(plan.targets(9.5, 1.0), {1: 9.5})
        x_grid, y_grid = plan.grids([9.0, 9.5], [0.0, 1.0])
        np.testing.assert_allclose(x_grid, [[9.0, 9.5], [9.0, 9.5]])
        self.assertIsNone(y_grid)
        self.assertEqual(plan.axis_label('position X'), 'position X')
        with self.assertRaisesRegex(ValueError, r"^Map blocked: scanner X would be 61\.0000 V at the map's X value "
                                                r"61 V, outside its 0 to 60 V limits\. Nothing was moved\.$"):
            plan.check([9.0, 61.0], [0.0], 0, 60)
        self.assertIsNone(validate_map_scanner_targets(None, dict(x_param='B', y_param='n0'), [0.0], [0.0]))

    def test_a_turned_map_with_one_position_axis_starts_the_other_where_the_scanner_is(self):
        params = dict(x_param='position X', y_param='B', x_start=10.0, y_start=0.0, angle=30.0)
        self.assertTrue(MapScannerPlan.needs_present(params))
        with self.assertRaisesRegex(ValueError, 'present position'):
            MapScannerPlan(params)
        self.at(10.0, 20.0)
        with patch.object(self.scanner, '_write_voltage_step') as write:
            plan = validate_map_scanner_targets(self.scanner, params, [10.0, 12.0], [0.0, 0.5])
            self.assertEqual(plan.frame.start, (10.0, 20.0))  # read now, not moved
            targets = plan.targets(12.0, 0.5)  # 2 V along 30°
            self.assertAlmostEqual(targets[1], 10 + 2 * COS30)
            self.assertAlmostEqual(targets[2], 20 + 2 * SIN30)
            with self.assertRaisesRegex(ValueError, r'^Map blocked: scanner Y would be 70\.0000 V'):
                validate_map_scanner_targets(self.scanner, dict(params, angle=90.0), [10.0, 60.0], [0.0])
            write.assert_not_called()

    def test_map_workers_move_a_turned_point_together_and_an_unturned_one_x_then_y(self):
        self.scanner.configure_motion(ScannerSettings(rate=1, increment=0.5))
        for worker_class in (PLMapWorker, ScalarMapWorker):
            for angle, order in ((90.0, [1, 2, 1, 2]), (0.0, [1, 1, 2, 2])):
                with self.subTest(worker=worker_class.__name__, angle=angle):
                    params = dict(self.TURNED, angle=angle)
                    self.at(10.0, 20.0)
                    worker = worker_class(SimpleNamespace(piezo300=self.scanner), params)
                    worker.scanner_plan = validate_map_scanner_targets(self.scanner, params, [5.0, 5.5], [10.0, 10.5])
                    writes, recording = self.recorded_writes()
                    with self.fast_wait(), recording:
                        worker.apply_sweep_values('position X', 5.5, 'position Y', 10.5)
                    # Along 90° from the Start point (10, 20) V the point is at X 9 V, Y 21 V; at 0°
                    # it is X 11 V, Y 21 V, X first.
                    self.assertEqual(self.voltages(), (9.0, 21.0) if angle else (11.0, 21.0))
                    self.assertEqual([axis for axis, _ in writes], order)


class PositionScanTests(unittest.TestCase):
    SCAN = dict(x_start=5.0, x_size=1.0, x_step=0.5, y_start=10.0, y_size=0.5, y_step=0.5)
    GATES = dict(a=1, b=0, c=0, d=1, c1_start=0, c1_end=.1, c1_pts=3, c2_start=0, c2_end=.1, c2_pts=2)

    def test_a_turned_scan_in_microns_gives_every_position_in_volts_and_checks_them(self):
        plan = plan_position_scan(self.SCAN, ScannerCalibration(0.5, 0.5), 90)
        np.testing.assert_allclose(plan['x'], [5.0, 5.5, 6.0])
        np.testing.assert_allclose(plan['y'], [10.0, 10.5])
        # At 90° the scan's X runs along the scanner's +Y and its Y along -X, about the Start point
        # (5, 10) µm = (10, 20) V.
        np.testing.assert_allclose(plan['x_V'], [[10, 10, 10], [9, 9, 9]])
        np.testing.assert_allclose(plan['y_V'], [[20, 21, 22], [20, 21, 22]])
        self.assertEqual((plan['unit'], plan['angle']), ('µm', 90.0))
        with self.assertRaisesRegex(ValueError, r'^Scan blocked: scanner Y would be 22\.0000 V at the position X along '
                                                r'90° = 6 µm, Y along 180° = 10 µm \(scanner 10\.0000 V, 22\.0000 V\), '
                                                r'outside its 0 to 21\.5 V limits\. Nothing was moved\.$'):
            check_scan_volts(plan, ScannerSettings(maximum=21.5))
        self.assertEqual(pixel_text(plan['x'], plan['y'], 1, 2, 90, 'µm', plan['x_V'], plan['y_V']),
                         'X along 90° = 6 µm, Y along 180° = 10.5 µm (scanner 9.0000 V, 22.0000 V)')

    def test_a_scan_in_volts_at_0_degrees_plans_and_refuses_as_before(self):
        plan = plan_position_scan(dict(x_start=9.0, x_size=0.2, x_step=0.1, y_start=32.0, y_size=0.0, y_step=0.1))
        np.testing.assert_allclose(plan['x_V'], [[9.0, 9.1, 9.2]])
        np.testing.assert_allclose(plan['y_V'], [[32.0, 32.0, 32.0]])
        self.assertEqual(pixel_text(plan['x'], plan['y'], 0, 1), 'scanner X=9.1 V, Y=32 V')
        with self.assertRaisesRegex(ValueError, r'^Scanner voltage 60\.1 V is outside 0–60 V\. Scan blocked\.$'):
            plan_position_scan(dict(x_start=59.9, x_size=0.2, x_step=0.1, y_start=32.0, y_size=0.0, y_step=0.1))
        with self.assertRaisesRegex(ValueError, 'exact multiple of its voltage step'):
            plan_position_scan(dict(x_start=9.0, x_size=1.0, x_step=0.3, y_start=32.0, y_size=0.0, y_step=0.1))
        # In µm at 0°: the scanner's own axes, every position's volts checked.
        with self.assertRaisesRegex(ValueError, r'^Scan blocked: scanner X would be 61\.0000 V at the position X = '
                                                r'30\.5 µm, Y = 0 µm \(scanner 61\.0000 V, 0\.0000 V\)'):
            plan_position_scan(dict(x_start=29.5, x_size=1.0, x_step=0.5, y_start=0.0, y_size=0.0, y_step=0.1),
                               ScannerCalibration(0.5, 0.5))

    def test_a_new_factor_keeps_a_scan_where_it_was_on_the_scanner(self):
        volts = dict(x_start=10.0, x_size=2.0, x_step=0.5, y_start=20.0, y_size=0.0, y_step=0.1, angle=30.0)
        microns = converted_scan(volts, ScannerCalibration(), CALIBRATED)
        self.assertEqual(microns, dict(x_start=5.0, x_size=1.0, x_step=0.25, y_start=5.0, y_size=0.0,
                                       y_step=0.025, angle=30.0))
        self.assertEqual(converted_scan(microns, CALIBRATED, ScannerCalibration()), volts)
        # Size keeps its number of steps when the step is rounded to the boxes' decimals.
        third = ScannerCalibration(1 / 3, 1 / 3)
        odd = converted_scan(dict(volts, x_size=3.0, x_step=1.0), ScannerCalibration(), third)
        self.assertEqual((odd['x_step'], odd['x_size']), (0.3333, 0.9999))

    def test_filenames_say_microns_and_the_angle(self):
        common = dict(exposure=.5, acquisitions=4, axes=[('Vg', [-1, 1])], positions=([5, 5.5, 6], [10, 10.5]))
        self.assertEqual(dgs_filename(**common, position_unit='µm', angle=30),
                         'PSDGS_RC_0T_0p5s_4a_1090nm_Vg_m1-1V_2_X5-6um_Y10-10p5um_3x2_a30deg_.h5')
        self.assertEqual(dgs_filename(**common, angle=-390),
                         'PSDGS_RC_0T_0p5s_4a_1090nm_Vg_m1-1V_2_X5-6V_Y10-10p5V_3x2_am30deg_.h5')
        self.assertEqual(dgs_filename(**common, angle=360),
                         'PSDGS_RC_0T_0p5s_4a_1090nm_Vg_m1-1V_2_X5-6V_Y10-10p5V_3x2_.h5')

    @staticmethod
    def create(path, plan):
        x, y = (plan['x'], plan['y']) if plan else ([9.0, 9.1], [32.0])
        PositionScanStore(path).create(x=x, y=y, c1=[0.0], c2=[0.0], wavelengths=[500.0, 600.0], frames=1,
                                       v1=np.zeros((1, 1)), v2=np.zeros((1, 1)), metadata={'sample': 'G15'},
                                       scanner=plan)

    def test_a_turned_scan_file_records_its_axes_and_every_positions_volts(self):
        plan = plan_position_scan(self.SCAN, ScannerCalibration(0.5, 0.5), 90)
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.create(directory / 'turned.h5', plan)
        with h5py.File(directory / 'turned.h5', 'r') as f:
            self.assertNotIn('x_voltages', f)
            np.testing.assert_allclose(f['x_coords'][()], plan['x'])
            self.assertEqual((f['x_coords'].attrs['units'], f['x_coords'].attrs['axis']), ('µm', 'scanner X along 90°'))
            self.assertEqual(f['y_coords'].attrs['axis'], 'scanner Y along 180°')
            self.assertEqual((f.attrs['scan_angle_deg'], f.attrs['scanner_unit']), (90.0, 'µm'))
            np.testing.assert_allclose(f.attrs['scan_pivot'], [5.0, 10.0])
            self.assertIn('turned 90° about the Start point', f.attrs['scan_frame'])
            self.assertIn('X and Y move together', f.attrs['scan_order'])
            self.assertEqual(f['spectra'].shape[:2], (2, 3))
            angle, unit, x_volts, y_volts = recorded_scan_axes(f)
        self.assertEqual((angle, unit), (90.0, 'µm'))
        np.testing.assert_allclose(x_volts, plan['x_V'])
        np.testing.assert_allclose(y_volts, plan['y_V'])
        # A scan in volts at 0° keeps the scales of before; a file from before reads as such.
        self.create(directory / 'plain.h5', plan_position_scan(
            dict(x_start=9.0, x_size=0.1, x_step=0.1, y_start=32.0, y_size=0.0, y_step=0.1)))
        with h5py.File(directory / 'plain.h5', 'r') as f:
            np.testing.assert_allclose(f['x_voltages'][()], [9.0, 9.1])
            self.assertEqual(f.attrs['scan_order'], 'X forward; slow X return to start; then Y step')
            self.assertEqual(f.attrs['scan_pivot'].shape, (0,))
            self.assertEqual(recorded_scan_axes(f)[:2], (0.0, 'V'))
        self.create(directory / 'old.h5', None)
        with h5py.File(directory / 'old.h5', 'r') as f:
            self.assertEqual(recorded_scan_axes(f), (0.0, 'V', None, None))

    def fake_station(self, start=(30.0, 30.0)):
        """A scanner fake that records its writes, and gates the checks accept."""
        values = {1: start[0], 2: start[1]}
        scanner = Mock(spec=['get_axis_status', 'get_voltage', 'set_voltage'])
        scanner.get_axis_status.side_effect = lambda axis: {'offset': values[axis], 'mode': 'off'}
        scanner.get_voltage.side_effect = lambda axis: values[axis]
        writes = []

        def set_voltage(axis, value):
            writes.append((axis, float(value)))
            values[axis] = float(value)
        scanner.set_voltage.side_effect = set_voltage
        station = SimpleNamespace(smu=Mock(), piezo300=scanner)
        for channel in (station.smu.ch1, station.smu.ch2):
            channel.source_mode.return_value = 'VOLT'
            channel.volt.return_value = 0.
        store = Mock()
        store.position_finished.return_value = True
        return station, store, writes

    def test_a_turned_scan_moves_x_and_y_together_along_its_lines(self):
        station, store, writes = self.fake_station()
        scan = plan_position_scan(dict(self.SCAN), ScannerCalibration(0.5, 0.5), 90)
        scan.update(move_rate=5.0, return_rate=1.0, settle=0)
        moves = []
        real = position_dgs.ramp_scanner_together

        def together(scanner, targets, rate, keep_running, wait=None):
            moves.append(({axis: round(float(value), 9) for axis, value in targets.items()}, rate))
            return real(scanner, targets, rate, keep_running, wait=lambda seconds: True)
        worker = PositionSweepWorker(station, self.GATES, scan, store)
        with patch.object(SweepWorker, '_do_run'), \
                patch('position_dgs.ramp_scanner_together', side_effect=together), \
                patch('position_dgs.ramp_scanner') as along_one_axis:
            worker.run()
        self.assertEqual(worker.failure, '')
        along_one_axis.assert_not_called()
        # The Start point (5, 10) µm is (10, 20) V; along 90° each line runs along +Y, the next one
        # 0.5 µm (1 V) towards -X. Slowly to the first position, along the line, slowly back along
        # it, then to the next line.
        line_0 = ([({1: 10.0, 2: 20.0}, 1.0)] + [({1: 10.0, 2: y}, 5.0) for y in (20.0, 21.0, 22.0)]
                  + [({1: 10.0, 2: 20.0}, 1.0)])
        line_1 = ([({1: 9.0, 2: 20.0}, 5.0)] + [({1: 9.0, 2: y}, 5.0) for y in (20.0, 21.0, 22.0)]
                  + [({1: 9.0, 2: 20.0}, 1.0)])
        self.assertEqual(moves, line_0 + line_1)
        readbacks = [call.args[2] for call in store.position_started.call_args_list]
        self.assertEqual(readbacks, [[10.0, y] for y in (20.0, 21.0, 22.0)] + [[9.0, y] for y in (20.0, 21.0, 22.0)])
        # From (30, 30) V to (10, 20) V both outputs step together, on the line at every step.
        pairs = list(zip(writes[0::2], writes[1::2]))
        end = next(n for n, ((_, x), (_, y)) in enumerate(pairs) if (x, y) == (10.0, 20.0))
        for (x_axis, x), (y_axis, y) in pairs[:end + 1]:
            self.assertEqual((x_axis, y_axis), (1, 2))
            self.assertAlmostEqual(x - 30, 2 * (y - 30))
        self.assertTrue(all(0 <= value <= 60 for _, value in writes))

    def test_a_turned_scan_with_a_position_outside_the_limits_moves_nothing(self):
        station, store, writes = self.fake_station()
        scan = plan_position_scan(dict(self.SCAN), ScannerCalibration(0.5, 0.5), 90)
        scan['y_V'] = scan['y_V'].copy()
        scan['y_V'][1, 2] = 61.0
        scan.update(move_rate=5.0, return_rate=1.0, settle=0)
        worker = PositionSweepWorker(station, self.GATES, scan, store)
        worker.run()
        self.assertIn('Scan blocked: scanner Y would be 61.0000 V at the position X along 90° = 6 µm, '
                      'Y along 180° = 10.5 µm', worker.failure)
        self.assertEqual(writes, [])
        store.set_status.assert_called_once_with('error', worker.failure)


class DashboardScannerTests(SimulatedScannerTestCase):
    def setUp(self):
        super().setUp()
        self.stepper = AttocubeANC150('angle_stepper_test', 'simulated')
        self.addCleanup(self.stepper.close)
        # The tab's value_storage: a new, empty folder.
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('measurements.position_tab.parent_dir', str(self.directory)))

    def tab(self):
        with patch.object(PositionTab, 'save_storage'):
            tab = PositionTab(SimpleNamespace(piezo300=self.scanner, piezo150=self.stepper))
        tab.polling_timer.stop()
        self.addCleanup(self.close_tab, tab)
        return tab

    def close_tab(self, tab):
        for worker in (tab.scanner_worker, tab.stepper_worker):
            if worker:
                worker.stop()
                worker.wait(3000)
        if tab.calibration_dialog is not None:
            tab.calibration_dialog.close()
        self.app.processEvents()

    def click_and_wait(self, tab, button):
        tab.refresh_scanner_readbacks()
        self.assertTrue(button.isEnabled())
        button.click()
        self.wait_for(lambda: not tab.scanner_moving())

    def test_arrows_move_the_step_in_microns_and_turned_arrows_move_both_outputs_together(self):
        use_setup(self, scanner=CALIBRATED)
        self.scanner.configure_motion(ScannerSettings(rate=1, increment=0.5))
        self.at(10, 20)
        tab = self.tab()
        self.assertIsInstance(tab.s_angle_spin, ScientificDoubleSpinBox)
        self.assertEqual((tab.s_step_unit.text(), tab.vx_set_spin.suffix()), ('µm', ' µm'))
        tab.refresh_scanner_readbacks()
        self.assertEqual(tab.vx_label.text(), 'X: 5.0000 µm (10.000 V)')
        self.assertEqual(tab.vy_set_spin.value(), 5.0)  # 20 V at 0.25 µm/V
        tab.s_step_size_edit.setText('1')
        writes, recording = self.recorded_writes()
        with self.fast_wait(), recording:
            self.click_and_wait(tab, tab.s_btn_right)  # at 0°: X alone, 1 µm = 2 V
            self.assertEqual(self.voltages(), (12.0, 20.0))
            self.assertEqual({axis for axis, _ in writes}, {1})
            type_and_enter(tab.s_angle_spin, '30')
            self.assertEqual(tab.s_angle_spin.value(), 30)
            self.assertIn('along 30°', tab.s_btn_right.toolTip())
            writes.clear()
            self.click_and_wait(tab, tab.s_btn_right)  # 1 µm along 30°
            x, y = 12 + COS30 / 0.5, 20 + SIN30 / 0.25
            self.assertAlmostEqual(self.scanner.get_voltage(1), x)
            self.assertAlmostEqual(self.scanner.get_voltage(2), y)
            self.assertEqual([axis for axis, _ in writes], [1, 2] * 4)  # together, in 4 steps of at most 0.5 V
            self.click_and_wait(tab, tab.s_btn_up)  # 1 µm along 120°
            self.assertAlmostEqual(self.scanner.get_voltage(1), x - SIN30 / 0.5)
            self.assertAlmostEqual(self.scanner.get_voltage(2), y + COS30 / 0.25)
        self.assertIn('Scanner ramp complete.', tab.scanner_status.text())

    def test_the_move_row_moves_towards_a_direction_and_refuses_targets_outside_the_limits(self):
        use_setup(self, scanner=CALIBRATED)
        self.scanner.configure_motion(ScannerSettings(rate=1, increment=0.5))
        self.at(10, 20)
        tab = self.tab()
        tab.refresh_scanner_readbacks()
        self.assertEqual(tab.polar_distance.suffix(), ' µm')
        writes, recording = self.recorded_writes()
        with self.fast_wait(), recording:
            type_and_enter(tab.polar_distance, '2')
            type_and_enter(tab.polar_direction, '180')
            tab.polar_move_btn.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.assertEqual(self.voltages(), (6.0, 20.0))  # 2 µm towards -X: X alone, 4 V
            self.assertEqual({axis for axis, _ in writes}, {1})
            writes.clear()
            type_and_enter(tab.polar_distance, '20')  # 20 µm towards +Y: Y would be 100 V
            type_and_enter(tab.polar_direction, '90')
            tab.polar_move_btn.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.assertEqual(writes, [])
            self.assertIn('outside the configured 0 to 60 V limits', tab.scanner_status.text())
            type_and_enter(tab.polar_distance, '0')
            tab.polar_move_btn.click()
            self.assertIn('Use a positive distance to move.', tab.scanner_status.text())
            self.assertEqual(writes, [])
        self.assertEqual(self.voltages(), (6.0, 20.0))

    def test_the_arrow_angle_is_remembered(self):
        tab = self.tab()
        type_and_enter(tab.s_angle_spin, '-45')
        self.assertTrue(tab.save_storage())
        saved = json.loads((self.directory / 'value_storage').read_text())['position']
        self.assertEqual(saved['scanner_arrow_angle'], -45)
        self.assertEqual(self.tab().s_angle_spin.value(), -45)

    def test_a_new_factor_shows_the_dashboard_boxes_in_microns_with_the_same_volts(self):
        use_setup(self)
        tab = self.tab()
        self.assertEqual(tab.setscan_btn.text(), 'Setscan X, Y (absolute V)')
        tab.scan_targets['x'].setValue(10.0)
        tab.scan_targets['y'].setValue(20.0)
        tab.s_step_size_edit.setText('0.5')
        tab.polar_distance.setValue(2.0)
        use_setup(self, scanner=CALIBRATED)
        tab.on_setup_changed()
        self.assertEqual((tab.scan_targets['x'].value(), tab.scan_targets['y'].value()), (5.0, 5.0))
        self.assertEqual(tab.s_step_size_edit.text(), '0.25')
        self.assertEqual(tab.polar_distance.value(), 1.0)
        self.assertEqual(tab.setscan_btn.text(), 'Setscan X, Y (absolute µm)')
        self.scanner.configure_motion(ScannerSettings(rate=1, increment=0.5))
        with self.fast_wait():
            tab.setscan_btn.click()  # 5 µm, 5 µm: still 10 V, 20 V
            self.wait_for(lambda: not tab.scanner_moving())
        self.assertEqual(self.voltages(), (10.0, 20.0))

    def test_calibrate_proposes_the_factor_from_two_marks_and_only_the_setup_keeps_it(self):
        use_setup(self)
        tab = self.tab()
        hub = sw.SetupHub()  # not the dashboards' hub: no Measurement setup window opens here
        proposals = []
        hub.scanner_calibration_proposed.connect(lambda calibration, note: proposals.append((calibration, note)))
        with patch('measurements.scanner_calibration_dialog.hub', return_value=hub):
            tab.open_scanner_calibration()
            dialog = tab.calibration_dialog
            self.assertFalse(dialog.use_button.isEnabled())
            self.at(10, 20)
            dialog.mark_buttons['A'].click()
            self.at(14, 20)  # across the feature along X, moved with the Dashboard's controls
            dialog.mark_buttons['B'].click()
            self.assertEqual(dialog.mark_labels['B'].text(), 'X 14.000 V, Y 20.000 V')
            type_and_enter(dialog.length_box, '2')  # 2 µm from A to B
            self.assertEqual(dialog.result_label.text(), 'Gives 0.5 µm/V (X and Y). Now: none: scanner positions in V.')
            dialog.use_button.click()  # the setup window was cancelled
            self.assertEqual(proposals[0][0], ScannerCalibration(0.5, 0.5))
            self.assertIn('2 µm between A (X 10.000 V, Y 20.000 V) and B (X 14.000 V, Y 20.000 V) gives '
                          '0.5 µm/V for X. Y had none, so it takes the same', proposals[0][1])
            self.assertIn('Not kept', dialog.status_label.text())
            hub.scanner_calibration_proposed.connect(  # "Use these settings"
                lambda calibration, note: ms.apply(replace(ms.current(), scanner=calibration)))
            dialog.use_button.click()
        self.assertEqual(ms.scanner_calibration(), ScannerCalibration(0.5, 0.5))
        self.assertEqual(dialog.status_label.text(), 'The Measurement setup keeps it: 0.5 µm/V (X and Y).')
        tab.on_setup_changed()
        self.assertEqual(dialog.mark_labels['B'].text(), 'X 14.000 V, Y 20.000 V (7.0000 µm, 10.0000 µm)')

    def test_calibration_from_marks_per_axis_or_one_factor_for_both(self):
        none, both = ScannerCalibration(), ScannerCalibration(0.5, 0.5)
        calibration, _note, warning = calibration_from_marks((10, 20), (10.1, 28), 2.0, 'y', both)
        self.assertEqual((calibration, warning), (ScannerCalibration(0.5, 0.25), ''))  # X keeps its factor
        _calibration, _note, warning = calibration_from_marks((10, 20), (10.5, 28), 2.0, 'y', both)
        self.assertIn('B is also 0.500 V off A in X', warning)
        calibration, note, _warning = calibration_from_marks((10, 20), (13, 24), 2.0, 'xy', none)
        self.assertEqual(calibration, ScannerCalibration(0.4, 0.4))
        self.assertIn('One factor assumes X and Y move the same per volt.', note)
        for marks, length, message in (((None, (1, 1)), 2.0, 'Mark A and B first'),
                                       (((10, 20), (10.005, 20)), 2.0, 'move the scanner across the feature'),
                                       (((10, 20), (14, 20)), 0.0, 'Type the length'),
                                       (((10, 20), (11, 20)), 2000.0, 'outside 1e-05 to 100 µm/V')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                calibration_from_marks(*marks, length, 'x', none)


class ScannerSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_the_setup_keeps_the_scanner_calibration_and_files_record_it(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(ms.reset)
        setup = ms.MeasurementSetup('G15', scanner=CALIBRATED)
        data = setup.to_dict()
        self.assertEqual((data['version'], data['scanner']), (5, {'x_um_per_V': 0.5, 'y_um_per_V': 0.25}))
        self.assertEqual(ms.MeasurementSetup.from_dict(data), setup)
        self.assertEqual(json.loads(setup.file_attributes()['scanner_calibration_json']),
                         {'x_um_per_V': 0.5, 'y_um_per_V': 0.25})
        self.assertEqual(json.loads(ms.MeasurementSetup('G15').file_attributes()['scanner_calibration_json']), {})
        ms.save_setup(setup, folder)
        self.assertEqual(ms.load_setup(folder), (setup, ''))
        # Saved before the scanner had a calibration (version 4): none, and the setup says so.
        del data['scanner']
        data['version'] = 4
        (folder / ms.SETUP_FILENAME).write_text(json.dumps(data), encoding='utf-8')
        older, note = ms.load_setup(folder)
        self.assertEqual(older.scanner, ScannerCalibration())
        self.assertIn("It also holds the scanner's µm per V now. There is none yet", note)
        use_setup(self, scanner=CALIBRATED)
        self.assertEqual(ms.scanner_calibration(), CALIBRATED)

    def test_the_setup_window_takes_a_typed_factor_for_x_and_y(self):
        code = Path(self.enterContext(tempfile.TemporaryDirectory()))
        dialog = sw.MeasurementSetupDialog(ms.MeasurementSetup('G15'), code_dir=code, focus='scanner')
        self.addCleanup(dialog.deleteLater)
        x, y = dialog.scanner_boxes['x'], dialog.scanner_boxes['y']
        self.assertEqual((x.text(), y.text()), ('none', 'none'))
        self.assertTrue(dialog.scanner_same.isChecked())
        self.assertFalse(y.isEnabled())
        type_and_enter(x, '0.4')
        self.assertEqual((x.value(), y.value()), (0.4, 0.4))
        self.assertIn('1 V moves X 0.4 µm and Y 0.4 µm', dialog.scanner_note.text())
        self.assertEqual(dialog.build_setup().scanner, ScannerCalibration(0.4, 0.4))
        dialog.scanner_same.setChecked(False)
        type_and_enter(y, '0')  # none for Y only
        self.assertFalse(dialog.ok_button.isEnabled())
        self.assertIn('give X and Y each a µm per V, or neither', dialog.error_label.text())
        type_and_enter(y, '0.2')
        self.assertTrue(dialog.ok_button.isEnabled())
        dialog.accept()
        self.assertEqual(dialog.result_setup.scanner, ScannerCalibration(0.4, 0.2))


if __name__ == '__main__':
    unittest.main()
