"""Sweep variables in the B/V and Dual-Gate tabs: the gate path, persistence and a simulated run.

Until 27 Nov 2026 B/V swept "Control = a*CH1 + b*CH2" with the perpendicular combination at 0,
and Dual-Gate had a matrix of its own. Both now take their variables from the Measurement setup.
FieldRampTests: the B/V field ramp on the simulated magnet, interrupted, then resumed or reset.
"""
import json
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from PyQt6 import QtTest, QtWidgets

import sweep_variables as sv
import test_dashboard_workflow as dashboard_checks
from limits_helpers import N0, P0, use_setup
from measurements.B_V_sweep_gui import control_outputs, control_to_gate_voltages
from measurements.setup_window import hub as setup_hub

VARIABLES = sv.Variables([N0, P0])


class GatePathTests(unittest.TestCase):
    def test_the_swept_variable_moves_and_the_held_one_stays(self):
        n0 = np.array([-5.0, -4.0, -3.0])
        ch1, ch2 = control_to_gate_voltages(n0, VARIABLES, "n0", [("p0", 0.3)])
        volts = {"smu:1": ch1, "smu:2": ch2}
        np.testing.assert_allclose(N0.value(volts), n0)
        np.testing.assert_allclose(P0.value(volts), 0.3)
        # An output as the swept variable: the other channel held, or left where it is.
        ch1, ch2 = control_to_gate_voltages(n0 / 10, VARIABLES, "CH1", [("CH2", 0.1)])
        np.testing.assert_allclose(ch1, n0 / 10)
        np.testing.assert_allclose(ch2, 0.1)
        ch1, ch2 = control_to_gate_voltages(n0 / 10, VARIABLES, "CH1", present={"smu:2": -0.2})
        np.testing.assert_allclose(ch2, -0.2)

    def test_paths_the_variables_do_not_fix_are_refused(self):
        dac = sv.Variables([N0, sv.Variable.define("nd", {"dac:0": 1, "dac:1": 1})])
        cases = [(VARIABLES, "n0", [], "n0 uses CH1 and CH2, so one more variable over them must be held"),
                 (VARIABLES, "CH1", [], "CH2 stays where it is, but its voltage is not known"),
                 (dac, "nd", [("DAC1", 0.0), ("CH1", 0.0)], "drives at most two outputs, but these variables use "
                                                             "CH1, DAC0, DAC1"),
                 (VARIABLES, "x", [], "x is not a sweep variable"),
                 (VARIABLES, "n0", [("p0", float("nan"))], "must be finite")]
        for variables, name, held, text in cases:
            with self.subTest(name=name, held=held):
                with self.assertRaisesRegex(ValueError, text):
                    control_to_gate_voltages([0.0, 0.1], variables, name, held)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            control_to_gate_voltages([0, np.inf], VARIABLES, "CH1", [("CH2", 0)])
        # Variables on the uVoltDAQ drive the DACs as the gates V1 and V2.
        self.assertEqual(control_outputs(dac, "nd", [("DAC1", 0.05)]), ({1: "dac:0", 2: "dac:1"}, ("dac:0", "dac:1")))
        v1, v2 = control_to_gate_voltages([0.2], dac, "nd", [("DAC1", 0.05)])
        np.testing.assert_allclose((v1, v2), ([0.15], [0.05]))
        # A preview shows NaN for a channel whose voltage is not known.
        _ch1, ch2 = control_to_gate_voltages([0.1], VARIABLES, "CH1", unknown=np.nan)
        self.assertTrue(np.isnan(ch2).all())


class SweepVariableTabTests(unittest.TestCase):
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    setUp = dashboard_checks.DashboardWorkflowTests.setUp
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def rebuild_dashboard(self, storage, variables=()):
        self.close_dashboard()
        use_setup(self, variables=variables)
        (self.directory / 'value_storage').write_text(json.dumps(storage))
        self.station = dashboard_checks.Station()
        self.dashboard = dashboard_checks.LabMainWindow(self.station)
        self.app.processEvents()

    @staticmethod
    def choose(combo, name):
        combo.setCurrentIndex(combo.findText(name))

    def test_axes_the_setup_does_not_define_block_only_their_sweeps(self):
        self.rebuild_dashboard({'shared': {'c1_name': 'field', 'c2_name': 'doping'}})
        self.errors.assert_not_called()
        for window in (self.dashboard.dual_window, self.dashboard.position_dgs_window):
            self.assertFalse(window.begin_btn.isEnabled())
            self.assertIn('field is not a sweep variable of the Measurement setup', window.det_label.text())
        self.assertTrue(self.dashboard.bv_window.btn_begin.isEnabled())
        window = self.dashboard.dual_window
        fail = Mock(side_effect=AssertionError('An unusable sweep must not acquire or ramp'))
        with patch.object(self.station.smu.ch1.set_r, 'volt', fail), \
             patch.object(self.station.smu.ch2.set_r, 'volt', fail), \
             patch.object(self.station.camera.remote_lf, 'get_spectrum', fail):
            window.begin_sweep()  # also a direct call
            self.assertFalse(window.is_running)
            self.assertIsNone(window.sweep_worker)
            fail.assert_not_called()
        self.errors.assert_called_once()
        self.assertIn('field is not a sweep variable', self.errors.call_args.args[2])

    def test_the_matrix_is_the_setups_and_follows_its_changes(self):
        self.rebuild_dashboard({'dual_gate': {'c1_name': 'n0', 'c2_name': 'p0'}}, variables=(N0, P0))
        window = self.dashboard.dual_window
        self.assertEqual(window.axis_names(), ('n0', 'p0'))
        self.assertEqual([getattr(window, f'coeff_{key}').value() for key in 'abcd'], [0.7111, 1.2889, 0.7111, -1.2889])
        self.assertTrue(window.coeff_a.isReadOnly())
        self.assertEqual(window.v1_c1_label.text().strip(), '× CH1  +')
        self.assertTrue(window.begin_btn.isEnabled())
        # The setup defines n0 anew: the tab shows the new matrix at once.
        use_setup(self, variables=(sv.Variable.define('n0', {'smu:1': 1, 'smu:2': 1}), P0))
        setup_hub().changed.emit()
        self.assertEqual([window.coeff_a.value(), window.coeff_b.value()], [1.0, 1.0])
        # Variables on the uVoltDAQ: V1 and V2 are driven by the outputs they use. No voltage changes.
        use_setup(self, variables=(sv.Variable.define('n0', {'dac:0': 1, 'dac:3': 1}),
                                   sv.Variable.define('p0', {'dac:0': 1, 'dac:3': -1})))
        setup_hub().changed.emit()
        self.assertEqual(window.gate_outputs, {1: 'dac:0', 2: 'dac:3'})
        self.assertIn('V1 is driven by uVoltDAQ DAC0; V2 is driven by uVoltDAQ DAC3. No voltage was changed.',
                      window.status_lbl.text())
        self.assertEqual(window.v1_c2_label.text().strip(), '× DAC3')
        self.assertEqual(self.dashboard.position_dgs_window.gate_outputs, {1: 'dac:0', 2: 'dac:3'})
        # Two variables that depend on each other cannot be the axes.
        use_setup(self, variables=(N0, sv.Variable.define('p0', {'smu:1': 1.4222, 'smu:2': 2.5778})))
        setup_hub().changed.emit()
        self.assertIn('n0 and p0 depend on each other', window.det_label.text())
        self.assertFalse(window.begin_btn.isEnabled())
        self.errors.assert_not_called()

    def test_the_axes_and_holds_survive_tab_changes_and_a_restart(self):
        self.rebuild_dashboard({}, variables=(N0, P0))
        dual, bv = self.dashboard.dual_window, self.dashboard.bv_window
        self.choose(dual.c1_axis_combo, 'p0')
        self.choose(dual.c2_axis_combo, 'CH1')
        self.assertEqual([getattr(dual, f'coeff_{key}').value() for key in 'abcd'], [0.7111, -1.2889, 1, 0])
        self.choose(bv.sweep_variable_combo, 'n0')
        self.assertEqual(bv.hold_panel.holds(), [('p0', 0.0)])  # what n0 needs, added at once
        bv.hold_panel.rows[0].spin.setValue(0.3)
        path = self.directory / 'value_storage'
        saved = json.loads(path.read_text())
        self.assertEqual((saved['dual_gate']['c1_name'], saved['dual_gate']['c2_name']), ('p0', 'CH1'))
        self.assertEqual((saved['bv_sweep']['sweep_variable'], saved['bv_sweep']['held']), ('n0', [['p0', 0.3]]))
        self.assertNotIn('control_coeff_ch1', saved['bv_sweep'])
        for index in (1, 2, 1, 2):
            self.dashboard.tab_widget.setCurrentIndex(index)
            self.app.processEvents()
        self.assertEqual(dual.axis_names(), ('p0', 'CH1'))
        self.assertEqual(bv.hold_panel.holds(), [('p0', 0.3)])
        self.rebuild_dashboard(json.loads(path.read_text()), variables=(N0, P0))
        self.assertEqual(self.dashboard.dual_window.axis_names(), ('p0', 'CH1'))
        self.assertEqual(self.dashboard.bv_window.sweep_variable_combo.name(), 'n0')
        self.assertEqual(self.dashboard.bv_window.hold_panel.holds(), [('p0', 0.3)])
        self.errors.assert_not_called()

    def test_the_old_control_variable_becomes_a_swept_output_or_variable(self):
        # Control = 1*CH1 + 0*CH2 held CH2 at 0 V: now CH1 swept, CH2 held at 0 V.
        self.rebuild_dashboard({'bv_sweep': {'control_coeff_ch1': 1.0, 'control_coeff_ch2': 0.0}})
        bv = self.dashboard.bv_window
        self.assertEqual((bv.sweep_variable_combo.name(), bv.hold_panel.holds()), ('CH1', [('CH2', 0.0)]))
        # Any other control: the setup's first variable over CH1 and CH2, with what it needs held.
        self.rebuild_dashboard({'bv_sweep': {'control_coeff_ch1': 1.2889, 'control_coeff_ch2': 0.7771,
                                             'v_start': -0.5, 'v_end': -0.3}}, variables=(N0, P0))
        bv = self.dashboard.bv_window
        self.assertEqual((bv.sweep_variable_combo.name(), bv.hold_panel.holds()), ('n0', [('p0', 0.0)]))
        self.assertEqual(bv.gatemap_win.getAxis('bottom').labelText, 'n0')
        np.testing.assert_allclose(P0.value({'smu:1': bv.v1_grid, 'smu:2': bv.v2_grid}), 0.0, atol=1e-12)
        np.testing.assert_allclose(N0.value({'smu:1': bv.v1_grid[0], 'smu:2': bv.v2_grid[0]}), bv.v_coords)

    def test_a_sweep_its_variables_do_not_fix_cannot_start_or_contact_devices(self):
        self.rebuild_dashboard({}, variables=(N0, P0))
        window = self.dashboard.bv_window
        self.choose(window.sweep_variable_combo, 'n0')
        window.hold_panel.remove_row(window.hold_panel.rows[0])  # p0 no longer held
        self.assertIn('n0 uses CH1 and CH2, so one more variable over them must be held',
                      window.hold_panel.status_label.text())
        was_paused = getattr(self.station, 'live_status_paused', False)
        fail = Mock(side_effect=AssertionError('An unusable sweep must not contact devices'))
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning, \
             patch.object(self.station.monochromator, 'wavelength', fail), \
             patch.object(self.station.camera.remote_lf, 'get_wavelengths_cache', fail), \
             patch.object(self.station.camera, 'exposure_time', fail), \
             patch.object(self.station.smu.ch1.set_r, 'volt', fail), \
             patch.object(self.station.smu.ch2.set_r, 'volt', fail):
            window.v_start.setValue(0)
            window.v_end.setValue(.1)
            window.v_pts.setValue(2)
            window.update_coordinates_from_ui()
            self.assertIn('must be held', window.control_mapping_status.text())
            window.begin_sweep()
            self.assertFalse(window.is_running)
            self.assertIsNone(window.sweep_worker)
            self.assertEqual(getattr(self.station, 'live_status_paused', False), was_paused)
            self.assertEqual(warning.call_count, 1)
            self.assertIn('must be held', warning.call_args.args[2])
            fail.assert_not_called()

    def test_n0_on_the_uvoltdaq_drives_the_dacs_and_leaves_the_keysight_alone(self):
        dac_n0 = sv.Variable.define('n0', {'dac:0': 0.7111, 'dac:1': 1.2889})
        dac_p0 = sv.Variable.define('p0', {'dac:0': 0.7111, 'dac:1': -1.2889})
        self.rebuild_dashboard({}, variables=(dac_n0, dac_p0))
        window = self.dashboard.bv_window
        self.choose(window.sweep_variable_combo, 'n0')
        self.assertEqual(window.hold_panel.holds(), [('p0', 0.0)])
        self.assertEqual(window.driven_outputs(), ('dac:0', 'dac:1'))
        self.assertIn('DAC0', window.limits_line.label.text())
        window.hold_panel.rows[0].spin.setValue(0.002)
        for name, value in (('v_start', -.005), ('v_end', .005), ('v_pts', 2), ('b_start', 0), ('b_end', 0),
                            ('b_pts', 1), ('settling_box', 0), ('exposure_box', .01)):
            getattr(window, name).setValue(value)
        window.end_ramp_ground.setChecked(False)
        window.end_ramp_zero.setChecked(False)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running)
        self.assertTrue(window.data_measured_mask.all())
        # The last point, n0 = 0.005 with p0 = 0.002, on the DACs; the Keysight did not move.
        dacs = {'dac:0': self.station.dac.dac0.voltage(), 'dac:1': self.station.dac.dac1.voltage()}
        self.assertAlmostEqual(float(dac_n0.value(dacs)), 0.005, places=6)
        self.assertAlmostEqual(float(dac_p0.value(dacs)), 0.002, places=6)
        self.assertEqual((self.station.smu.ch1.volt(), self.station.smu.ch2.volt()), (0.0, 0.0))
        self.assertTrue(np.isnan(window.data_current_ch1).all())  # a DAC has no current readback
        saved_path = self.directory / 'dac-sweep.h5'
        window.save_sweep_data(file_path=str(saved_path))
        with h5py.File(saved_path) as data:
            self.assertEqual((data.attrs['gate_output_ch1'], data.attrs['gate_output_ch2']), ('dac:0', 'dac:1'))
            self.assertIn('no current readback', data.attrs['current_ch1_note'])
            np.testing.assert_allclose(dac_n0.value({'dac:0': data['v1_grid'][:], 'dac:1': data['v2_grid'][:]}),
                                       data['v_coords'][:][None, :], atol=1e-12)
        self.errors.assert_not_called()

    def test_a_simulated_sweep_of_n0_at_a_held_p0_records_what_it_swept(self):
        self.rebuild_dashboard({}, variables=(N0, P0))
        window = self.dashboard.bv_window
        self.dashboard.single_window.num_spectra_box.setValue(2)
        self.dashboard.single_window.save_value_storage()
        self.choose(window.sweep_variable_combo, 'n0')
        window.hold_panel.rows[0].spin.setValue(0.002)
        window.v_start.setValue(-.005)
        window.v_end.setValue(.005)
        window.v_pts.setValue(2)
        window.b_start.setValue(0)
        window.b_end.setValue(0)
        window.b_pts.setValue(1)
        window.end_ramp_ground.setChecked(False)
        window.end_ramp_zero.setChecked(False)
        window.begin_sweep()
        self.assertFalse(window.sweep_variable_combo.isEnabled())
        self.wait_for(lambda: not window.is_running)
        self.assertTrue(window.data_measured_mask.all())
        self.assertEqual(window.data_spectra.shape[:2], (1, 2))
        self.assertEqual(window.data_raw_spectra.shape[:3], (1, 2, 2))
        volts = {'smu:1': window.v1_grid, 'smu:2': window.v2_grid}
        np.testing.assert_allclose(N0.value(volts), [[-.005, .005]], atol=1e-12)
        np.testing.assert_allclose(P0.value(volts), .002, atol=1e-12)
        # Simulated voltage measurements include instrument noise.
        np.testing.assert_allclose(window.data_measured_v1, window.v1_grid, atol=.001)
        self.errors.assert_not_called()

        # Later edits do not change what an acquired run swept.
        self.choose(window.sweep_variable_combo, 'CH1')
        saved_path = self.directory / 'control-sweep.h5'
        window.save_sweep_data(file_path=str(saved_path))
        with h5py.File(saved_path) as data:
            self.assertEqual(data.attrs['control_variable'], 'n0')
            self.assertEqual(data.attrs['control_variable_definition'], 'n0 = 0.7111*CH1 + 1.2889*CH2')
            self.assertEqual(json.loads(data.attrs['held_variables_json']), [['p0', 0.002]])
            self.assertEqual(data.attrs['held_variables_definition'], 'p0 = 0.7111*CH1 - 1.2889*CH2 held at 0.002')
            self.assertEqual([item['name'] for item in json.loads(data.attrs['sweep_variables_json'])], ['n0', 'p0'])
            np.testing.assert_allclose(N0.value({'smu:1': data['v1_grid'][:], 'smu:2': data['v2_grid'][:]}),
                                       data['v_coords'][:][None, :], atol=1e-12)
            self.assertTrue(data['measured_mask'][:].all())
            self.assertEqual(data['raw_intensities'].shape[:3], (1, 2, 2))
            self.assertNotIn('control_coeff_ch1', data.attrs)


class FieldRampTests(unittest.TestCase):
    """The B/V tab's field ramp on the simulated magnet: Interrupt, Resume and Reset (Stop).

    Until 3 Dec 2026 Resume ended a ramp where Interrupt had held it: the magnet no longer
    reported sweeping, so the next point was measured at that field and recorded as the target.
    """
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    setUp = dashboard_checks.DashboardWorkflowTests.setUp
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for
    rebuild_dashboard = SweepVariableTabTests.rebuild_dashboard
    choose = staticmethod(SweepVariableTabTests.choose)

    TARGET = .02  # T: about 1.1 s from 0 T at 1.05 T/min

    def start_field_sweep(self):
        """n0 at one point (p0 held at 0) at 0 T, then at TARGET; the magnet ramps at 1.05 T/min."""
        self.rebuild_dashboard({'position': {'magnet_ramp_rate': 1.05 / 60}}, variables=(N0, P0))
        window = self.dashboard.bv_window
        # The B/V tab open, as when it is started by hand: a run locks the other tabs, Interrupt included.
        tabs = self.dashboard.tab_widget
        tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.widget(i).isAncestorOf(window.btn_pause)))
        self.choose(window.sweep_variable_combo, 'n0')
        for name, value in (('v_start', 0), ('v_end', 0), ('v_pts', 1), ('b_start', 0), ('b_end', self.TARGET),
                            ('b_pts', 2), ('settling_box', 0), ('exposure_box', .01)):
            getattr(window, name).setValue(value)
        window.variable_order.setCurrentText('Hold B, scan Control')
        window.end_ramp_ground.setChecked(False)
        window.end_ramp_zero.setChecked(False)
        self.assertEqual(self.station.magnet.output_field(), 0.0)
        window.begin_sweep()
        self.assertTrue(window.is_running)
        return window

    @staticmethod
    def field_shown(window):
        """The field the tab shows ("B = 0.0123 T"), from the worker's last reading."""
        try:
            return float(window.lbl_current_b.text().split('=')[1].split()[0])
        except (IndexError, ValueError):
            return 0.0

    def interrupt_mid_ramp(self, window):
        """Press Interrupt while the field ramps to TARGET; returns the field it holds at."""
        self.wait_for(lambda: self.field_shown(window) > .001)
        window.btn_pause.click()
        self.wait_for(lambda: 'Paused during magnet ramp' in window.lbl_status.text())
        QtTest.QTest.qWait(300)  # the worker holds the field and waits for Resume
        magnet = self.station.magnet
        held = magnet.output_field()
        self.assertLess(held, self.TARGET - .002, 'Interrupt came after the ramp had ended')
        self.assertFalse(magnet.is_sweeping())
        QtTest.QTest.qWait(300)
        self.assertEqual(magnet.output_field(), held)  # it holds while interrupted
        self.assertEqual(window.data_measured_mask[:, 0].tolist(), [True, False])
        return held

    def test_resume_ramps_on_to_the_field_before_the_next_point(self):
        window = self.start_field_sweep()
        held = self.interrupt_mid_ramp(window)
        self.assertEqual(self.station.magnet.field_sweep_rate(), 1.05)
        window.btn_pause.click()  # Resume
        self.wait_for(lambda: not window.is_running, timeout=10)
        self.assertTrue(window.data_measured_mask.all())
        measured = window.data_measured_b[:, 0]
        self.assertAlmostEqual(measured[1], self.TARGET, places=6,
                               msg=f'the point recorded at {window.b_coords[1]} T was measured at {measured[1]} T '
                                   f'(Interrupt held the field at {held} T)')
        self.assertEqual(self.station.magnet.output_field(), self.TARGET)
        self.errors.assert_not_called()

    def test_reset_during_an_interrupted_ramp_holds_the_field_and_keeps_the_data(self):
        window = self.start_field_sweep()
        held = self.interrupt_mid_ramp(window)
        window.btn_reset.click()  # Stop
        self.wait_for(lambda: not window.is_running, timeout=10)
        magnet = self.station.magnet
        self.assertEqual(magnet.output_field(), held)  # it did not ramp on
        self.assertFalse(magnet.is_sweeping())
        self.assertEqual(window.data_measured_mask[:, 0].tolist(), [True, False])
        with h5py.File(window.last_autosave_path) as data:
            self.assertEqual(data['measured_mask'][:, 0].tolist(), [True, False])
        self.errors.assert_not_called()


if __name__ == '__main__':
    unittest.main()
