"""Sweep variables in the Dual-Gate Sweep: the setup's variables as its axes, the matrix they
make, and the axes kept across tab changes and a restart.

Until 27 Nov 2026 the Dual-Gate tab had a matrix of its own and the B/V Sweep a control variable
(that tab merged into the Dual-Gate Sweep on 9 Dec 2026: tests/test_dgs_field_axis.py). Both
have taken their variables from the Measurement setup since.
"""
import json
import unittest
from unittest.mock import Mock, patch

import sweep_variables as sv
import test_dashboard_workflow as dashboard_checks
from limits_helpers import N0, P0, use_setup
from measurements.setup_window import hub as setup_hub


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

    def test_the_axes_survive_tab_changes_and_a_restart(self):
        self.rebuild_dashboard({}, variables=(N0, P0))
        dual = self.dashboard.dual_window
        self.choose(dual.c1_axis_combo, 'p0')
        self.choose(dual.c2_axis_combo, 'CH1')
        self.assertEqual([getattr(dual, f'coeff_{key}').value() for key in 'abcd'], [0.7111, -1.2889, 1, 0])
        path = self.directory / 'value_storage'
        saved = json.loads(path.read_text())
        self.assertEqual((saved['dual_gate']['c1_name'], saved['dual_gate']['c2_name']), ('p0', 'CH1'))
        for index in (1, 3, 1, 3):  # the Dual-Gate Sweep and the Vector Map
            self.dashboard.tab_widget.setCurrentIndex(index)
            self.app.processEvents()
        self.assertEqual(dual.axis_names(), ('p0', 'CH1'))
        self.rebuild_dashboard(json.loads(path.read_text()), variables=(N0, P0))
        self.assertEqual(self.dashboard.dual_window.axis_names(), ('p0', 'CH1'))
        self.errors.assert_not_called()


if __name__ == '__main__':
    unittest.main()
