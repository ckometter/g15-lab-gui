"""The sweep variables' table in the Measurement setup window, the tabs' Hold rows, and a map
with a gate axis while another variable is held at a value."""
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import h5py
import numpy as np
from PyQt6 import QtWidgets

import measurement_setup as ms
import sweep_variables as sv
import test_dashboard_workflow as dashboard_checks
from limits_helpers import N0, P0, use_setup
from measurements import setup_window as sw
from measurements.variable_widgets import HoldPanel

KEYSIGHT = ("smu:1", "smu:2")


class VariableTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.code = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def dialog(self, setup):
        dialog = sw.MeasurementSetupDialog(setup, code_dir=self.code)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_the_table_shows_the_variables_and_returns_what_was_entered(self):
        dialog = self.dialog(ms.MeasurementSetup(variables=sv.Variables([N0, P0])))
        self.assertEqual(dialog.build_setup().variables, sv.Variables([N0, P0]))
        _widget, name, boxes = dialog.variable_rows[0]
        self.assertEqual((name.text(), boxes["smu:1"].value(), boxes["smu:2"].value(), boxes["dac:0"].value()),
                         ("n0", 0.7111, 1.2889, 0.0))
        _widget, name, boxes = dialog.add_variable_row()
        self.assertEqual(name.text(), "Vc1")
        self.assertIn("Vc1 needs at least one output with a coefficient other than 0", dialog.error_label.text())
        self.assertFalse(dialog.ok_button.isEnabled())
        boxes["dac:0"].setValue(1.0)
        boxes["dac:3"].setValue(-1.0)
        self.assertTrue(dialog.ok_button.isEnabled())
        for text, problem in (("N0", "Two variables are called N0"), ("CH2", "CH2 is the name of an output"),
                              ("B", "the name of another sweep axis")):
            name.setText(text)
            self.assertIn(problem, dialog.error_label.text())
            self.assertFalse(dialog.ok_button.isEnabled())
        name.setText("d")
        dialog.remove_variable_row(dialog.variable_rows[0])  # n0
        dialog.accept()
        self.assertEqual(dialog.result_setup.variables.text(), "p0 = 0.7111·CH1 − 1.2889·CH2; d = DAC0 − DAC3")


class HoldPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def panel(self, axes, outputs=KEYSIGHT, required=None):
        panel = HoldPanel(lambda: list(axes), lambda: outputs, required=required)
        self.addCleanup(panel.deleteLater)
        return panel

    def test_it_holds_what_the_axes_need_and_says_what_is_missing(self):
        use_setup(self, variables=(N0, P0))
        axes = ["n0"]
        panel = self.panel(axes)
        changes = []
        panel.changed.connect(lambda: changes.append(1))
        self.assertEqual((panel.holds(), panel.problem()), ([("p0", 0.0)], ""))
        self.assertIn("n0 = 0.7111·CH1 + 1.2889·CH2 · p0 = 0.7111·CH1 − 1.2889·CH2", panel.definition_label.text())
        combo = panel.rows[0].combo  # what is not swept or held already
        self.assertEqual([combo.itemText(index) for index in range(combo.count())], ["p0", "CH1", "CH2"])
        panel.rows[0].spin.setValue(0.3)
        self.assertTrue(changes)
        self.assertEqual(panel.queue_value(), [["p0", 0.3]])
        panel.remove_row(panel.rows[0])
        self.assertEqual(panel.problem(), "n0 uses CH1 and CH2, so one more variable over them must be held at a value.")
        self.assertFalse(panel.status_label.isHidden())
        # Sweeping p0 instead: n0 is held. Both swept: a hold of an axis is dropped.
        axes[:] = ["p0"]
        panel.refresh()
        self.assertEqual(panel.holds(), [("n0", 0.0)])
        axes[:] = ["n0", "p0"]
        panel.refresh()
        self.assertEqual((panel.holds(), panel.problem()), ([], ""))
        # A scanner map holds nothing, unless asked: then the gates stay at n0 and p0.
        axes[:] = ["position X", "B"]
        panel.refresh()
        self.assertEqual((panel.holds(), panel.problem()), ([], ""))
        panel.add_free_row()
        self.assertIn("one more variable", panel.problem())
        panel.add_free_row()
        self.assertEqual(([name for name, _value in panel.holds()], panel.problem()), (["n0", "p0"], ""))

    def test_axes_on_outputs_the_tab_does_not_drive_get_no_holds(self):
        use_setup(self, variables=(sv.Variable.define("nd", {"dac:0": 1, "dac:1": 1}),))
        panel = self.panel(["nd"])
        self.assertEqual(panel.holds(), [])
        self.assertEqual(panel.problem(), "nd uses DAC0 and DAC1, which this tab does not drive.")
        # Every wired output must be set: Capacitance and Transport.
        wired = ("dac:0", "dac:1", "dac:3")
        panel = self.panel(["nd"], outputs=wired, required=lambda: wired)
        self.assertEqual(panel.holds(), [("DAC0", 0.0), ("DAC3", 0.0)])
        self.assertEqual(panel.problem(), "")

    def test_a_queue_entry_holds_name_value_pairs(self):
        self.assertIsNone(HoldPanel.queue_problem("Held", [["p0", 0.3]]))
        for value in ("p0", [["p0"]], [["p0", "0.3"]], [["p0", float("nan")]], [["p0", 0.12345]], [[3, 0.1]],
                      [["p0", 2000.0]]):
            with self.subTest(value=value):
                self.assertIsNotNone(HoldPanel.queue_problem("Held", value))


class MapVariableTests(unittest.TestCase):
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    setUp = dashboard_checks.DashboardWorkflowTests.setUp
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def rebuild_dashboard(self, storage):
        self.close_dashboard()
        (self.directory / 'value_storage').write_text(json.dumps(storage))
        self.station = dashboard_checks.Station()
        self.dashboard = dashboard_checks.LabMainWindow(self.station)
        self.app.processEvents()

    def test_a_map_sweeps_n0_with_p0_held_where_the_dual_gate_sweep_puts_it(self):
        use_setup(self, variables=(N0, P0))
        self.rebuild_dashboard({"shared": {"exposure_time": 0.01, "settling_time": 0.0},
                                "scalar_map": {"x_param": "V1", "y_param": "position Y"}})
        window = self.dashboard.scalar_map_window
        self.dashboard.tab_widget.setCurrentIndex(4)
        self.assertEqual(window.x_param_cb.currentText(), "CH1")  # the old name of Keysight CH1
        self.assertEqual(window.driven_outputs(), ("smu:1",))
        window.x_param_cb.setCurrentIndex(window.x_param_cb.findText("n0"))
        window.y_param_cb.setCurrentIndex(window.y_param_cb.findText("B"))
        self.assertEqual(window.hold_panel.holds(), [("p0", 0.0)])
        self.assertEqual(window.driven_outputs(), ("smu:1", "smu:2"))
        window.hold_panel.rows[0].spin.setValue(0.05)
        for name, value in (("x_start_spin", 0.0), ("x_end_spin", 0.02), ("x_pts_spin", 2),
                            ("y_start_spin", 0.0), ("y_end_spin", 0.0), ("y_pts_spin", 1)):
            getattr(window, name).setValue(value)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=30)
        self.assertTrue(window.data_measured_mask.all())
        # The last point, n0 = 0.02 with p0 = 0.05: CH1 = (n0 + p0) / 1.4222, CH2 = (n0 - p0) / 2.5778,
        # as the Dual-Gate sweep puts them. (The map reads voltages only of outputs that are on.)
        setpoints = {"smu:1": self.station.smu.ch1.volt(), "smu:2": self.station.smu.ch2.volt()}
        self.assertAlmostEqual(setpoints["smu:1"], 0.07 / 1.4222, places=6)
        self.assertAlmostEqual(setpoints["smu:2"], -0.03 / 2.5778, places=6)
        self.assertAlmostEqual(float(N0.value(setpoints)), 0.02, places=6)
        self.assertAlmostEqual(float(P0.value(setpoints)), 0.05, places=6)
        window.save_storage()
        stored = json.loads((self.directory / "value_storage").read_text())["scalar_map"]
        self.assertEqual((stored["x_param"], stored["y_param"], stored["held"]), ("n0", "B", [["p0", 0.05]]))
        self.errors.assert_not_called()

    def test_a_map_drives_n0_on_the_dacs_when_the_variables_use_them(self):
        dac_n0 = sv.Variable.define("n0", {"dac:0": 0.7111, "dac:1": 1.2889})
        dac_p0 = sv.Variable.define("p0", {"dac:0": 0.7111, "dac:1": -1.2889})
        use_setup(self, variables=(dac_n0, dac_p0))
        self.rebuild_dashboard({"shared": {"exposure_time": 0.01, "settling_time": 0.0}})
        window = self.dashboard.scalar_map_window
        self.dashboard.tab_widget.setCurrentIndex(4)
        window.x_param_cb.setCurrentIndex(window.x_param_cb.findText("n0"))
        window.y_param_cb.setCurrentIndex(window.y_param_cb.findText("B"))
        window.hold_panel.rows[0].spin.setValue(0.05)
        self.assertEqual(window.driven_outputs(), ("dac:0", "dac:1"))
        for name, value in (("x_start_spin", 0.0), ("x_end_spin", 0.02), ("x_pts_spin", 2),
                            ("y_start_spin", 0.0), ("y_end_spin", 0.0), ("y_pts_spin", 1)):
            getattr(window, name).setValue(value)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=30)
        self.assertTrue(window.data_measured_mask.all())
        dacs = {"dac:0": self.station.dac.dac0.voltage(), "dac:1": self.station.dac.dac1.voltage()}
        self.assertAlmostEqual(float(dac_n0.value(dacs)), 0.02, places=6)
        self.assertAlmostEqual(float(dac_p0.value(dacs)), 0.05, places=6)
        self.assertEqual((self.station.smu.ch1.volt(), self.station.smu.ch2.volt()), (0.0, 0.0))
        # A DAC gate reads its setpoint and no current.
        np.testing.assert_allclose(window.data_measured_v1[0, -1], dacs["dac:0"], atol=1e-9)
        self.assertTrue(np.isnan(window.data_current_ch1).all())
        files = sorted(self.directory.rglob("*scalar_map*.h5"))
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            self.assertEqual((data.attrs["gate_output_ch1"], data.attrs["gate_output_ch2"]), ("dac:0", "dac:1"))
        self.errors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
