"""The Measurement setup window, the Device Manager's prompt after a connection and the limits
line each tab shows."""
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtWidgets
from qcodes.station import Station

import channel_limits as cl
import measurement_setup as ms
from device_manager import DeviceManagerWindow
from limits_helpers import use_setup
from measurements import Dual_gate_sweep_gui
from measurements import setup_window as sw


def setUpModule():
    # These tests announce a changed setup. A Dual-Gate window that an earlier test left saves
    # its settings then: to a temporary folder, not to the code folder's value_storage.
    folder = unittest.enterModuleContext(tempfile.TemporaryDirectory())
    unittest.enterModuleContext(patch.object(Dual_gate_sweep_gui, "parent_dir", folder))


class SetupWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.code = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.setup = ms.MeasurementSetup("G15", "", cl.ChannelLimits({"smu:1": (-4, 4.7)}, {"smu:1": "top gate"},
                                                                     [("smu:1", "smu:2", 6)]))

    def dialog(self, **kwargs):
        dialog = sw.MeasurementSetupDialog(self.setup, code_dir=self.code, **kwargs)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_it_shows_the_setup_and_returns_what_was_entered(self):
        dialog = self.dialog(setpoints={"smu:1": 5.0, "smu:2": 0.1}, note="First start", focus="dac")
        self.assertEqual(dialog.build_setup(), self.setup)  # the default data folder is kept as ''
        self.assertFalse(dialog.note_label.isHidden())
        self.assertIn("#b91c1c", dialog.now_labels["smu:1"].styleSheet())  # +5 V is beyond +4.7 V
        self.assertEqual(dialog.now_labels["smu:2"].text(), "+0.100 V")
        self.assertEqual(dialog.now_labels["dac:0"].text(), "—")
        self.assertIn(str(self.code / "data"), dialog.folder_note.text())
        dialog.high_boxes["smu:2"].setValue(2.5)
        dialog.label_edits["smu:2"].setText("bottom gate")
        dialog.sample_edit.setText("  G15   B  ")
        folder = self.code / "elsewhere"
        dialog.folder_edit.setText(str(folder))
        self.assertIn("will be created", dialog.folder_note.text())
        dialog.add_difference_row()  # CH1 and CH2 again: a second limit for the same pair
        self.assertFalse(dialog.ok_button.isEnabled())
        self.assertIn("at most one difference limit", dialog.error_label.text())
        dialog.remove_difference_row(dialog.difference_rows[-1])
        self.assertTrue(dialog.ok_button.isEnabled())
        dialog.accept()
        result = dialog.result_setup
        self.assertEqual(result.sample_name, "G15 B")
        self.assertEqual(result.data_folder, str(folder))
        self.assertTrue(folder.is_dir())
        self.assertEqual(result.limits.window("smu:2"), (-1.0, 2.5))
        self.assertEqual(result.limits.label("smu:2"), "bottom gate")
        self.assertEqual([limit.text() for limit in result.limits.differences], ["|CH1 − CH2| ≤ 6 V"])

    def test_the_magnet_group_holds_the_field_window_and_ramp_rate(self):
        self.setup = replace(self.setup, magnet=ms.MagnetSettings(2.0, 0.25))
        dialog = self.dialog()
        self.assertEqual((dialog.max_field_box.value(), dialog.field_rate_box.value()), (2.0, 0.25))
        self.assertEqual(dialog.field_rate_note.text(), "= 4.17 mT/s; 1 T takes 4 min")
        self.assertEqual(dialog.build_setup(), self.setup)
        dialog.max_field_box.setValue(6.5)
        dialog.field_rate_box.setValue(2.0)  # beyond the magnet's own 1.05 T/min
        self.assertEqual(dialog.build_setup().magnet, ms.MagnetSettings(6.5, 1.05))
        self.assertEqual(dialog.field_rate_note.text(), "= 17.5 mT/s; 1 T takes 0.952 min")

    def test_a_relative_data_folder_is_refused(self):
        dialog = self.dialog()
        dialog.folder_edit.setText("data2")
        self.assertFalse(dialog.ok_button.isEnabled())
        self.assertIn("full path", dialog.error_label.text())
        dialog.accept()
        self.assertIsNone(dialog.result_setup)

    def test_a_tabs_limits_line_follows_the_setup(self):
        line = sw.LimitsLine(lambda: ("dac:0", "dac:1"))
        self.addCleanup(line.deleteLater)
        use_setup(self, {"dac:0": (-4, 4.7)}, differences=[("dac:0", "dac:1", 6)])
        sw.hub().changed.emit()
        self.assertIn("Limits: DAC0 -4 V to +4.7 V · DAC1 -1 V to +1 V · |DAC0 − DAC1| ≤ 6 V", line.label.text())
        guard = cl.install(ms.limits(), confirmed=("smu",))
        self.addCleanup(cl.uninstall)
        line.refresh()
        self.assertIn("The limits of the uVoltDAQ are not confirmed yet", line.label.text())
        guard.confirm("dac")
        line.refresh()
        self.assertNotIn("not confirmed", line.label.text())
        requested = MagicMock()
        sw.hub().edit_requested.connect(requested)
        self.addCleanup(sw.hub().edit_requested.disconnect, requested)
        line.button.click()
        requested.assert_called_once()

    def test_a_compact_summary_for_the_dashboard(self):
        limits = cl.ChannelLimits({"smu:1": (-4, 4.7), "dac:0": (0, 2)}, differences=[("smu:1", "smu:2", 6)])
        self.assertEqual(sw.compact_summary(limits, ("smu:1", "smu:2", "dac:0")),
                         "CH1 -4…+4.7 · CH2 ±1 · DAC0 0…+2 · |CH1−CH2| ≤ 6 V")


class DeviceConnectionPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.guard = cl.install(cl.ChannelLimits(), confirmed=cl.INSTRUMENTS)
        self.addCleanup(cl.uninstall)
        self.station = Station()
        self.manager = DeviceManagerWindow(self.station, lambda: None)
        self.addCleanup(self.manager.deleteLater)
        self.dashboard = MagicMock(setup_confirmed=True)
        self.manager.dashboard = self.dashboard

    def connect(self, name, simulated):
        self.station.components[name] = SimpleNamespace(simulated=simulated)
        self.manager.note_output_instrument(name)

    def test_a_physical_dac_that_connects_asks_for_its_limits_after_the_check(self):
        self.connect("dac", simulated=False)
        self.assertFalse(self.guard.is_confirmed("dac"))  # only toward 0 V until confirmed
        self.assertTrue(self.guard.is_confirmed("smu"))
        self.dashboard.edit_measurement_setup.assert_not_called()  # not during the device check
        self.manager.ask_for_limits()
        self.dashboard.edit_measurement_setup.assert_called_once()
        kwargs = self.dashboard.edit_measurement_setup.call_args.kwargs
        self.assertEqual(kwargs["focus"], "dac")
        self.assertIn("The uVoltDAQ just connected", kwargs["note"])
        self.manager.ask_for_limits()
        self.dashboard.edit_measurement_setup.assert_called_once()  # asked once

    def test_a_check_of_the_same_instrument_or_a_simulation_does_not_ask(self):
        self.connect("smu", simulated=True)
        self.manager.note_output_instrument("smu")  # the same object again: a check, not a connection
        self.manager.ask_for_limits()
        self.dashboard.edit_measurement_setup.assert_not_called()
        self.assertTrue(self.guard.is_confirmed("smu"))

    def test_before_the_dashboard_opened_the_first_open_asks_for_everything(self):
        self.dashboard.setup_confirmed = False
        self.connect("smu", simulated=False)
        self.manager.ask_for_limits()
        self.dashboard.edit_measurement_setup.assert_not_called()
        self.assertFalse(self.guard.is_confirmed("smu"))


if __name__ == "__main__":
    unittest.main()
