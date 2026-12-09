"""The measurement queue with every measurement tab, on the dashboard with simulated devices only."""
import contextlib
import importlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import h5py
from PyQt6 import QtTest, QtWidgets
from qcodes.station import Station

import measurement_queue as mq
from lab_gui import CAPACITANCE_TAB, TRANSPORT_TAB, LabMainWindow
from limits_helpers import use_setup, wide_limits
from measurements.position_tab import PositionTab
from window_helpers import close_window, dispose


class QueueTabsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        self.directory = Path(self.context.enter_context(tempfile.TemporaryDirectory()))
        (self.directory / "value_storage").write_text(json.dumps({
            "shared": {"exposure_time": 0.01, "settling_time": 0.0},
            "single_spectra": {"num_spectra": 1},
        }))
        for name in ("single_spectra_gui", "Dual_gate_sweep_gui",
                     "photoluminescence_map_gui", "scalar_map_gui", "polarization_control_gui", "position_dgs_gui",
                     "gate_map_gui", "capacitance_gui", "transport_gui"):
            module = importlib.import_module("measurements." + name)
            self.context.enter_context(patch.object(module, "parent_dir", str(self.directory)))
        self.context.enter_context(patch.object(PositionTab, "save_storage"))
        self.context.enter_context(patch("scanner_safety.wait_for_motion",
                                         side_effect=lambda seconds, keep_running: keep_running()))
        self.context.enter_context(patch("pyvisa.ResourceManager",
                                         side_effect=AssertionError("Hardware access in simulation test")))
        self.context.enter_context(patch("socket.create_connection",
                                         side_effect=AssertionError("Network access in queue test")))
        self.context.enter_context(patch("Pyro4.Proxy", side_effect=AssertionError("Remote access in simulation test")))
        self.context.enter_context(patch.dict(os.environ, {"G15_LEVELMETER_DIR": str(self.directory / "levelmeter"),
                                                           "G15_BRONKHORST_DIR": str(self.directory / "bronkhorst")}))
        self.errors = self.context.enter_context(patch.object(QtWidgets.QMessageBox, "critical"))
        self.infos = self.context.enter_context(patch.object(QtWidgets.QMessageBox, "information"))
        self.warnings = self.context.enter_context(patch.object(QtWidgets.QMessageBox, "warning"))
        self.questions = self.context.enter_context(patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Yes))
        use_setup(self, wide_limits())
        self.station = Station()
        self.dashboard = LabMainWindow(self.station)
        self.addCleanup(self.close_dashboard)
        self.app.processEvents()

    def close_dashboard(self):
        close_window(self.dashboard)
        for component in list(self.station.components.values()):
            component.close()
        dispose(self.dashboard)

    def wait_for(self, predicate, timeout=60):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(predicate())

    @property
    def panel(self):
        return self.dashboard.queue_panel

    def add(self, key):
        count = len(self.panel.entries)
        self.dashboard.queue_add_buttons[key].click()
        self.assertEqual(len(self.panel.entries), count + 1, (key, self.warnings.call_args))
        return self.panel.entries[-1]

    # -- each tab set up for a short simulated run, then added ----------------------------
    def add_single_spectrum(self):
        window = self.dashboard.single_window
        self.dashboard.tab_widget.setCurrentIndex(0)
        window.exposure_box.setValue(0.01)
        window.num_spectra_box.setValue(1)
        return self.add("single_spectra")

    def dual_gate_with_field(self, field_end=0.0):
        """The Dual-Gate Sweep with B as axis 2 (the B/V Sweep's sweeps until 9 Dec 2026): CH1 at
        two points, CH2 held, B from 0 T to ``field_end`` at one point (or two)."""
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        combo = window.field_choice_combo
        combo.setCurrentIndex(combo.findData("c2"))
        combo.activated.emit(combo.currentIndex())
        for axis, (start, end, points) in (("c1", (0.0, 0.01, 2)), ("c2", (0.0, field_end, 1 if not field_end else 2))):
            getattr(window, f"{axis}_start").setValue(start)
            getattr(window, f"{axis}_end").setValue(end)
            getattr(window, f"{axis}_pts").setValue(points)
        for name, value in (("settling_box", 0.0), ("exposure_box", 0.01), ("field_settle_spin", 0.0)):
            getattr(window, name).setValue(value)
        window.on_sweep_range_changed()
        return window

    def add_field_sweep(self):
        self.dual_gate_with_field()
        return self.add("dual_gate")

    def add_map(self, key, window, index):
        self.dashboard.tab_widget.setCurrentIndex(index)
        window.x_param_cb.setCurrentText("CH1")
        window.y_param_cb.setCurrentText("CH2")
        for name, value in (("x_start_spin", 0.0), ("x_end_spin", 0.01), ("x_pts_spin", 2),
                            ("y_start_spin", 0.0), ("y_end_spin", 0.0), ("y_pts_spin", 1)):
            getattr(window, name).setValue(value)
        return self.add(key)

    def add_gate_map(self, key, window, index):
        self.dashboard.tab_widget.setCurrentIndex(index)
        for name, value in (("x_points_spin", 2), ("y_points_spin", 1), ("point_settle_spin", 0.0),
                            ("line_settle_spin", 0.0)):
            getattr(window, name).setValue(value)
        window.refresh_preview()
        return self.add(key)

    def add_position_scan(self):
        window = self.dashboard.position_dgs_window
        self.dashboard.tab_widget.setCurrentIndex(7)
        for axis in (1, 2):
            getattr(window, f"c{axis}_start").setValue(0.0)
            getattr(window, f"c{axis}_pts").setValue(1)
        for axis in ("x", "y"):
            window.scan_inputs[axis + "_size"].setValue(0.0)
        window.scan_inputs["settle"].setValue(0.0)
        window.exposure_box.setValue(0.01)
        window.settling_box.setValue(0.0)
        return self.add("position_dgs")

    # -- tests -----------------------------------------------------------------------------
    def test_one_queue_runs_an_entry_of_every_tab_in_turn_each_on_its_own_tab(self):
        entries = [self.add_single_spectrum(), self.add_field_sweep(),
                   self.add_map("scalar_map", self.dashboard.scalar_map_window, 4),
                   self.add_map("vector_map", self.dashboard.pl_map_window, 3),
                   self.add_gate_map("capacitance", self.dashboard.capacitance_window, CAPACITANCE_TAB),
                   self.add_gate_map("transport", self.dashboard.transport_window, TRANSPORT_TAB),
                   self.add_position_scan()]
        self.assertEqual([entry.tab for entry in entries],
                         ["single_spectra", "dual_gate", "scalar_map", "vector_map", "capacitance", "transport",
                          "position_dgs"])
        self.assertEqual([self.panel.table.item(row, 1).text() for row in range(len(entries))],
                         ["Single Spectra", "Dual-Gate Sweep", "Scalar Map", "Vector Map", "Capacitance", "Transport",
                          "Position DGS"])
        self.assertTrue(self.panel.run_queue(), self.errors.call_args)
        question = self.questions.call_args.args[2]
        self.assertIn("Run 7 entries (1, 2, 3, 4, 5, 6, 7) on the Single Spectra, Dual-Gate Sweep, Scalar Map, "
                      "Vector Map, Capacitance, Transport and Position DGS tabs", question)
        tabs_seen = set()

        def finished():
            tabs_seen.add(self.dashboard.tab_widget.currentIndex())
            return not self.panel.runner.running()
        self.wait_for(finished, timeout=180)
        QtTest.QTest.qWait(50)
        record = json.loads(self.panel.runner.record.path.read_text(encoding="utf-8"))
        self.assertEqual(record["run"]["outcome"], "finished", record["run"]["message"])
        self.assertEqual([entry["result"]["status"] for entry in record["entries"]], ["done"] * 7)
        self.assertTrue({0, 1, 3, 4, 7, CAPACITANCE_TAB, TRANSPORT_TAB} <= tabs_seen | {7})
        self.assertEqual(self.dashboard.tab_widget.currentIndex(), 7)  # the last entry's tab
        self.errors.assert_not_called()  # no dialog waited during the runs
        for number, entry in enumerate(record["entries"], 1):
            result = entry["result"]
            files = [result.get(key) for key in ("copy", "file") if result.get(key)]
            self.assertTrue(files, (entry["tab"], result))
            for path in files:
                self.assertTrue(Path(path).is_file(), path)
            with h5py.File(files[0], "r") as f:
                self.assertEqual(int(f.attrs["queue_entry"]), number, entry["tab"])
                self.assertEqual(f.attrs["queue_record"], str(self.panel.runner.record.path))
        # The copies have the names the tabs' Save proposes, in the dated folder.
        copies = {entry["tab"]: Path(entry["result"]["copy"]).name for entry in record["entries"]
                  if entry["result"].get("copy")}
        # B at one point: like a one-point gate axis, not in the name; the field is its "0T".
        self.assertRegex(copies["dual_gate"], r"^\d{4}_\d\d_\d\d_DGS_RC_0T_0p01s_1a_1090nm_CH1_0-0p01V_2x1_\d{6}\.h5$")
        self.assertRegex(copies["single_spectra"], r"^\d{4}_\d\d_\d\d_spectra_\d{6}\.h5$")
        self.assertRegex(copies["capacitance"], r"^\d{4}_\d\d_\d\d_.*\.h5$")
        self.assertIn("PSDGS_", copies["position_dgs"])

    def test_an_entry_its_tab_would_refuse_is_not_added(self):
        # B beyond the Measurement setup's window (±1 T by default).
        self.dual_gate_with_field(field_end=1.5)
        self.dashboard.queue_add_buttons["dual_gate"].click()
        self.assertEqual(self.panel.entries, [])
        self.assertIn("outside the magnet's ±1 T window", self.warnings.call_args.args[2])
        # A Capacitance entry is made with the tab's wiring and must run with it.
        entry = self.add_gate_map("capacitance", self.dashboard.capacitance_window, CAPACITANCE_TAB)
        combo = self.dashboard.capacitance_window.wiring_combos["sample"]
        combo.setCurrentIndex(combo.findData("dac:2"))
        problems = self.panel.check(entry)
        self.assertTrue(any(problem.startswith("The entry was made with the") and "sample on uVoltDAQ DAC1" in problem
                            and "sample on uVoltDAQ DAC2" in problem for problem in problems), problems)

    def test_a_single_spectrum_entry_leaves_the_tabs_acquisition_settings_as_they_were(self):
        window = self.dashboard.single_window
        self.add_single_spectrum()
        window.num_spectra_box.setValue(3)  # what the sweeps after it would take per point
        window.exposure_box.setValue(0.02)
        # A camera status poll taken before these edits would put the old values back in the
        # fields (and value_storage); start once a poll taken after them has arrived.
        self.wait_for(lambda: window.spectrometer_status.get("num_frames") == 3
                      and window.num_spectra_box.value() == 3 and window.exposure_box.value() == 0.02, timeout=10)
        self.assertTrue(self.panel.run_queue())
        self.wait_for(lambda: not self.panel.runner.running())
        QtTest.QTest.qWait(50)
        record = json.loads(self.panel.runner.record.path.read_text(encoding="utf-8"))
        self.assertEqual(record["entries"][0]["result"]["status"], "done", record["run"]["message"])
        storage = json.loads((self.directory / "value_storage").read_text())
        self.assertEqual(storage["single_spectra"]["num_spectra"], 3)
        # The camera has the tab's exposure and frames again. The fields follow the camera's status
        # poll, so a poll from during the run may show the entry's values there until the next one.
        self.assertEqual(self.station.camera.exposure_time(), 0.02)
        self.assertEqual(self.station.camera.num_frames(), 3)
        self.wait_for(lambda: window.exposure_box.value() == 0.02, timeout=10)
        self.wait_for(lambda: window.num_spectra_box.value() == 3, timeout=10)

    def test_a_b_v_sweep_entry_of_an_older_queue_file_says_what_replaced_it(self):
        path = self.directory / "before_9_dec.json"
        path.write_text(json.dumps({"format": mq.QUEUE_FORMAT, "version": mq.QUEUE_VERSION, "entries": [
            {"tab": "bv_sweep", "settings": {"sweep_variable": "CH1", "b_start": 0.0, "b_end": 0.5}}]}))
        loaded, _options = mq.load_queue_file(path)
        self.panel.entries[:] = loaded
        self.panel.entries_changed()
        problems = self.panel.check(loaded[0])
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("B/V Sweep entries no longer run: since 9 Dec 2026 the Dual-Gate "
                                               "Sweep sweeps the field"), problems)
        self.assertEqual(self.panel.table.item(0, 1).text(), "B/V Sweep")
        self.assertFalse(self.panel.run_queue(confirm=False))
        self.assertIn("Entry 1: B/V Sweep entries no longer run", self.errors.call_args.args[2])
        self.assertFalse(self.panel.runner.running())

    def test_a_queue_with_several_tabs_survives_its_file(self):
        self.add_field_sweep()
        self.add_gate_map("transport", self.dashboard.transport_window, TRANSPORT_TAB)
        path = self.directory / "mixed.json"
        self.panel.save_queue_file(path)
        loaded, _options = mq.load_queue_file(path)
        self.assertEqual([(entry.tab, entry.settings) for entry in loaded],
                         [(entry.tab, entry.settings) for entry in self.panel.entries])
        for entry in loaded:
            self.assertEqual(self.panel.check(entry), [], entry.tab)


if __name__ == "__main__":
    unittest.main()
