"""B, the magnet's field, as an axis of the Dual-Gate Sweep (since 9 Dec 2026, when it took over
from the B/V Sweep tab): the plan, the estimate, the filename, and simulated runs.

Everything uses the simulated Oxford magnet, rotators and Keysight; no hardware is opened.
"""
import json
import math
import unittest
from unittest.mock import MagicMock, patch

import h5py
import numpy as np

import measurements.Dual_gate_sweep_gui as dgs  # first: it installs the scientific spin boxes
from PyQt6 import QtTest
import measurement_setup as ms
import sweep_timing as st
from gate_sweep_plan import plan_sweep
from limits_helpers import use_setup, wide_limits
from measurement_filenames import dgs_filename
from test_field_axis import FAST_MAGNET, fast_ramps

try:
    import test_dashboard_workflow as dashboard_checks
except Exception:  # pragma: no cover - GUI dependencies missing
    dashboard_checks = None


def plan_params(**values):
    """n0 = CH1 + CH2 on axis 1 and B on axis 2, p0 = CH1 - CH2 held at 0.2 V."""
    params = dict(a=1.0, b=1.0, c=1.0, d=-1.0, c1_start=-0.4, c1_end=0.4, c1_pts=3,
                  c2_start=0.0, c2_end=0.02, c2_pts=3, sweep_mode="Hold C2, sweep C1", serpentine=True,
                  gate_outputs={1: "smu:1", 2: "smu:2"}, channel_limits=ms.limits(), fixed_setpoints={},
                  field_axis="c2", held_value=0.2, magnet=ms.MagnetSettings(1.0, 0.5))
    params.update(values)
    return params


class FieldPlanTests(unittest.TestCase):
    def setUp(self):
        use_setup(self, wide_limits())

    def test_the_gates_follow_the_other_axis_and_the_held_variable(self):
        plan = plan_sweep(plan_params())
        self.assertEqual(plan.field_axis, "c2")
        np.testing.assert_allclose(plan.field, np.tile([[0.0], [0.01], [0.02]], (1, 3)))
        # n0 = V1 + V2 along axis 1, p0 = V1 - V2 = 0.2 V: the same gates at every field.
        np.testing.assert_allclose(plan.v1 + plan.v2, np.tile([-0.4, 0.0, 0.4], (3, 1)))
        np.testing.assert_allclose(plan.v1 - plan.v2, 0.2)
        np.testing.assert_allclose(plan.v1, np.tile(plan.v1[:1], (3, 1)))
        # B held in the outer loop: one ramp a line; swept inside each line: at every point.
        self.assertEqual(plan.field_ramps(), 2)
        self.assertEqual(plan_sweep(plan_params(sweep_mode="Hold C1, sweep C2")).field_ramps(), 6)
        np.testing.assert_allclose(plan.fields(), [0, 0, 0, .01, .01, .01, .02, .02, .02])

    def test_fields_are_rounded_and_kept_within_the_setups_window(self):
        plan = plan_sweep(plan_params(field_axis="c1", c1_start=0.0, c1_end=0.00012345, c1_pts=2,
                                      c2_start=-0.1, c2_end=0.1))
        np.testing.assert_allclose(plan.field[0], [0.0, 0.0001])
        np.testing.assert_allclose(plan.v1 + plan.v2, 0.2)  # the held variable is axis 1's row now
        with self.assertRaisesRegex(ValueError, r"B would reach 1\.5 T, outside the magnet's ±1 T window"):
            plan_sweep(plan_params(c2_end=1.5))
        with self.assertRaisesRegex(ValueError, "c1 or c2"):
            plan_sweep(plan_params(field_axis="B"))
        self.assertIsNone(plan_sweep(plan_params(field_axis="")).field)

    def test_the_estimate_adds_each_field_ramp_and_its_settle(self):
        waits = st.field_waits([0.0, 0.0, 0.1, 0.1, 0.2], 0.0, 0.5 / 60, 5.0)
        np.testing.assert_allclose(waits, [0, 0, 12 + 2 + 5, 0, 12 + 2 + 5])
        # A field that cannot be read: no ramp counted to the first field.
        np.testing.assert_allclose(st.field_waits([0.3, 0.3], math.nan, 0.5 / 60, 5.0), [0, 0])
        common = dict(exposure=0.0, frames=1, settling=0.0, overhead=0.0)
        points = [(0.0, 0.0)] * 5
        plain = st.SweepEstimate(points, (0.0, 0.0), (1.0, 1.0), **common).total()
        with_field = st.SweepEstimate(points, (0.0, 0.0), (1.0, 1.0), extra=waits, **common).total()
        self.assertAlmostEqual(with_field - plain, 38.0)
        self.assertIn("ramp_b_s", st.PHASE_FIELDS)

    def test_the_filename_gives_b_in_tesla(self):
        name = dgs_filename(exposure=0.1, acquisitions=1, field=0.25,
                            axes=[("n0", np.array([0.0, 0.1])), ("B", np.array([-0.5, 0.5]), "T")])
        self.assertEqual(name, "DGS_RC_0p25T_0p1s_1a_1090nm_n0_0-0p1V_B_m0p5-0p5T_2x2_.h5")

    def test_faraday_angles_turn_with_the_field_within_the_rotators_range(self):
        self.assertAlmostEqual(dgs.faraday_angle(10.0, 30.0, 0.5), 25.0)
        self.assertAlmostEqual(dgs.faraday_angle(170.0, 20.0, 1.0), -170.0)
        self.assertAlmostEqual(dgs.faraday_angle(-170.0, 20.0, -1.0), 170.0)
        self.assertAlmostEqual(dgs.faraday_angle(-90.0, 0.0, 3.0), -90.0)


def choose_field(window, axis):
    """Ramp the field (Magnetic field group): "" (No), "c1" or "c2", as the user picks it."""
    combo = window.field_choice_combo
    combo.setCurrentIndex(combo.findData(axis))
    combo.activated.emit(combo.currentIndex())


@unittest.skipIf(dashboard_checks is None, "Qt dashboard dependencies are unavailable")
class DualGateFieldAxisTests(unittest.TestCase):
    if dashboard_checks is not None:
        setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
        close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
        wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def setUp(self):
        fast_ramps(self)
        use_setup(self, wide_limits(), magnet=FAST_MAGNET)
        dashboard_checks.DashboardWorkflowTests.setUp(self)

    def dual_gate(self, axis="c2", field=(0.0, 0.02, 3), gate=(0.0, 0.01, 2), **values):
        """The Dual-Gate tab with B as axis 2 (or 1), the other axis CH1 or CH2."""
        self.dashboard.tab_widget.setCurrentIndex(1)
        window = self.dashboard.dual_window
        choose_field(window, axis)
        other = "c1" if axis == "c2" else "c2"
        for prefix, (start, end, points) in ((axis, field), (other, gate)):
            getattr(window, f"{prefix}_start").setValue(start)
            getattr(window, f"{prefix}_end").setValue(end)
            getattr(window, f"{prefix}_pts").setValue(points)
        window.exposure_box.setValue(0.01)
        window.settling_box.setValue(0.0)
        window.field_settle_spin.setValue(values.pop("field_settle", 0.0))
        for key, value in values.items():
            widget = getattr(window, key)
            (widget.setChecked if hasattr(widget, "setChecked") else widget.setValue)(value)
        window.on_sweep_range_changed()
        return window

    def run_to_end(self, window, timeout=60):
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout)
        self.app.processEvents()

    def files(self):
        return sorted(self.directory.rglob("*gate_sweep*.h5"))

    def test_b_as_axis_2_steps_the_field_with_the_gates_held_and_records_it(self):
        window = self.dual_gate()
        self.assertEqual(window.axis_names(), ("CH1", "B"))
        self.assertEqual(window.hold_combo.name(), "CH2")  # the other Keysight channel, held at 0 V
        self.assertEqual((window.c2_start.suffix(), window.c1_start.suffix()), (" T", ""))
        self.assertEqual(window.ctrl_c2_box.title(), "B, the magnetic field (T)")
        self.assertEqual(window.c2_step_lbl.text(), "0.01000 T")
        self.assertEqual(window.v2_formula_label.text(), "CH2 (held) =")
        self.assertEqual(window.gatemap_win.getAxis("left").labelText, "B")
        self.assertTrue(window.begin_btn.isEnabled(), window.det_label.text())
        self.assertIn("B: +0.0000 to +0.0200 T, 2 field ramps after the first", window.det_label.text())
        self.run_to_end(window)
        self.assertTrue(np.all(window.data_measured_mask))
        magnet = self.station.magnet
        self.assertAlmostEqual(magnet.output_field(), 0.02, places=9)  # it holds at the last field
        self.assertEqual(magnet.activity(), "hold")
        self.assertEqual(self.station.smu.ch2.volt(), 0.0)
        self.assertTrue(window.lbl_target_vc2.text().startswith("CH2 = 0.0000 V"), window.lbl_target_vc2.text())
        self.assertEqual(window.default_sweep_filename(), "DGS_RC_0T_0p01s_1a_1090nm_CH1_0-0p01V_B_0-0p02T_2x3_.h5")
        files = self.files()
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            target = np.tile([[0.0], [0.01], [0.02]], (1, 2))
            np.testing.assert_allclose(data["target_field"][()], target)
            np.testing.assert_allclose(data["measured_b"][()], target, atol=1e-9)
            np.testing.assert_allclose(data["v2_grid"][()], 0.0)
            np.testing.assert_allclose(data["v1_grid"][()], np.tile([0.0, 0.01], (3, 1)))
            self.assertEqual((data.attrs["c1_name"], data.attrs["c2_name"]), ("CH1", "B"))
            self.assertEqual((data.attrs["field_axis"], data.attrs["c1_unit"], data.attrs["c2_unit"]), ("c2", "V", "T"))
            self.assertEqual((data.attrs["hold_name"], float(data.attrs["hold_value_V"])), ("CH2", 0.0))
            self.assertEqual((float(data.attrs["field_ramp_rate_T_per_min"]), float(data.attrs["field_window_T"])),
                             (1.05, 1.0))
            self.assertEqual(json.loads(data.attrs["magnet_settings_json"]),
                             {"max_field_T": 1.0, "ramp_rate_T_per_min": 1.05})
            self.assertFalse(bool(data.attrs["field_to_zero"]))
            self.assertTrue(np.all(data["timing"]["ramp_b_s"][()] >= 0.0))
            self.assertGreater(float(np.nansum(data["timing"]["ramp_b_s"][()])), 0.5)
        storage = json.loads((self.directory / "value_storage").read_text())
        self.assertEqual((storage["dual_gate"]["c1_name"], storage["dual_gate"]["c2_name"]), ("CH1", "B"))
        self.assertEqual(storage["dual_gate"]["hold_name"], "CH2")
        self.assertEqual(storage["dual_gate"]["axis_ranges"]["c2:T"], [0.0, 0.02])
        # The maps read the matrix's variables: the held one in B's place, never B.
        self.assertEqual((storage["shared"]["c1_name"], storage["shared"]["c2_name"]), ("CH1", "CH2"))
        self.errors.assert_not_called()

    def test_choosing_b_and_back_restores_each_axis_and_its_range_in_its_unit(self):
        self.dashboard.tab_widget.setCurrentIndex(1)
        window = self.dashboard.dual_window
        window.c2_start.setValue(-0.003)
        window.c2_end.setValue(0.004)
        choose_field(window, "c2")
        self.assertEqual(window.axis_names(), ("CH1", "B"))
        self.assertEqual((window.c2_start.value(), window.c2_end.value()), (0.0, 0.0))  # never volts as tesla
        self.assertEqual(window.sweep_mode_combo.currentText(), "Hold C2, sweep C1")  # one ramp a line
        window.c2_start.setValue(0.1)
        window.c2_end.setValue(0.2)
        choose_field(window, "")
        self.assertEqual(window.axis_names(), ("CH1", "CH2"))
        self.assertEqual((window.c2_start.value(), window.c2_end.value()), (-0.003, 0.004))
        self.assertEqual(window.c2_start.suffix(), "")
        self.assertFalse(window.field_settle_spin.isEnabled())  # greyed, not hidden
        self.assertTrue(window.field_settle_spin.isVisibleTo(self.dashboard))
        choose_field(window, "c2")
        self.assertEqual((window.c2_start.value(), window.c2_end.value()), (0.1, 0.2))
        # B moves to axis 1: axis 2 gets its gate axis back, and the held variable fits axis 1's place.
        choose_field(window, "c1")
        self.assertEqual(window.axis_names(), ("B", "CH2"))
        self.assertEqual(window.hold_combo.name(), "CH1")
        self.assertEqual(window.sweep_mode_combo.currentText(), "Hold C1, sweep C2")
        # B in the inner loop, as chosen: a ramp at every point, and the preview says so.
        window.sweep_mode_combo.setCurrentText("Hold C2, sweep C1")
        self.assertIn("(fewer with Sweep Mode 'Hold C1, sweep C2')", window.det_label.text())
        # Choosing B in an axis list is the same as the group's choice.
        window.c2_axis_combo.set_name("B")
        window.on_axis_variable_changed()
        self.assertEqual(window.field_choice_combo.currentData(), "c1")
        self.assertIn("Only one axis can be the field B.", window.det_label.text())
        self.assertFalse(window.begin_btn.isEnabled())
        self.errors.assert_not_called()

    def test_begin_refuses_a_field_beyond_the_window_and_needs_the_magnet(self):
        window = self.dual_gate(field=(0.0, 1.5, 2))
        self.assertIn("outside the magnet's ±1 T window", window.det_label.text())
        self.assertFalse(window.begin_btn.isEnabled())
        with patch.object(type(self.station.magnet), "goto_set") as goto:
            window.begin_sweep()
            self.app.processEvents()
        goto.assert_not_called()
        self.assertFalse(window.is_running)
        self.assertIn("outside the magnet's ±1 T window", str(self.errors.call_args))
        window.c2_end.setValue(0.02)
        with patch.dict(self.station.components):
            del self.station.components["magnet"]
            window.begin_sweep()
            self.app.processEvents()
        self.assertFalse(window.is_running)
        self.assertIn("the Oxford magnet is not initialized", str(self.errors.call_args))
        ramping = MagicMock()
        ramping.isRunning.return_value = True
        with patch.object(self.dashboard.position_tab, "magnet_worker", ramping, create=True):
            window.begin_sweep()
            self.app.processEvents()
        self.assertFalse(window.is_running)
        self.assertIn("The Dashboard tab is ramping the magnet", str(self.errors.call_args))
        self.assertEqual(self.errors.call_count, 3)
        self.assertEqual(self.station.magnet.output_field(), 0.0)

    def test_stop_during_a_field_ramp_holds_the_field_and_keeps_the_first_line(self):
        window = self.dual_gate(field=(0.0, 0.04, 2))  # one ramp of 40 mT: 2.3 s at 1.05 T/min
        window.begin_sweep()
        self.wait_for(lambda: "Ramping the field to +0.0400 T" in window.status_lbl.text(), timeout=20)
        window.reset_sweep()
        self.app.processEvents()
        magnet = self.station.magnet
        self.assertEqual(magnet.activity(), "hold")
        self.assertTrue(0.0 < magnet.output_field() < 0.04, magnet.output_field())
        self.assertEqual(int(window.data_measured_mask.sum()), 2)  # the line at 0 T
        files = self.files()
        self.assertEqual(len(files), 1)
        self.assertIn("_interrupted", files[0].name)
        with h5py.File(files[0]) as data:
            np.testing.assert_allclose(data["measured_b"][()][0], 0.0, atol=1e-9)
            self.assertTrue(np.all(np.isnan(data["measured_b"][()][1])))
        self.errors.assert_not_called()

    def interrupt_a_field_ramp(self):
        """Begin a sweep with one 40 mT ramp (2.3 s) and press Interrupt halfway; returns the tab
        and the field the magnet holds at."""
        window = self.dual_gate(field=(0.0, 0.04, 2))
        window.begin_sweep()
        magnet = self.station.magnet
        self.wait_for(lambda: magnet.output_field() > 0.002, timeout=20)
        window.pause_btn.click()  # Interrupt
        self.wait_for(lambda: "the field holds at" in window.status_lbl.text())
        held = magnet.output_field()
        self.assertLess(held, 0.038, "Interrupt came after the ramp had ended")
        self.assertFalse(magnet.is_sweeping())
        QtTest.QTest.qWait(300)
        self.assertEqual(magnet.output_field(), held)  # it holds while interrupted
        self.assertEqual(int(window.data_measured_mask.sum()), 2)  # the line at 0 T
        return window, held

    def test_resume_ramps_on_to_the_field_before_the_next_point(self):
        """As in the B/V tab until 3 Dec 2026, Resume must not end the ramp where Interrupt held
        it: the next line would be measured there and recorded at the target."""
        window, held = self.interrupt_a_field_ramp()
        window.pause_btn.click()  # Resume
        self.wait_for(lambda: not window.is_running, timeout=20)
        self.assertTrue(np.all(window.data_measured_mask))
        np.testing.assert_allclose(window.data_measured_b[1], 0.04, atol=1e-6,
                                   err_msg=f"Interrupt held the field at {held} T")
        self.assertAlmostEqual(self.station.magnet.output_field(), 0.04, places=9)
        self.errors.assert_not_called()

    def test_stop_during_an_interrupted_field_ramp_holds_the_field_and_keeps_the_data(self):
        window, held = self.interrupt_a_field_ramp()
        window.reset_btn.click()  # Stop
        self.wait_for(lambda: not window.is_running, timeout=10)
        magnet = self.station.magnet
        self.assertEqual(magnet.output_field(), held)  # it did not ramp on
        self.assertFalse(magnet.is_sweeping())
        self.assertEqual(window.data_measured_mask.tolist(), [[True, True], [False, False]])
        files = self.files()
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            self.assertEqual(data["measured_mask"][()].tolist(), [[True, True], [False, False]])
        self.errors.assert_not_called()

    def test_faraday_compensation_turns_the_rotators_and_the_end_ramps_to_zero(self):
        self.station.rotator1.angle(10.0)
        self.station.rotator2.angle(-20.0)
        window = self.dual_gate(field=(0.0, 0.02, 2), gate=(0.0, 0.0, 1), faraday_check=True,
                                faraday_rot_spin=30.0)
        turns = []
        original = dgs.SweepWorker.compensate_faraday

        def record(worker, field):
            original(worker, field)
            turns.append((field, self.station.rotator1.angle(), self.station.rotator2.angle()))

        with patch.object(dgs.SweepWorker, "compensate_faraday", record):
            self.run_to_end(window)
        self.assertTrue(np.all(window.data_measured_mask))
        # The first ramp of a run (to 0 T, where the magnet was) and the one to 20 mT: 30 deg/T x 0.02 T.
        np.testing.assert_allclose(turns, [(0.0, 10.0, -20.0), (0.02, 10.6, -19.4)], atol=1e-9)
        # The next run starts at 20 mT with the rotators turned for it: no rotation is added twice,
        # and its end at 0 T takes them back to where the first run started.
        window.field_zero_check.setChecked(True)
        turns.clear()
        with patch.object(dgs.SweepWorker, "compensate_faraday", record):
            self.run_to_end(window)
        self.assertAlmostEqual(self.station.magnet.output_field(), 0.0, places=9)
        np.testing.assert_allclose(turns, [(0.0, 10.0, -20.0), (0.02, 10.6, -19.4), (0.0, 10.0, -20.0)], atol=1e-9)
        self.errors.assert_not_called()

    def test_settings_come_back_after_a_reload_and_position_dgs_holds_instead_of_b(self):
        window = self.dual_gate(field_settle=2.5, field_zero_check=True)
        window.hold_value_spin.setValue(0.003)
        window.save_storage()
        window.reload_gui_from_storage()
        self.assertEqual(window.axis_names(), ("CH1", "B"))
        self.assertEqual((window.c2_start.value(), window.c2_end.value()), (0.0, 0.02))
        self.assertEqual((window.hold_combo.name(), window.hold_value_spin.value()), ("CH2", 0.003))
        self.assertEqual(window.field_settle_spin.value(), 2.5)
        self.assertTrue(window.field_zero_check.isChecked())
        self.assertEqual(window.field_choice_combo.currentData(), "c2")
        # Position DGS shares these settings, but has no B: CH2 held, over its last range in volts.
        position = self.dashboard.position_dgs_window
        self.assertTrue(window.field_box.isVisibleTo(self.dashboard))
        self.assertFalse(position.field_box.isVisibleTo(self.dashboard))
        self.assertNotIn("B", position.c2_axis_combo.choices())
        position.load_storage()
        settings = position.stored_settings
        self.assertEqual((settings["c1_name"], settings["c2_name"]), ("CH1", "CH2"))
        # The range axis 2 had in volts before it became B (the defaults here).
        self.assertEqual((settings["c2_start"], settings["c2_end"]), (-0.005, 0.005))
        self.errors.assert_not_called()

    def test_the_queue_runs_a_b_sweep_and_takes_entries_from_before(self):
        from PyQt6 import QtWidgets
        from measurements import dgs_queue
        self.enterContext(patch.object(QtWidgets.QMessageBox, "question",
                                       return_value=QtWidgets.QMessageBox.StandardButton.Yes))
        warnings = self.enterContext(patch.object(QtWidgets.QMessageBox, "warning"))
        window = self.dual_gate(field_zero_check=True)
        adapter = self.dashboard.queue_adapters["dual_gate"]
        settings = adapter.capture()
        self.assertEqual({key: settings[key] for key in dgs_queue.FIELD_SETTINGS},
                         {"hold_name": "CH2", "hold_value": 0.0, "field_settle": 0.0, "field_to_zero": True,
                          "faraday_comp": False, "faraday_rot": 0.0})
        self.assertEqual(adapter.summary(settings),
                         "CH1 0 to 0.01 V (2) × B 0 to 0.02 T (3) · hold B, serpentine · CH2 at 0 V, 0 s field "
                         "settle · 0.01 s exposure, 0 s settling · then 0 T")
        self.assertEqual(adapter.problems(settings), [])
        quick, _end = adapter.estimate({**settings, "field_settle": 0.0}, (0.0, 0.0))
        slow, _end = adapter.estimate({**settings, "field_settle": 10.0}, (0.0, 0.0))
        self.assertAlmostEqual(slow - quick, 2 * 10.0)  # B held a line at a time: two ramps, each settles
        self.assertIn("outside the magnet's ±1 T window", " ".join(adapter.problems({**settings, "c2_end": 1.5})))
        self.assertIn("This tab has no field axis", " ".join(dgs_queue.entry_problems(
            settings, gate_outputs=window.gate_outputs, field_axis_allowed=False)))
        # An entry saved before B could be an axis has no field settings: it stands for none.
        older = {key: value for key, value in settings.items() if key not in dgs_queue.FIELD_SETTINGS}
        older.update(c2_name="CH2", c2_start=-0.01, c2_end=0.0)
        self.assertEqual(adapter.problems(older), [])
        self.assertEqual(adapter.summary(older), "CH1 0 to 0.01 V (2) × CH2 -0.01 to 0 V (3) · hold CH2, "
                                                 "serpentine · 0.01 s exposure, 0 s settling")
        self.assertIsNotNone(adapter.estimate(older, (0.0, 0.0))[0])
        self.dashboard.queue_add_buttons["dual_gate"].click()
        self.assertEqual(len(self.dashboard.queue_panel.entries), 1, warnings.call_args)
        self.assertTrue(self.dashboard.queue_panel.run_queue(), self.errors.call_args)
        self.wait_for(lambda: not self.dashboard.queue_panel.runner.running(), timeout=60)
        record = json.loads(self.dashboard.queue_panel.runner.record.path.read_text(encoding="utf-8"))
        self.assertEqual(record["entries"][0]["result"]["status"], "done", record["run"]["message"])
        self.assertAlmostEqual(self.station.magnet.output_field(), 0.0, places=9)  # then 0 T
        self.assertEqual(self.station.magnet.activity(), "hold")
        warnings.assert_not_called()
        self.errors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
