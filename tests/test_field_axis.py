"""B, the magnet's field, as an axis of Capacitance and Transport (since 2 Dec 2026): the
Measurement setup's field window and ramp rate, the sweep plan, the field ramps and the runs.

Everything uses the simulated Oxford magnet or fakes; no hardware is opened.
"""
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np

import magnet_field
import measurement_setup as ms
import sweep_variables as sv
from drivers.oxford_magnet import OxfordMagnet
from drivers.qpg_uvoltdaq import UVoltDacChannel
from electrode_outputs import MeasurementStopped, RunControl
from electrode_sweep import FIELD_RAMP_OVERHEAD_S, axis_unit, build_variable_plan, estimate_duration, plan_summary
from limits_helpers import use_setup, wide_limits
from magnet_field import FieldRamp, FieldRampError, field_target, read_field

VARIABLES = sv.Variables([sv.Variable.define("n0", {"dac:0": 1.0, "dac:1": 1.0}),
                          sv.Variable.define("p0", {"dac:0": 1.0, "dac:1": -1.0})])
WIRING = {"top": "dac:1", "bottom": "dac:0", "sample": "none"}
# The Capacitance tab's n0 and p0 over its default wiring (top DAC0, bottom DAC3, sample DAC1).
CAP_N0 = sv.Variable.define("n0", {"dac:0": 1, "dac:3": 1, "dac:1": -2})
CAP_P0 = sv.Variable.define("p0", {"dac:0": 1, "dac:3": -1})
FAST_MAGNET = ms.MagnetSettings(1.0, 1.05)  # the magnet's own top rate: 0.01 T in 0.57 s


def fast_ramps(test, stall=0.3, margin=None):
    """The simulated magnet answers at once: shorter waits than the real one needs."""
    values = {"START_WAIT_S": 0.05, "POLL_S": 0.02, "STALL_S": stall}
    if margin is not None:
        values["TIMEOUT_MARGIN_S"] = margin
    for name, value in values.items():
        test.enterContext(patch.object(magnet_field, name, value))


def field_plan(**values):
    settings = dict(variables=VARIABLES, wiring=WIRING, x_axis="B", y_axis="n0", held=[("p0", 0.2)],
                    x_start=0.0, x_end=0.02, x_points=3, y_start=-0.5, y_end=0.5, y_points=4, fast_axis="y")
    settings.update(values)
    return build_variable_plan(**settings)


class MagnetSettingsTests(unittest.TestCase):
    def test_defaults_validation_and_the_window_check(self):
        magnet = ms.MagnetSettings()
        self.assertEqual((magnet.max_field, magnet.ramp_rate), (1.0, 0.5))
        for max_field, rate in ((-0.1, 0.5), (15.1, 0.5), (math.nan, 0.5), ("1", 0.5), (True, 0.5),
                                (1.0, 0.0), (1.0, 1.1), (1.0, math.inf)):
            with self.subTest(max_field=max_field, rate=rate), self.assertRaises(ValueError):
                ms.MagnetSettings(max_field, rate)
        magnet.check([-1.0, 0.0, 1.0])
        with self.assertRaises(ValueError) as raised:
            magnet.check(np.array([[0.5, 1.5]]), context="Balance point")
        self.assertEqual(str(raised.exception), "Balance point: B would reach 1.5 T, outside the magnet's ±1 T "
                                                "window of the Measurement setup. Nothing was moved.")
        with self.assertRaises(ValueError):
            magnet.check([math.nan])

    def test_the_setup_saves_and_records_it_and_an_older_setup_gets_the_defaults(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(ms.reset)
        setup = ms.MeasurementSetup("G15", magnet=ms.MagnetSettings(3.0, 0.2))
        self.assertEqual(setup.to_dict()["version"], 4)
        self.assertEqual(ms.MeasurementSetup.from_dict(setup.to_dict()), setup)
        self.assertEqual(json.loads(setup.file_attributes()["magnet_settings_json"]),
                         {"max_field_T": 3.0, "ramp_rate_T_per_min": 0.2})
        ms.save_setup(setup, folder)
        self.assertEqual(ms.load_setup(folder), (setup, ""))
        # Saved before B could be an axis (version 3): the safe defaults, and the setup says so.
        data = setup.to_dict()
        del data["magnet"]
        data["version"] = 3
        (folder / ms.SETUP_FILENAME).write_text(json.dumps(data), encoding="utf-8")
        older, note = ms.load_setup(folder)
        self.assertEqual(older.magnet, ms.MagnetSettings())
        self.assertEqual(older.sample_name, "G15")
        self.assertIn("the magnet's field when B is an axis: ±1 T at 0.5 T/min", note)
        self.assertEqual(ms.magnet(), ms.MagnetSettings())  # no setup in use: the defaults
        use_setup(self, magnet=ms.MagnetSettings(3.0, 0.2))
        self.assertEqual(ms.magnet(), ms.MagnetSettings(3.0, 0.2))


class FieldPlanTests(unittest.TestCase):
    def test_b_as_an_axis_keeps_the_electrodes_on_the_other_axis(self):
        plan = field_plan()
        self.assertEqual((plan.names, plan.units, plan.field_axis), (("B", "n0"), ("T", "V"), "x"))
        np.testing.assert_allclose(plan.field, np.tile([0.0, 0.01, 0.02], (4, 1)))
        # n0 = DAC0 + DAC1 and p0 = DAC0 - DAC1 = 0.2: at n0 = -0.5 the bottom gate (DAC0) is at
        # -0.15 V and the top gate (DAC1) at -0.35 V, at every field.
        self.assertAlmostEqual(plan.vb[0, 0], -0.15)
        self.assertAlmostEqual(plan.vt[0, 0], -0.35)
        for grid in (plan.vt, plan.vb, plan.vs):
            np.testing.assert_allclose(grid, np.tile(grid[:, :1], (1, 3)))
        self.assertEqual(plan.field_at(0, 2), 0.02)
        # Fast along n0: the field steps once per line.
        np.testing.assert_allclose(plan.ordered_fields(), np.repeat([0.0, 0.01, 0.02], 4))
        summary = plan_summary(plan)
        self.assertEqual((summary["field"], summary["field_ramps"]), ((0.0, 0.02), 2))
        # Fast along B: every line ramps through the fields, and back to the first one unless serpentine.
        self.assertEqual(plan_summary(field_plan(fast_axis="x"))["field_ramps"], 4 * 2 + 3)
        self.assertEqual(plan_summary(field_plan(fast_axis="x", serpentine=True))["field_ramps"], 4 * 2)
        other = field_plan(x_axis="n0", y_axis="B", x_start=-0.5, x_end=0.5, x_points=4, y_start=0.0,
                           y_end=0.02, y_points=3)
        self.assertEqual((other.field_axis, other.units), ("y", ("V", "T")))
        self.assertEqual([axis_unit(name) for name in other.names], ["V", "T"])

    def test_fields_are_rounded_to_a_tenth_of_a_millitesla(self):
        plan = field_plan(x_start=0.00004, x_end=0.02004)
        np.testing.assert_allclose(plan.x, [0.0, 0.01, 0.02])
        self.assertEqual(field_target(0.123456), 0.1235)
        self.assertEqual(math.copysign(1.0, field_target(-1e-5)), 1.0)  # never -0.0 (sent as J-0.0)

    def test_b_can_be_one_axis_only_and_the_positions_are_not_axes_here(self):
        with self.assertRaisesRegex(ValueError, "Only one axis can be the field B"):
            field_plan(y_axis="B")
        with self.assertRaisesRegex(ValueError, "a wired output or the field B"):
            field_plan(x_axis="position X")

    def test_the_estimate_adds_every_field_ramp_and_its_settle(self):
        plan = field_plan()
        electrodes_only = estimate_duration(plan, point_settle=0.1, line_settle=0.0, ramp_rate=1.0)
        with_field = estimate_duration(plan, point_settle=0.1, line_settle=0.0, ramp_rate=1.0,
                                       field_rate=0.5 / 60, field_settle=5.0)
        # 0.02 T at 0.5 T/min, and two ramps with their overhead and settle.
        self.assertAlmostEqual(with_field - electrodes_only, 0.02 / (0.5 / 60) + 2 * (FIELD_RAMP_OVERHEAD_S + 5.0))
        gates = field_plan(x_axis="p0", held=[], x_start=-0.2, x_end=0.2)
        self.assertIsNone(gates.field)
        self.assertNotIn("field", plan_summary(gates))
        self.assertEqual(estimate_duration(gates, point_settle=0.1, line_settle=0.0, ramp_rate=1.0, field_rate=0.01),
                         estimate_duration(gates, point_settle=0.1, line_settle=0.0, ramp_rate=1.0))


class StuckMagnet:
    """Takes every command and never moves (or never stops sweeping): a ramp that went wrong."""

    def __init__(self, sweeping=False):
        self.held = 0
        self.output_field = lambda: 0.0
        self.is_sweeping = lambda: sweeping
        self.activity = lambda: "to set point" if sweeping else "hold"
        self.field_sweep_rate = MagicMock()
        self.target_field_param = MagicMock()
        self.goto_set = MagicMock()

    def hold(self):
        self.held += 1


class FieldRampTests(unittest.TestCase):
    def setUp(self):
        fast_ramps(self)
        self.magnet = OxfordMagnet("magnet_field_test", address="simulated")
        self.addCleanup(self.magnet.close)
        self.control = RunControl()
        self.statuses = []

    def ramp(self, settle=0.0, rate=1.05, magnet=None):
        return FieldRamp(magnet or self.magnet, rate, settle, self.control, self.statuses.append)

    def test_it_ramps_to_the_field_and_holds_there_and_skips_a_field_it_holds(self):
        ramp = self.ramp()
        self.assertTrue(ramp.go_to(0.01))
        self.assertAlmostEqual(self.magnet.output_field(), 0.01, places=9)
        self.assertEqual(self.magnet.activity(), "hold")
        self.assertEqual(self.magnet.field_sweep_rate(), 1.05)
        self.assertEqual(ramp.field, 0.01)
        self.assertTrue(any(text.startswith("Status: Ramping the field to +0.0100 T") for text in self.statuses))
        self.assertFalse(ramp.go_to(0.01 + 2e-5))  # within 0.05 mT: the field it holds
        self.assertTrue(math.isnan(read_field(object())))

    def test_the_settle_follows_a_ramp_but_not_a_field_it_was_at(self):
        ramp = self.ramp(settle=0.4)
        started = time.monotonic()
        self.assertTrue(ramp.go_to(0.0))  # the magnet is at 0 T: no ramp, no settle
        self.assertLess(time.monotonic() - started, 0.35)
        started = time.monotonic()
        ramp.go_to(0.005)  # 0.29 s at 1.05 T/min, then 0.4 s
        self.assertGreater(time.monotonic() - started, 0.6)
        self.assertIn("Status: Field settling at +0.0050 T...", self.statuses)
        started = time.monotonic()
        ramp.go_to(0.0, settle=False)
        self.assertLess(time.monotonic() - started, 0.6)

    def test_stop_during_a_ramp_holds_the_field_short_of_the_target(self):
        ramp = self.ramp()
        timer = threading.Timer(0.3, self.control.stop)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(MeasurementStopped):
            ramp.go_to(0.02)  # 1.1 s at 1.05 T/min
        field = self.magnet.output_field()
        self.assertEqual(self.magnet.activity(), "hold")
        self.assertTrue(0.0 < field < 0.02, field)
        time.sleep(0.1)
        self.assertEqual(self.magnet.output_field(), field)
        self.assertIsNone(ramp.field)

    def test_pause_holds_the_field_and_resume_ramps_on_to_it(self):
        ramp = self.ramp()
        result = {}
        thread = threading.Thread(target=lambda: result.update(ramped=ramp.go_to(0.02)))
        thread.start()
        self.addCleanup(lambda: (self.control.stop(), thread.join(5)))
        time.sleep(0.3)
        self.control.pause()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(text.startswith("Status: Paused; the field holds at")
                                                      for text in self.statuses):
            time.sleep(0.02)
        held = self.magnet.output_field()
        self.assertEqual(self.magnet.activity(), "hold")
        self.assertTrue(0.0 < held < 0.02, held)
        time.sleep(0.2)
        self.assertEqual(self.magnet.output_field(), held)
        self.control.resume()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, {"ramped": True})
        self.assertAlmostEqual(self.magnet.output_field(), 0.02, places=9)
        self.assertEqual(self.magnet.activity(), "hold")

    def test_a_magnet_that_does_not_ramp_ends_with_an_error_and_holds(self):
        stuck = StuckMagnet()
        with self.assertRaises(FieldRampError) as raised:
            self.ramp(magnet=stuck).go_to(0.01)
        self.assertIn("The magnet stopped at +0.0000 T, short of +0.0100 T (activity: hold)", str(raised.exception))
        self.assertGreaterEqual(stuck.held, 1)
        stuck.field_sweep_rate.assert_called_once_with(1.05)
        stuck.target_field_param.assert_called_once_with(0.01)
        stuck.goto_set.assert_called_once_with()

    def test_a_ramp_far_slower_than_its_rate_ends_with_an_error_and_holds(self):
        fast_ramps(self, margin=0.2)
        stuck = StuckMagnet(sweeping=True)
        with self.assertRaises(FieldRampError) as raised:
            self.ramp(magnet=stuck).go_to(0.01)  # 0.57 s at the rate: given up after 1.1 s
        self.assertIn("The field ramp to +0.0100 T takes longer than", str(raised.exception))
        self.assertGreaterEqual(stuck.held, 1)


try:
    import test_dashboard_workflow as dashboard_checks
except Exception:  # pragma: no cover - GUI dependencies missing
    dashboard_checks = None


@unittest.skipIf(dashboard_checks is None, "Qt dashboard dependencies are unavailable")
class FieldAxisDashboardTests(unittest.TestCase):
    if dashboard_checks is not None:
        setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
        close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
        wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def setUp(self):
        fast_ramps(self)
        use_setup(self, wide_limits(), magnet=FAST_MAGNET)
        dashboard_checks.DashboardWorkflowTests.setUp(self)

    def transport(self, **values):
        """The Transport tab sweeping B (0 to 20 mT) by DAC0, DAC1 held at 0 V."""
        from lab_gui import TRANSPORT_TAB
        self.dashboard.tab_widget.setCurrentIndex(TRANSPORT_TAB)
        window = self.dashboard.transport_window
        window.x_axis_combo.setCurrentIndex(window.x_axis_combo.findText("B"))
        self.assertEqual(window.hold_panel.holds(), [("DAC1", 0.0)])
        settings = dict(x_start=0.0, x_end=0.02, x_points=3, y_points=2, point_settle=0.0, line_settle=0.0,
                        field_settle=0.0)
        settings.update(values)
        for key, value in settings.items():
            getattr(window, key + "_spin").setValue(value)
        window.refresh_preview()
        return window

    def run_to_end(self, window, timeout=60):
        window.begin_sweep()
        self.wait_for(lambda: not window.busy(), timeout)
        self.app.processEvents()

    def files(self):
        return sorted(self.directory.rglob("*.h5"))

    def test_transport_steps_the_field_and_records_it_at_every_point(self):
        from PyQt6 import QtCore, QtTest
        window = self.transport(field_settle=0.1)
        self.assertEqual((window.x_start_spin.suffix(), window.y_start_spin.suffix()), (" T", " V"))
        self.assertTrue(window.field_settle_spin.isEnabled())
        self.assertEqual(window.field_choice_combo.currentData(), "x")
        # A field typed with its unit: 20 mT is 0.02 T.
        window.x_end_spin.setValue(1.0)
        window.x_end_spin.selectAll()
        QtTest.QTest.keyClicks(window.x_end_spin, "20 mT")
        QtTest.QTest.keyClick(window.x_end_spin, QtCore.Qt.Key.Key_Return)
        self.assertAlmostEqual(window.x_end_spin.value(), 0.02)
        window.refresh_preview()
        settings = window.collect_settings()
        self.assertEqual((settings["x_axis"], settings["y_axis"], settings["held"]), ("B", "DAC0", [["DAC1", 0.0]]))
        self.assertTrue(window._preview_ok, window.preview_label.text())
        preview = window.preview_label.text()
        self.assertIn("B: +0.0000 .. +0.0200 T  [magnet, window ±1 T]", preview)
        self.assertIn("Field ramps at 1.05 T/min: to the first field, then 2 between points, each followed by "
                      "0.1 s settle; the field holds at the end", preview)
        self.run_to_end(window)
        self.assertEqual(window.run_outcome, "complete", window.run_message)
        magnet = self.station.magnet
        self.assertAlmostEqual(magnet.output_field(), 0.02, places=9)  # it holds at the last field
        self.assertEqual(magnet.activity(), "hold")
        self.assertEqual(window.last_field, 0.02)
        self.assertIn("B +0.0200 T", window.live_electrode_label.text())
        files = self.files()
        self.assertEqual(len(files), 1)
        self.assertIn("transport_4pt_B_0-0p02T_DAC0_m4p5-0V_3x2", files[0].name)
        with h5py.File(files[0]) as data:
            self.assertEqual((data["x_coords"].attrs["units"], data["y_coords"].attrs["units"]), ("T", "V"))
            self.assertEqual(data["x_values"].attrs["units"], "T")
            np.testing.assert_allclose(data["target_field"][()], np.tile([0.0, 0.01, 0.02], (2, 1)))
            np.testing.assert_allclose(data["field"][()], data["target_field"][()], atol=1e-9)
            self.assertEqual(data["field"].attrs["units"], "T")
            self.assertEqual((data.attrs["field_axis"], data.attrs["field_readout"]),
                             ("x", "the magnet's field at every point"))
            self.assertEqual((float(data.attrs["field_ramp_rate_T_per_min"]), float(data.attrs["field_window_T"])),
                             (1.05, 1.0))
            self.assertAlmostEqual(float(data.attrs["field_settle_s"]), 0.1)
            self.assertFalse(bool(data.attrs["field_to_zero"]))
            self.assertEqual(json.loads(data.attrs["magnet_settings_json"]),
                             {"max_field_T": 1.0, "ramp_rate_T_per_min": 1.05})
            # The gates follow DAC0 only: the same at every field.
            np.testing.assert_allclose(data["target_v_top"][()], 0.0)
            bottom = data["target_v_bottom"][()]
            np.testing.assert_allclose(bottom, np.tile(bottom[:, :1], (1, 3)))
        stored = json.loads((self.directory / "value_storage").read_text())["transport"]
        self.assertEqual((stored["x_axis"], stored["field_settle"], stored["field_to_zero"]), ("B", 0.1, False))
        window.open_saved(str(files[0]))
        np.testing.assert_allclose(window.plan.field, np.tile([0.0, 0.01, 0.02], (2, 1)))
        self.errors.assert_not_called()

    def test_a_field_outside_the_setups_window_is_refused_before_anything_moves(self):
        window = self.transport(x_end=1.5)
        self.assertFalse(window._preview_ok)
        self.assertIn("Sweep: B would reach 1.5 T, outside the magnet's ±1 T window", window.preview_label.text())
        with patch.object(OxfordMagnet, "goto_set") as goto, patch.object(UVoltDacChannel, "_write_step") as write:
            window.begin_sweep()
            self.app.processEvents()
        goto.assert_not_called()
        write.assert_not_called()
        self.assertFalse(window.is_running)
        self.assertEqual(self.errors.call_count, 1)
        self.assertIn("outside the magnet's ±1 T window", str(self.errors.call_args))

    def test_begin_needs_the_magnet_and_waits_for_the_dashboards_ramp(self):
        window = self.transport()
        with patch.dict(self.station.components):
            del self.station.components["magnet"]
            window.begin_sweep()
            self.app.processEvents()
        self.assertFalse(window.is_running)
        self.assertIn("The Oxford magnet is not initialized.", str(self.errors.call_args))
        ramping = MagicMock()
        ramping.isRunning.return_value = True
        with patch.object(self.dashboard.position_tab, "magnet_worker", ramping, create=True):
            window.begin_sweep()
            self.app.processEvents()
        self.assertFalse(window.is_running)
        self.assertIn("The Dashboard tab is ramping the magnet", str(self.errors.call_args))
        self.assertEqual(self.errors.call_count, 2)

    def test_stop_during_a_field_ramp_holds_the_field_and_keeps_the_points(self):
        window = self.transport(x_end=0.04, x_points=2)  # one ramp of 40 mT: 2.3 s at 1.05 T/min
        window.begin_sweep()
        self.wait_for(lambda: "Ramping the field to +0.0400 T" in window.lbl_status.text(), timeout=20)
        window.stop_sweep()
        self.wait_for(lambda: not window.busy(), timeout=20)
        self.app.processEvents()
        self.assertEqual(window.run_outcome, "stopped")
        magnet = self.station.magnet
        self.assertEqual(magnet.activity(), "hold")
        self.assertTrue(0.0 < magnet.output_field() < 0.04, magnet.output_field())
        self.assertEqual(int(window.measured_mask.sum()), 2)  # the line at 0 T
        files = self.files()
        self.assertIn("_interrupted", files[0].name)
        with h5py.File(files[0]) as data:
            np.testing.assert_allclose(data["field"][()][:, 0], 0.0)
            self.assertTrue(np.all(np.isnan(data["field"][()][:, 1])))
        self.errors.assert_not_called()

    def test_a_magnet_that_does_not_ramp_ends_the_run_with_an_error(self):
        window = self.transport()
        with patch.object(OxfordMagnet, "goto_set"):
            self.run_to_end(window)
        self.assertEqual(window.run_outcome, "error")
        self.assertIn("The magnet stopped at +0.0000 T, short of +0.0100 T", window.run_message)
        self.assertEqual(int(window.measured_mask.sum()), 2)
        self.assertEqual(self.station.magnet.activity(), "hold")
        self.assertEqual(self.errors.call_count, 1)

    def test_the_magnetic_field_group_makes_b_an_axis_and_gives_the_gate_axis_back(self):
        from lab_gui import TRANSPORT_TAB

        def choose(data):  # as the user picks an entry
            choice.setCurrentIndex(choice.findData(data))
            choice.activated.emit(choice.currentIndex())

        self.dashboard.tab_widget.setCurrentIndex(TRANSPORT_TAB)
        window = self.dashboard.transport_window
        choice = window.field_choice_combo
        x_name, y_name = window.axis_names()
        self.assertNotIn("B", (x_name, y_name))
        self.assertEqual(choice.currentText(), "No: the field stays where it is")
        # Its settings are greyed, not hidden, until the field is ramped.
        self.assertTrue(window.field_settle_spin.isVisibleTo(window))
        self.assertFalse(window.field_settle_spin.isEnabled())
        self.assertFalse(window.field_zero_check.isEnabled())
        self.assertIn("To measure at several fields, ramp it", window.field_note.text())
        y_volts = (window.y_start_spin.value(), window.y_end_spin.value())
        self.assertNotEqual(y_volts, (0.0, 0.0))
        # As the Y axis: B takes the Y axis, from 0 to 0 T, never the range in volts.
        choose("y")
        self.assertEqual(window.axis_names(), [x_name, "B"])
        self.assertEqual((window.y_start_spin.value(), window.y_end_spin.value()), (0.0, 0.0))
        self.assertEqual(window.y_start_spin.suffix(), " T")
        self.assertTrue(window.field_settle_spin.isEnabled())
        self.assertTrue(window.field_zero_check.isEnabled())
        self.assertIn("B is the Y axis", window.field_note.text())
        window.y_end_spin.setValue(0.02)
        # No: the Y axis is the gate axis again, with its range in volts.
        choose("")
        self.assertEqual(window.axis_names(), [x_name, y_name])
        self.assertEqual((window.y_start_spin.value(), window.y_end_spin.value()), y_volts)
        self.assertFalse(window.field_settle_spin.isEnabled())
        # B chosen in the axis list sets the group too, and the field range comes back.
        window.y_axis_combo.setCurrentIndex(window.y_axis_combo.findText("B"))
        self.assertEqual(choice.currentData(), "y")
        self.assertEqual((window.y_start_spin.value(), window.y_end_spin.value()), (0.0, 0.02))
        # As the X axis instead: Y gets its gate axis back.
        choose("x")
        self.assertEqual(window.axis_names(), ["B", y_name])
        self.assertEqual((window.y_start_spin.value(), window.y_end_spin.value()), y_volts)
        self.assertIn("B is the X axis", window.field_note.text())
        window.refresh_preview()
        self.assertEqual(window.collect_settings()["x_axis"], "B")
        # The Capacitance tab has the same group.
        self.assertEqual(self.dashboard.capacitance_window.field_choice_combo.count(), 3)
        self.errors.assert_not_called()

    def test_a_run_without_b_records_the_field_at_the_start_of_each_line(self):
        from lab_gui import TRANSPORT_TAB
        self.dashboard.tab_widget.setCurrentIndex(TRANSPORT_TAB)
        window = self.dashboard.transport_window
        for spin, value in ((window.x_points_spin, 2), (window.y_points_spin, 2), (window.point_settle_spin, 0.0),
                            (window.line_settle_spin, 0.0)):
            spin.setValue(value)
        window.refresh_preview()
        self.assertFalse(window.field_settle_spin.isEnabled())
        self.station.magnet._sim_current_field = 0.125  # left there by the Dashboard tab
        # The idle readout shows the field too.
        self.wait_for(lambda: "B +0.1250 T" in window.live_electrode_label.text(), timeout=10)
        self.run_to_end(window)
        self.assertEqual(window.run_outcome, "complete", window.run_message)
        # The end of the run unlocks the inputs, but not the field settings without B.
        self.assertTrue(window.field_choice_combo.isEnabled())
        self.assertFalse(window.field_settle_spin.isEnabled())
        path = self.files()[0]
        with h5py.File(path) as data:
            np.testing.assert_allclose(data["field"][()], 0.125)
            self.assertNotIn("target_field", data)
            self.assertEqual(data["x_coords"].attrs["units"], "V")
            self.assertEqual((data.attrs["field_axis"], data.attrs["field_readout"]),
                             ("", "the magnet's field at the start of each line; NaN without a magnet"))
            self.assertNotIn("field_settle_s", data.attrs)
        self.assertEqual(self.station.magnet.output_field(), 0.125)  # nothing moved it
        # A file saved before the field was recorded opens with NaN there.
        with h5py.File(path, "a") as data:
            del data["field"]
        window.open_saved(str(path))
        self.assertTrue(np.all(np.isnan(window.data["field"])))
        self.assertIsNone(window.plan.field)
        self.errors.assert_not_called()

    def test_the_queue_runs_a_b_sweep_and_takes_entries_from_before(self):
        from PyQt6 import QtWidgets
        self.enterContext(patch.object(QtWidgets.QMessageBox, "question",
                                       return_value=QtWidgets.QMessageBox.StandardButton.Yes))
        warnings = self.enterContext(patch.object(QtWidgets.QMessageBox, "warning"))
        window = self.transport()
        window.field_zero_check.setChecked(True)
        adapter = self.dashboard.queue_adapters["transport"]
        settings = adapter.capture()
        self.assertEqual(adapter.summary(settings),
                         "B 0 to 0.02 T (3) × DAC0 -4.5 to 0 V (2) · hold DAC1 at 0 V · then 0 V and 0 T")
        self.assertEqual(adapter.field_problems(settings) + adapter.tab_problems(settings), [])
        quick, _start = adapter.estimate({**settings, "field_settle": 0.0}, 0.0)
        slow, _start = adapter.estimate({**settings, "field_settle": 10.0}, 0.0)
        self.assertAlmostEqual(slow - quick, 2 * 10.0)  # two field ramps between points, each settles
        # An entry saved before B could be an axis has no field settings: it stands for none.
        older = {key: value for key, value in settings.items() if key not in ("field_settle", "field_to_zero")}
        older.update(x_axis="DAC1", x_start=-0.8, x_end=0.0, held=[])
        self.assertEqual(adapter.field_problems(older) + adapter.tab_problems(older), [])
        self.assertEqual(adapter.summary(older), "DAC1 -0.8 to 0 V (3) × DAC0 -4.5 to 0 V (2) · then 0 V")
        self.assertIsNotNone(adapter.estimate(older, 0.0)[0])
        self.dashboard.queue_add_buttons["transport"].click()
        self.assertEqual(len(self.dashboard.queue_panel.entries), 1, warnings.call_args)
        self.assertTrue(self.dashboard.queue_panel.run_queue(), self.errors.call_args)
        self.wait_for(lambda: not self.dashboard.queue_panel.runner.running(), timeout=60)
        record = json.loads(self.dashboard.queue_panel.runner.record.path.read_text(encoding="utf-8"))
        self.assertEqual(record["entries"][0]["result"]["status"], "done", record["run"]["message"])
        self.assertAlmostEqual(self.station.magnet.output_field(), 0.0, places=9)  # then 0 T
        self.assertEqual(self.station.magnet.activity(), "hold")
        warnings.assert_not_called()
        self.errors.assert_not_called()

    def test_capacitance_balances_at_the_field_of_its_point(self):
        from lab_gui import CAPACITANCE_TAB
        from measurements.capacitance_gui import BridgeSession
        from measurements.setup_window import hub as setup_hub
        use_setup(self, wide_limits(), variables=(CAP_N0, CAP_P0), magnet=FAST_MAGNET)
        setup_hub().changed.emit()
        self.dashboard.tab_widget.setCurrentIndex(CAPACITANCE_TAB)
        window = self.dashboard.capacitance_window
        for combo, name in ((window.x_axis_combo, "n0"), (window.y_axis_combo, "B")):
            combo.setCurrentIndex(combo.findText(name))
        self.assertEqual(window.hold_panel.problem(), "")
        self.assertTrue(window.hold_panel.holds() and all(value == 0.0 for _name, value in window.hold_panel.holds()))
        for key, value in dict(x_start=-1.0, x_end=1.0, x_points=3, y_start=0.01, y_end=0.02, y_points=2,
                               point_settle=0.0, line_settle=0.0, field_settle=0.0).items():
            getattr(window, key + "_spin").setValue(value)
        window._set_combo(window.fast_combo, "x")
        window._set_combo(window.rebalance_combo, "line")
        self.assertEqual(window.balance_y_spin.suffix(), " T")
        # A balance point outside the field window is refused too.
        window._set_combo(window.balance_at_combo, "custom")
        window.balance_y_spin.setValue(1.5)
        window.refresh_preview()
        self.assertFalse(window._preview_ok)
        self.assertIn("Balance point: B would reach 1.5 T", window.preview_label.text())
        window._set_combo(window.balance_at_combo, "start")
        window.refresh_preview()
        self.assertTrue(window._preview_ok, window.preview_label.text())
        fields = []
        balance = BridgeSession.balance

        def balance_here(session, *args, **kwargs):
            fields.append(self.station.magnet.output_field())
            return balance(session, *args, **kwargs)
        with patch.object(BridgeSession, "balance", balance_here):
            self.run_to_end(window)
        self.assertEqual(window.run_outcome, "complete", window.run_message)
        # Balanced at the first point's field, and rebalanced after the ramp to the second line's.
        np.testing.assert_allclose(fields, [0.01, 0.02], atol=1e-9)
        with h5py.File(self.files()[0]) as data:
            self.assertEqual((data["x_coords"].attrs["units"], data["y_coords"].attrs["units"]), ("V", "T"))
            np.testing.assert_allclose(data["field"][()], [[0.01] * 3, [0.02] * 3], atol=1e-9)
            self.assertEqual(data.attrs["field_axis"], "y")
            self.assertAlmostEqual(json.loads(data["metadata/settings"][()])["balance_field"], 0.01)
        self.errors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
