"""The Gates panel in the dashboard: moves by hand, the Keysight's switches, and its interlocks
with the sweeps. Simulated instruments and temporary files only."""
import os
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtTest, QtWidgets

import channel_limits as cl
import manual_moves
import measurement_setup as ms
import sweep_variables as sv
import test_dashboard_workflow as dashboard_checks
from dgs_gate_outputs import DacGateChannel
from gate_safety import GateRampCancelled
from limits_helpers import use_setup
from measurements import gates_panel

N0 = sv.Variable.define("n0", {"dac:0": 0.7111, "dac:1": 1.2889})
P0 = sv.Variable.define("p0", {"dac:0": 0.7111, "dac:1": -1.2889})


class GatesPanelTests(unittest.TestCase):
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def setUp(self):
        dashboard_checks.DashboardWorkflowTests.setUp(self)
        self.warnings = self.context.enter_context(patch.object(QtWidgets.QMessageBox, "warning"))
        self.limits = use_setup(self, {"dac:0": (-2, 2), "dac:1": (-2, 2), "smu:1": (-1, 1)},
                                variables=(N0, P0), guard=True)
        self.panel = self.dashboard.gates_panel
        self.panel.rebuild()
        self.dashboard.show()
        self.dashboard.show_gates_panel()
        # Opening the panel reads where the outputs are (the live readout reads only the Keysight).
        self.wait_for(lambda: self.panel.last_outcome == "done" and not self.panel.busy())

    def row(self, name):
        return next(row for row in self.panel.rows if row.name == name)

    def type_value(self, name, text, enter=True):
        """Type in a row's box with real key presses, as a user does."""
        line = self.row(name).box.lineEdit()
        line.selectAll()
        QtTest.QTest.keyClicks(line, text)
        if enter:
            QtTest.QTest.keyClick(line, QtCore.Qt.Key.Key_Return)

    def finish(self):
        self.wait_for(lambda: not self.panel.busy())
        self.panel.refresh()

    def dacs(self):
        return [self.station.dac.dac(number)._sim_voltage for number in range(4)]

    def hold_ramps(self):
        """DAC ramps wait until Stop is pressed, like a slow ramp. Returns an event set in one."""
        started = threading.Event()

        def slow(gate, target, callback=None):
            started.set()
            while not gate.ramp_stop_requested:
                QtCore.QThread.msleep(5)
            raise GateRampCancelled("stopped")

        self.context.enter_context(patch.object(DacGateChannel, "ramp_to", slow))
        return started

    def test_enter_moves_a_variable_and_keeps_the_other(self):
        self.assertEqual([row.name for row in self.panel.rows],
                         ["n0", "p0", "CH1", "CH2", "DAC0", "DAC1", "DAC2", "DAC3"])
        self.assertEqual(self.row("n0").now.text(), "+0.0000 V")
        self.type_value("n0", "0.5", enter=False)
        self.assertTrue(self.row("n0").edited)
        self.assertEqual(self.panel.preview.text().split(" (")[0],
                         "n0 = 0.5 with p0 held at 0: DAC0 +0.3516 V, DAC1 +0.1940 V")
        self.assertIn("about", self.panel.preview.text())
        self.assertTrue(self.panel.go_all_button.isEnabled())
        QtTest.QTest.keyClick(self.row("n0").box.lineEdit(), QtCore.Qt.Key.Key_Return)
        self.assertTrue(self.panel.busy())
        self.finish()
        self.assertEqual(self.panel.last_outcome, "done", self.panel.status.text())
        dacs = dict(zip(("dac:0", "dac:1"), self.dacs()))
        self.assertAlmostEqual(float(N0.value(dacs)), 0.5, places=9)
        self.assertAlmostEqual(float(P0.value(dacs)), 0.0, places=9)
        self.assertEqual((self.row("n0").now.text(), self.row("p0").now.text()), ("+0.5000 V", "+0.0000 V"))
        self.assertFalse(self.row("n0").edited)
        self.assertIn("done", self.panel.status.text())
        # The row follows its present value again.
        self.assertAlmostEqual(self.row("DAC0").box.value(), dacs["dac:0"], places=4)
        self.warnings.assert_not_called()

    def test_edited_rows_move_together_and_can_be_cleared(self):
        self.type_value("n0", "0.4", enter=False)
        self.type_value("p0", "0.1", enter=False)
        self.type_value("CH1", "0.25", enter=False)
        self.assertIn("Go to all: n0 = 0.4, p0 = 0.1, CH1 = 0.25:", self.panel.preview.text())
        self.panel.go_all_button.click()
        self.finish()
        dacs = dict(zip(("dac:0", "dac:1"), self.dacs()))
        self.assertAlmostEqual(float(N0.value(dacs)), 0.4, places=9)
        self.assertAlmostEqual(float(P0.value(dacs)), 0.1, places=9)
        self.assertAlmostEqual(self.station.smu.ch1.volt(), 0.25, places=9)
        self.assertEqual(self.panel.edited_rows(), [])
        # Typed values survive a changed setup; Clear forgets them.
        self.type_value("n0", "0.9", enter=False)
        self.panel.rebuild()
        self.assertEqual((self.row("n0").edited, self.row("n0").requested()), (True, 0.9))
        self.panel.reset_button.click()
        self.assertFalse(self.row("n0").edited)
        self.assertAlmostEqual(self.row("n0").box.value(), 0.4, places=4)

    def test_text_is_read_as_typed_or_refused(self):
        # What Enter would do with each text, from 0 V: the number typed, never a part of it.
        for text, value in (("0.5", 0.5), ("-0.25", -0.25), ("5e-3", 0.005), ("20 mV", 0.02), ("10m", 0.01)):
            with self.subTest(text=text):
                self.type_value("DAC2", text)
                self.finish()
                self.assertEqual(self.panel.last_outcome, "done", self.panel.status.text())
                self.assertAlmostEqual(self.dacs()[2], value, places=9)
        before = self.dacs()
        for text, problem in (("5 q", '"5 q" is not a number'), ("0.5x", '"0.5x" is not a number'),
                              ("1,5", '"1,5" is not a number'), ("-", '"-" is not a number'),
                              ("50", "50 is outside -10 to 10 V")):
            for click in (False, True):
                with self.subTest(text=text, click=click):
                    self.panel.clear_edits()
                    self.type_value("DAC2", text, enter=not click)
                    self.assertIn(f"DAC2: {problem}", self.panel.preview.text())
                    self.assertFalse(self.panel.go_all_button.isEnabled())
                    if click:
                        # The click takes the focus, and Qt then shows the box's last value again.
                        QtTest.QTest.mouseClick(self.row("DAC2").go, QtCore.Qt.MouseButton.LeftButton)
                    self.assertFalse(self.panel.busy())
                    self.assertIn(f"DAC2: {problem}", self.panel.status.text())
        self.assertEqual(self.dacs(), before)

    def test_the_preview_never_rewrites_what_is_typed(self):
        line = self.row("DAC0").box.lineEdit()
        line.selectAll()
        for count, key in enumerate("0.375", 1):
            QtTest.QTest.keyClicks(line, key)
            self.panel.refresh()  # as the timer does between two keys
            self.assertEqual(self.row("DAC0").box.number_text(line.text()), "0.375"[:count])
        self.assertIn("DAC0 = 0.375:", self.panel.preview.text())

    def test_a_refused_move_says_why_and_moves_nothing(self):
        self.type_value("n0", "5", enter=False)
        self.assertIn("DAC0 would reach +3.516 V, above its highest allowed +2 V", self.panel.preview.text())
        self.assertFalse(self.panel.go_all_button.isEnabled())
        QtTest.QTest.keyClick(self.row("n0").box.lineEdit(), QtCore.Qt.Key.Key_Return)
        self.assertFalse(self.panel.busy())
        self.assertIn("above its highest allowed", self.panel.status.text())
        self.assertEqual(self.dacs(), [0.0] * 4)
        # A voltage changed elsewhere is noticed before anything moves, and shown.
        self.panel.clear_edits()
        self.station.dac.dac(0)._sim_voltage = 0.3
        self.type_value("n0", "0.5")
        self.finish()
        self.assertEqual(self.panel.last_outcome, "error")
        self.assertIn("uVoltDAQ DAC0 is at +0.3000 V, not at +0.0000 V as shown here", self.panel.status.text())
        self.assertEqual(self.dacs(), [0.3, 0.0, 0.0, 0.0])
        self.assertEqual(self.row("DAC0").now.text(), "+0.3000 V")
        self.assertTrue(self.row("n0").edited)  # still there to try again

    def test_nudges_and_zero(self):
        self.panel.step_boxes["Sweep variables"].setValue(0.05)
        for _ in range(2):
            self.row("n0").plus.click()
            self.finish()
        self.assertEqual(self.row("n0").now.text(), "+0.1000 V")
        self.row("n0").minus.click()
        self.finish()
        self.assertEqual((self.row("n0").now.text(), self.row("p0").now.text()), ("+0.0500 V", "+0.0000 V"))
        self.row("DAC3").minus.click()
        self.finish()
        self.assertEqual(self.dacs()[3], -0.01)
        self.panel.zero_button.click()
        self.finish()
        self.assertEqual(self.panel.last_outcome, "done")
        for value in self.dacs():
            self.assertAlmostEqual(value, 0.0, places=9)

    def test_unconfirmed_limits_only_allow_zero(self):
        self.type_value("DAC2", "0.2")
        self.finish()
        cl.guard().unconfirm("dac")
        self.type_value("DAC2", "0.4")
        self.assertFalse(self.panel.busy())
        self.assertIn("not confirmed yet", self.panel.status.text())
        self.panel.zero_button.click()
        self.finish()
        self.assertEqual((self.panel.last_outcome, self.dacs()[2]), ("done", 0.0))

    def test_stop_and_what_waits_for_a_move(self):
        started = self.hold_ramps()
        self.dashboard.tab_widget.setCurrentIndex(1)
        self.type_value("n0", "0.5")
        self.wait_for(started.is_set)
        self.assertTrue(self.panel.stop_button.isEnabled())
        self.assertFalse(self.row("p0").go.isEnabled())
        # Like a measurement: devices and the setup stay, other tabs wait, Single Spectra may run.
        self.assertTrue(self.dashboard.measurement_active())
        self.assertFalse(self.dashboard.other_measurement_active())
        self.assertFalse(self.dashboard.prepare_device_change())
        self.assertTrue(self.dashboard.setup_change_blocked())
        self.assertTrue(self.station.live_status_paused)
        enabled = [index for index in range(self.dashboard.tab_widget.count())
                   if self.dashboard.tab_widget.isTabEnabled(index)]
        self.assertEqual(enabled, [0, 1])
        # No sweep begins, and each says why.
        d = self.dashboard
        for window in (d.dual_window, d.position_dgs_window, d.bv_window, d.pl_map_window, d.scalar_map_window,
                       d.capacitance_window, d.transport_window):
            with self.subTest(window=type(window).__name__):
                window.begin_blocked_reason = None
                window.begin_sweep()
                self.assertFalse(window.is_running)
                self.assertTrue(window.begin_blocked_reason)
                if window is not d.position_dgs_window:  # its own check covers every activity
                    self.assertEqual(window.begin_blocked_reason, manual_moves.PANEL_MOVING)
        self.panel.stop_button.click()
        self.finish()
        self.assertEqual(self.panel.last_outcome, "stopped")
        self.assertIn("stay at their last values", self.panel.status.text())
        self.assertTrue(self.row("n0").edited)
        self.assertFalse(self.dashboard.measurement_active())
        self.assertFalse(self.station.live_status_paused)
        self.assertTrue(all(self.dashboard.tab_widget.isTabEnabled(index)
                            for index in range(self.dashboard.tab_widget.count())))

    def test_it_is_locked_while_a_sweep_or_the_queue_runs(self):
        for name, title in (("dual_window", "Dual-Gate Sweep"), ("position_dgs_window", "Position DGS"),
                            ("bv_window", "B/V Sweep"), ("transport_window", "Transport")):
            window = getattr(self.dashboard, name)
            with self.subTest(window=name):
                window.is_running = True
                try:
                    self.panel.refresh()
                    self.assertIn(title, self.panel.status.text())
                    self.assertFalse(self.row("n0").go.isEnabled() or self.panel.zero_button.isEnabled())
                    self.type_value("n0", "0.5")
                    self.assertFalse(self.panel.busy())
                finally:
                    window.is_running = False
                self.panel.clear_edits()
                self.assertEqual(self.panel.status.text(), "")
        with patch.object(self.dashboard.queue_panel.runner, "running", return_value=True):
            self.assertIn("queue", self.dashboard.gates_locked())
        # A spectrum may be watched while the gates move.
        self.dashboard.single_window.is_running = True
        try:
            self.assertEqual(self.dashboard.gates_locked(), "")
        finally:
            self.dashboard.single_window.is_running = False
        self.assertEqual(self.dacs(), [0.0] * 4)

    def test_keysight_switch_keeps_its_protection(self):
        channel, row = self.station.smu.ch1, self.panel.keysight_rows["smu:1"]
        self.assertEqual(row.power.text(), "OFF")
        self.type_value("CH1", "0.5")  # the set voltage; the output is still off
        self.finish()
        row.power.click()
        self.finish()
        self.assertEqual((bool(channel.output()), channel.volt(), row.power.text()), (True, 0.5, "ON"))
        self.assertIn("V", row.measured.text())
        row.power.click()  # off at once
        self.assertEqual((bool(channel.output()), row.power.text()), (False, "OFF"))
        self.assertFalse(self.panel.busy())
        # A set voltage beyond the limits, for example from the front panel: it stays off.
        channel._volt = 1.5
        row.power.click()
        self.finish()
        self.assertEqual((self.panel.last_outcome, bool(channel.output())), ("error", False))
        self.assertIn("CH1 stays off", self.panel.status.text())

    def test_off_is_immediate_during_a_move(self):
        row = self.panel.keysight_rows["smu:2"]
        row.power.click()
        self.finish()
        started = self.hold_ramps()
        self.type_value("DAC0", "0.5")
        self.wait_for(started.is_set)
        self.assertTrue(row.power.isEnabled())
        self.assertFalse(self.panel.keysight_rows["smu:1"].power.isEnabled())  # on waits for the move
        row.power.click()
        self.assertFalse(bool(self.station.smu.ch2.output()))
        self.finish()
        self.assertEqual(self.panel.last_outcome, "stopped")

    def test_current_mode(self):
        channel, row = self.station.smu.ch1, self.panel.keysight_rows["smu:1"]
        self.assertTrue(row.current_row.isHidden())
        row.mode.setCurrentIndex(row.mode.findData("CURR"))
        row.mode.activated.emit(row.mode.currentIndex())
        self.finish()
        self.assertEqual((channel.source_mode(), row.current_row.isHidden()), ("CURR", False))
        # Its voltage is not set here: it cannot be moved, and does not go to 0 V with the others.
        self.assertEqual(self.row("CH1").now.text(), "—")
        self.type_value("CH1", "0.2")
        self.assertFalse(self.panel.busy())
        self.assertIn("voltage of CH1 is not known", self.panel.status.text())
        self.assertNotIn("smu:1", self.panel.present())
        row.current.setValue(5.0)
        row.set_current.click()
        self.finish()
        self.assertEqual(self.panel.last_outcome, "done", self.panel.status.text())
        self.assertAlmostEqual(channel.curr(), 5e-9, places=15)
        # While its output is on, its mode cannot change: the driver says so and the box goes back.
        row.power.click()
        self.finish()
        self.assertTrue(bool(channel.output()))
        row.mode.setCurrentIndex(row.mode.findData("VOLT"))
        row.mode.activated.emit(row.mode.currentIndex())
        self.finish()
        self.assertEqual((self.panel.last_outcome, channel.source_mode()), ("error", "CURR"))
        self.assertIn("output off before changing source mode", self.panel.status.text())
        self.assertEqual(row.mode.currentData(), "CURR")

    def test_closing_the_dashboard_stops_a_move_first(self):
        started = self.hold_ramps()
        self.type_value("n0", "0.5")
        self.wait_for(started.is_set)
        self.dashboard.close()
        self.assertTrue(self.dashboard.isVisible())  # waits for the move
        self.wait_for(lambda: not self.dashboard.isVisible())
        self.assertFalse(self.panel.busy())
        self.assertEqual(self.panel.last_outcome, "stopped")
        self.assertFalse(self.panel.timer.isActive())
        self.assertFalse(self.panel.live_worker.isRunning())

    def switch_on_leaking(self, output, volts):
        """Switch a Keysight channel on at ``volts``; its simulated current is then volts / 100 Ω."""
        channel, row = getattr(self.station.smu, f"ch{output[-1]}"), self.panel.keysight_rows[output]
        self.type_value(cl.SHORT_NAMES[output], str(volts))
        self.finish()
        row.power.click()
        self.finish()
        self.assertEqual(row.power.text(), "ON")
        channel._curr_limit = 1.0  # the simulation clips the current at the compliance
        return channel, row

    def test_the_keysight_current_is_read_live_while_the_panel_is_open(self):
        # Until 2 Dec 2026 only Read, and the end of a move or a switch, read it.
        channel, row = self.switch_on_leaking("smu:1", 0.5)
        self.wait_for(lambda: "5e+06 nA" in row.measured.text())  # 5 mA, without Read
        # Not while a sweep runs: the shown value then stays as it was.
        self.dashboard.transport_window.is_running = True
        try:
            self.panel.refresh()
            channel._volt = 0.3
            QtTest.QTest.qWait(int(2.5 * gates_panel.LIVE_S * 1000))
            self.assertIn("5e+06 nA", row.measured.text())
        finally:
            self.dashboard.transport_window.is_running = False
        self.panel.refresh()
        self.wait_for(lambda: "3e+06 nA" in row.measured.text())
        # Not while the panel is closed.
        self.dashboard.gates_dock.hide()
        self.assertTrue(self.panel.live_worker.halted())
        self.dashboard.show_gates_panel()
        self.assertFalse(self.panel.live_worker.halted())
        # A switch at the front panel shows too.
        channel._output = 0
        self.wait_for(lambda: row.power.text() == "OFF")
        self.assertEqual(row.measured.text(), "")
        self.warnings.assert_not_called()

    def test_a_channel_that_is_off_is_not_measured(self):
        # The Keysight can switch an output on to measure it.
        class Off:
            def output(self):
                return 0

            def measure_volt(self):
                raise AssertionError("measured while off")
            measure_curr = measure_volt

        with patch.object(gates_panel, "output_channel", return_value=Off()):
            self.assertEqual(gates_panel.read_live(self.station, ("smu:1", "smu:2")),
                             {"smu:1": {"on": False}, "smu:2": {"on": False}})

    def test_the_current_is_read_during_a_move(self):
        channel, row = self.switch_on_leaking("smu:1", 0.5)
        # Every ramp confirms the 100 nA compliance first, which would clip the simulated leak.
        self.context.enter_context(patch.object(type(channel), "enforce_current_compliance"))
        self.context.enter_context(patch.object(gates_panel, "LIVE_S", 0.0))  # at every step
        shown = []
        self.context.enter_context(patch.object(row.measured, "setText", side_effect=shown.append))
        self.type_value("CH1", "0.2")
        self.finish()
        self.assertEqual(self.panel.last_outcome, "done", self.panel.status.text())
        # 0.5 V to 0.2 V in steps of at most 0.05 V: the steps between read their currents too
        # (5 mA before the move and 2 mA after it; the live readout outside moves shows only those).
        currents = [float(text.split(", ")[1].split()[0]) for text in shown if text.endswith(" nA")]
        between = {round(value / 1e6, 2) for value in currents if 2.1e6 < value < 4.9e6}
        self.assertGreaterEqual(len(between), 4, shown)

    def test_a_live_reading_from_before_off_does_not_show_it_on_again(self):
        row = self.panel.keysight_rows["smu:2"]
        row.power.click()
        self.finish()
        before = time.monotonic()
        row.power.click()  # off at once
        self.panel.show_live({"smu:2": {"on": True, "measured_v": 0.0, "measured_i": 1e-9}}, before)
        self.assertEqual((row.power.text(), row.measured.text()), ("OFF", ""))
        self.panel.show_live({"smu:2": {"on": False}}, time.monotonic())
        self.assertEqual(row.power.text(), "OFF")

    def test_connecting_instruments_stops_the_live_readout_until_done(self):
        worker = self.panel.live_worker
        self.assertTrue(worker.isRunning())
        self.assertTrue(self.dashboard.prepare_device_change())
        self.assertFalse(worker.isRunning())  # nothing reads while instruments are replaced
        self.dashboard.finish_device_change()
        self.assertTrue(worker.isRunning())
        self.wait_for(lambda: not worker.halted())


if __name__ == "__main__":
    unittest.main()
