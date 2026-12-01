"""The Bronkhorst recording and its live chart, with a fake controller and temporary files: no
serial port is opened and no process is started."""
import contextlib
import io
import os
import tempfile
import time
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PyQt6 import QtCore, QtTest, QtWidgets

import bronkhorst_log as bl
import bronkhorst_logger as logger
from measurements.bronkhorst_panel import BronkhorstPanel, BronkhorstWorker, with_gaps

NOON = datetime(2026, 11, 30, 12, 0, 0).timestamp()
IDENTITY = {"type": "DEPC", "model": "PID-AGD", "serial": "M1", "firmware": "V1.26e", "tag": "PCS-PID",
            "fluid": "Air", "unit": "mbar(g)", "low": 0.0, "high": 100.0}


def write_day(folder, start, count, unit="mbar(g)", step=1.0, pressure=40.0):
    """A day file with ``count`` readings; returns its path."""
    path = next(bl.day_paths(folder, datetime.fromtimestamp(start)))
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        if not path.stat().st_size:
            handle.write(bl.header_text("test", unit))
        for index in range(count):
            handle.write(bl.row_text(start + index * step, pressure + index, 40.0, 10.0))
    return path


class FileTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_a_row_and_its_unit_read_back_and_other_lines_are_skipped(self):
        lines = (bl.header_text("Bronkhorst\nX", "mbar(g)") + bl.row_text(NOON + 0.25, 39.99744, 40, 11.7123)).splitlines()
        self.assertEqual(lines[0], "# Bronkhorst X")
        self.assertEqual(lines[1], "time_unix_s,time_local,pressure_mbar(g),setpoint_mbar(g),valve_output_percent")
        self.assertEqual(lines[2], f"{NOON + 0.25:.3f},2026-11-30 12:00:00,39.9974,40.0000,11.712")
        self.assertEqual([bl.unit_from_header(line) for line in lines], [None, "mbar(g)", None])
        self.assertEqual([bl.parse_row(line) for line in lines], [None, None, (NOON + 0.25, 39.9974, 40.0, 11.712)])
        self.assertIsNone(bl.parse_row("1,2026-11-30,nan,40,10"))

    def test_the_files_of_the_last_day_are_found_in_order(self):
        yesterday = write_day(self.folder, NOON - 86400, 2)
        first = write_day(self.folder, NOON, 2)
        names = bl.day_paths(self.folder, datetime.fromtimestamp(NOON))
        self.assertEqual(next(names), first)
        second = next(names)
        second.write_text(bl.header_text("test", "bar(g)") + bl.row_text(NOON + 5, 0.04, 0.04, 12.5))
        (self.folder / "Bronkhorst_2026-11-30_notes.csv").write_text("not a data file")
        self.assertEqual(bl.recent_files(self.folder, NOON - 86400, NOON), [yesterday, first, second])
        self.assertEqual(bl.last_reading(self.folder, NOON + 60), (NOON + 5, 0.04, 0.04, 12.5, "bar(g)"))
        self.assertIsNone(bl.last_reading(self.folder / "none", NOON))

    def test_one_file_per_day_and_unit_and_restarts_go_on_in_it(self):
        recorder = logger.Recorder(self.folder)
        recorder.describe("DEPC", "mbar(g)")
        recorder.write(NOON, 40, 40, 10)
        recorder.close()
        path = next(bl.day_paths(self.folder, datetime.fromtimestamp(NOON)))
        # The PC stopped in the middle of a line; the next start finishes that line first.
        with path.open("a", newline="") as handle:
            handle.write("17951")
        recorder = logger.Recorder(self.folder)
        recorder.describe("DEPC", "mbar(g)")
        recorder.write(NOON + 1, 41, 40, 11)
        recorder.describe("DEPC", "bar(g)")  # the controller's unit was changed
        recorder.write(NOON + 2, 0.04, 0.04, 12)
        recorder.write(NOON + 86400, 0.05, 0.04, 13)
        recorder.close()
        lines = path.read_text().splitlines()
        self.assertEqual(sum(line.startswith("#") for line in lines), 1)
        self.assertEqual([bl.parse_row(line) for line in lines if bl.parse_row(line)],
                         [(NOON, 40.0, 40.0, 10.0), (NOON + 1, 41.0, 40.0, 11.0)])
        self.assertEqual(sorted(item.name for item in self.folder.glob("*.csv")),
                         ["Bronkhorst_2026-11-30.csv", "Bronkhorst_2026-11-30_2.csv", "Bronkhorst_2026-12-01.csv"])
        self.assertEqual(bl.file_unit(self.folder / "Bronkhorst_2026-11-30_2.csv"), "bar(g)")

    def test_readings_are_kept_while_the_file_cannot_be_written(self):
        log = MagicMock()
        recorder = logger.Recorder(self.folder, log=log)
        recorder.describe("DEPC", "mbar(g)")
        with patch.object(Path, "open", side_effect=PermissionError("open in another program")):
            for index in range(3):
                recorder.write(NOON + index, 40 + index, 40, 10)
        self.assertEqual(len(recorder.pending), 3)
        log.warning.assert_called_once()  # not once per second
        recorder.write(NOON + 3, 43, 40, 10)
        recorder.close()
        log.info.assert_called_once_with("Readings are written again.")
        path = next(bl.day_paths(self.folder, datetime.fromtimestamp(NOON)))
        rows = [bl.parse_row(line) for line in path.read_text().splitlines()]
        self.assertEqual([row[1] for row in rows if row], [40.0, 41.0, 42.0, 43.0])


class ControllerTests(unittest.TestCase):
    def fake_propar(self, answer):
        """A stand-in for propar that records every call."""
        instrument = MagicMock(spec=["readParameter", "read_parameters", "writeParameter", "write_parameters",
                                     "write", "db"])
        instrument.readParameter.side_effect = lambda number: {
            90: "DEPC", 91: "PID-AGD", 92: "M1", 105: "V1.26e", 115: "PCS-PID", 25: "Air       ",
            129: "mbar(g)", 183: 0.0, 21: 100.0}.get(number)
        instrument.db.get_parameters.side_effect = lambda numbers: [{"dde_nr": number} for number in numbers]
        instrument.read_parameters.side_effect = lambda parameters: answer(parameters)
        module = types.SimpleNamespace(instrument=MagicMock(return_value=instrument))
        self.enterContext(patch.dict("sys.modules", {"propar": module}))
        return module, instrument

    def test_it_reads_three_values_at_once_and_never_writes(self):
        data = {205: 39.9974, 206: 40.0, 55: 1964919}
        module, instrument = self.fake_propar(
            lambda parameters: [{"status": 0, "data": data[item["dde_nr"]]} for item in parameters])
        controller = logger.Controller("COM9")
        module.instrument.assert_called_once_with("COM9", baudrate=38400)
        identity = controller.identity()
        self.assertEqual(identity, IDENTITY)
        self.assertEqual(logger.describe(identity, "COM9"),
                         "Bronkhorst DEPC PID-AGD (serial M1, tag PCS-PID, firmware V1.26e) on COM9; fluid Air; "
                         "range 0 to 100 mbar(g); pressure and setpoint in mbar(g), valve output in % of full scale.")
        pressure, setpoint, valve = controller.read()
        self.assertEqual((pressure, setpoint), (39.9974, 40.0))
        self.assertAlmostEqual(valve, 11.7118, places=3)
        self.assertEqual(instrument.read_parameters.call_count, 1)
        for name in ("writeParameter", "write_parameters", "write"):
            getattr(instrument, name).assert_not_called()

    def test_a_silent_or_invalid_answer_is_no_reading(self):
        for answer in ([{"status": 25, "data": None}],
                       [{"status": 0, "data": 40.0}, {"status": 4, "data": None}, {"status": 0, "data": 5}],
                       [{"status": 0, "data": float("nan")}, {"status": 0, "data": 40.0}, {"status": 0, "data": 5}]):
            with self.subTest(answer=answer):
                self.fake_propar(lambda _parameters, answer=answer: answer)
                with self.assertRaises(logger.NoAnswer):
                    logger.Controller("COM9").read()


class RecordTests(unittest.TestCase):
    def run_for(self, connect, seconds):
        """record() with a clock that only moves while it waits; returns (recorder, log, time)."""
        now = [100.0]
        recorder, log = MagicMock(), MagicMock()

        def sleep(duration):
            now[0] += duration
        logger.record(connect, recorder, lambda: now[0] >= 100 + seconds, log=log, sleep=sleep,
                      monotonic=lambda: now[0], clock=lambda: NOON + now[0] - 100)
        return recorder, log, now

    def controller(self, read):
        return types.SimpleNamespace(port="COM9", identity=MagicMock(return_value=IDENTITY), read=MagicMock(side_effect=read))

    def test_one_reading_per_second(self):
        controller = self.controller(lambda: (40.0, 40.0, 12.0))
        recorder, log, _now = self.run_for(lambda: controller, 5)
        self.assertEqual([call.args[0] for call in recorder.write.call_args_list],
                         [NOON + second for second in range(5)])
        recorder.describe.assert_called_once()
        self.assertEqual(recorder.describe.call_args.args[1], "mbar(g)")
        log.warning.assert_not_called()
        recorder.close.assert_called_once()

    def test_a_busy_port_is_logged_once_and_tried_again(self):
        controller = self.controller(lambda: (40.0, 40.0, 12.0))
        attempts = []

        def connect():
            attempts.append(1)
            if len(attempts) < 4:
                raise PermissionError("could not open port 'COM9': Access is denied")
            return controller
        recorder, log, _now = self.run_for(connect, 3 * logger.RETRY_S + 2)
        self.assertEqual(len(attempts), 4)
        log.warning.assert_called_once()
        self.assertIn("Access is denied", log.warning.call_args.args[1])
        self.assertTrue(recorder.write.called)
        self.assertEqual(log.info.call_args.args[0], "Readings resumed after %d failed attempt%s.")

    def test_after_a_silent_controller_it_is_identified_again_on_the_same_connection(self):
        outcomes = iter([(40.0, 40.0, 12.0), logger.NoAnswer("no answer"), logger.NoAnswer("no answer")])

        def read():
            outcome = next(outcomes, (41.0, 40.0, 13.0))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        controller = self.controller(read)
        connect = MagicMock(return_value=controller)
        recorder, log, _now = self.run_for(connect, 2 * logger.RETRY_S + 4)
        connect.assert_called_once()  # every propar connection would leave a thread running
        self.assertEqual(controller.identity.call_count, 3)
        log.warning.assert_called_once()
        self.assertEqual(recorder.write.call_args.args[1:], (41.0, 40.0, 13.0))

    def test_after_the_pc_slept_there_is_no_burst_of_readings(self):
        now = [0.0]
        sleeps = []

        def sleep(duration):
            # At the third reading's wait the PC sleeps for an hour.
            now[0] += 3600 if len(sleeps) == 4 else duration
            sleeps.append(duration)
        controller, recorder = self.controller(lambda: (40.0, 40.0, 12.0)), MagicMock()
        logger.record(lambda: controller, recorder, lambda: now[0] > 3610, log=MagicMock(), sleep=sleep,
                      monotonic=lambda: now[0], clock=lambda: now[0])
        stamps = [call.args[0] for call in recorder.write.call_args_list]
        self.assertLess(len(stamps), 20)
        self.assertGreaterEqual(min(np.diff(stamps)), 0.99)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_only_new_lines_are_read_and_unfinished_ones_wait(self):
        path = write_day(self.folder, NOON, 3)
        history = bl.History(hours=24)
        self.assertTrue(history.update(self.folder, NOON + 10))
        np.testing.assert_allclose(history.rows[:, 1], [40, 41, 42])
        self.assertEqual(history.unit, "mbar(g)")
        shown = history.rows
        self.assertFalse(history.update(self.folder, NOON + 10))
        with path.open("a", newline="") as handle:
            handle.write(bl.row_text(NOON + 3, 43, 40, 10)[:-5])
        self.assertFalse(history.update(self.folder, NOON + 10))
        with path.open("a", newline="") as handle:
            handle.write(bl.row_text(NOON + 3, 43, 40, 10)[-5:])
        self.assertTrue(history.update(self.folder, NOON + 10))
        np.testing.assert_allclose(history.rows[:, 1], [40, 41, 42, 43])
        self.assertEqual(len(shown), 3)  # what the chart already has never changes
        # What is older than the window goes; a shorter file is read from its start.
        self.assertTrue(history.update(self.folder, NOON + 86400 + 1))
        np.testing.assert_allclose(history.rows[:, 1], [41, 42, 43])
        path.unlink()
        write_day(self.folder, NOON, 1, pressure=7.0)
        self.assertTrue(history.update(self.folder, NOON + 10))
        np.testing.assert_allclose(history.rows[:, 1], [7.0])

    def test_midnight_a_changed_unit_and_a_clock_set_back(self):
        midnight = datetime(2026, 12, 1).timestamp()
        write_day(self.folder, midnight - 2, 2)
        write_day(self.folder, midnight, 2)
        history = bl.History()
        history.update(self.folder, midnight + 10)
        np.testing.assert_allclose(history.rows[:, 0], midnight + np.arange(-2, 2))
        with next(bl.day_paths(self.folder, datetime(2026, 12, 1))).open("a", newline="") as handle:
            handle.write(bl.row_text(midnight + 0.5, 99, 40, 10))
        history.update(self.folder, midnight + 10)
        self.assertTrue(np.all(np.diff(history.rows[:, 0]) >= 0))
        names = bl.day_paths(self.folder, datetime(2026, 12, 1))
        next(names)
        next(names).write_text(bl.header_text("test", "bar(g)") + bl.row_text(midnight + 5, 0.04, 0.04, 12))
        history.update(self.folder, midnight + 10)
        self.assertEqual((history.unit, history.rows.shape), ("bar(g)", (1, 4)))

    def test_a_whole_day_is_read_in_pieces(self):
        path = next(bl.day_paths(self.folder, datetime.fromtimestamp(NOON)))
        count = 40_000
        text = "".join(bl.row_text(NOON - count + index, 40, 40, 10) for index in range(count))
        path.write_text(bl.header_text("test", "mbar(g)") + text, newline="")
        pauses = []
        history = bl.History(pause=lambda: pauses.append(1))
        history.update(self.folder, NOON)
        self.assertEqual(len(history.rows), count)
        self.assertGreaterEqual(len(pauses), path.stat().st_size // bl.CHUNK_BYTES)


class SummaryTests(unittest.TestCase):
    def test_recording_stopped_silent_and_off(self):
        rows = np.array([[NOON, 39.9974, 40.0, 11.712]])
        normal = bl.summarize(rows, "mbar(g)", now=NOON + 2)
        self.assertEqual((normal.severity, normal.text),
                         (bl.NORMAL, "40.00 mbar(g) · set 40.00 mbar(g) · valve 11.7 %"))
        stale = bl.summarize(rows, "mbar(g)", now=NOON + 120)
        self.assertEqual(stale.severity, bl.PROBLEM)
        self.assertIn("NO NEW READING for 2 min", stale.text)
        off = bl.summarize(rows, "mbar(g)", now=NOON + 120, stopped_since=NOON)
        self.assertEqual((off.severity, off.text), (bl.INACTIVE, "Recording is switched off since 30 Nov 12:00"))
        self.assertEqual(bl.summarize(rows[:0], "", now=NOON).severity, bl.INACTIVE)


class SwitchTests(unittest.TestCase):
    """Start, stop, status and the watchdog, without starting a process."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {bl.FOLDER_ENV: str(self.folder)}))
        self.enterContext(patch.object(logger, "configure_logging"))
        self.enterContext(patch.object(logger, "task_state", return_value="not installed"))
        self.detached = self.enterContext(patch.object(logger, "start_detached"))

    def output(self, function):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            function()
        return text.getvalue()

    def test_a_second_copy_cannot_record(self):
        lock = logger.SingleInstance(logger.lock_path())
        self.assertTrue(lock.acquire())
        self.assertTrue(logger.is_running())
        with patch.object(logger, "record") as record:
            self.assertEqual(logger.run(), 0)
        record.assert_not_called()
        self.assertIn("running", self.output(logger.status))
        lock.release()
        self.assertFalse(logger.is_running())

    def test_switched_off_on_purpose_stays_off(self):
        self.assertIn("Recording is off", self.output(logger.stop))
        self.assertTrue(logger.stop_path().exists())
        logger.watchdog()
        with patch.object(logger, "record") as record:
            logger.run()
        record.assert_not_called()
        self.detached.assert_not_called()
        self.assertIn("switched off on purpose", self.output(logger.status))
        # Switching it on again removes the mark; the watchdog then starts it when it stops.
        write_day(self.folder / bl.DATA_NAME, time.time() + 1, 1)
        with patch.dict("sys.modules", {"propar": types.ModuleType("propar")}):
            text = self.output(logger.start)
        self.assertFalse(logger.stop_path().exists())
        self.assertEqual(self.detached.call_count, 1)
        self.assertIn("Last reading: 40.000 mbar(g)", text)
        logger.watchdog()
        self.assertEqual(self.detached.call_count, 2)

    def test_it_records_until_it_is_switched_off(self):
        def record(connect, recorder, stopped):
            self.assertIs(connect, logger.Controller)
            self.assertTrue(logger.is_running())
            self.assertFalse(stopped())
            logger.stop_path().write_text("off")
            self.assertTrue(stopped())
        with patch.object(logger, "record", side_effect=record), patch.object(logger, "lower_priority"):
            self.assertEqual(logger.run(), 0)
        self.assertFalse(logger.is_running())


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.now = time.time()

    def test_the_chart_shows_the_chosen_time_with_gaps_and_only_draws_while_visible(self):
        rows = np.array([[self.now - age, 40 + age / 1000, 40, 10] for age in (7200, 900, 100, 99, 98, 1)])
        panel = BronkhorstPanel()
        self.addCleanup(panel.deleteLater)
        panel.show_summary(bl.summarize(rows, "mbar(g)", now=self.now))
        self.assertEqual(len(panel.pressure_curve.xData if panel.pressure_curve.xData is not None else []), 0)
        panel.show()
        self.app.processEvents()
        x, y = panel.pressure_curve.xData, panel.pressure_curve.yData
        self.assertEqual(np.count_nonzero(np.isfinite(y)), 5)  # the last hour
        self.assertEqual(np.count_nonzero(np.isnan(y)), 2)  # two gaps
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertIn("valve 10.0 %", panel.summary_label.text())
        self.assertIn("mbar(g)", panel.pressure_plot.getAxis("left").labelText)
        for index, finite in ((0, 4), (3, 6)):
            panel.window_combo.setCurrentIndex(index)
            self.assertEqual(np.count_nonzero(np.isfinite(panel.valve_curve.yData)), finite)
            low, high = panel.valve_plot.viewRange()[0]
            self.assertAlmostEqual(high - low, panel.window_combo.currentData(), delta=1)
        panel.show_summary(bl.summarize(rows, "mbar(g)", now=self.now + 60))
        self.assertIn("NO NEW READING", panel.summary_label.text())
        self.assertIn("#b91c1c", panel.summary_label.styleSheet())
        panel.show_summary(bl.Summary(bl.INACTIVE, "No readings in the last 24 hours", ""))
        self.assertEqual(len(panel.pressure_curve.xData if panel.pressure_curve.xData is not None else []), 0)
        np.testing.assert_array_equal(with_gaps(rows[2:5]), rows[2:5])  # no gap, nothing added

    def test_the_worker_follows_the_files(self):
        data = self.folder / bl.DATA_NAME
        write_day(data, self.now - 3, 3)
        summaries = []
        worker = BronkhorstWorker(folder=self.folder, poll_s=0.1)
        worker.updated.connect(summaries.append, QtCore.Qt.ConnectionType.DirectConnection)
        worker.start(QtCore.QThread.Priority.LowPriority)
        try:
            deadline = time.monotonic() + 5
            while not summaries and time.monotonic() < deadline:
                QtTest.QTest.qWait(20)
            self.assertEqual((summaries[-1].severity, len(summaries[-1].rows)), (bl.NORMAL, 3))
            (self.folder / bl.STOP_NAME).write_text("off")
            while summaries[-1].severity != bl.INACTIVE and time.monotonic() < deadline:
                QtTest.QTest.qWait(20)
            self.assertIn("switched off", summaries[-1].text)
        finally:
            worker.stop()
            self.assertTrue(worker.wait(3000))


class DashboardTests(unittest.TestCase):
    def test_the_chart_is_next_to_the_helium_level_and_stops_with_the_dashboard(self):
        import test_dashboard_workflow as checks
        case = checks.DashboardWorkflowTests("test_live_never_autosaves_and_recorded_acquisition_still_saves")
        checks.DashboardWorkflowTests.setUpClass()
        case.setUp()
        try:
            dashboard = case.dashboard
            layout = dashboard.position_tab.panels_layout
            positions = [layout.indexOf(panel) for panel in (dashboard.levelmeter_panel, dashboard.bronkhorst_panel)]
            self.assertEqual(positions[1], positions[0] + 1)
            self.assertTrue(dashboard.bronkhorst_worker.isRunning())
            ended = []
            dashboard.bronkhorst_worker.finished.connect(lambda: ended.append(True))
            # It reads the test's folder, which is empty, never the real recording.
            case.wait_for(lambda: dashboard.bronkhorst_panel.summary is not None)
            self.assertEqual(dashboard.bronkhorst_panel.summary.severity, bl.INACTIVE)
            self.assertFalse(dashboard.measurement_active())  # no measurement waits for it
            case.close_dashboard()  # which also deletes the window and everything in it
            self.assertEqual(ended, [True])
        finally:
            case.doCleanups()


if __name__ == "__main__":
    unittest.main()
