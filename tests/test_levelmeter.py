"""Helium level on the dashboard: reading the level meter's file, states and the panel.

Synthetic files in temporary folders only; the real level-meter folder is never read.
"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import levelmeter_monitor as lm

NETCDF_FILL = 9.969209968386869e36


def write_level_file(folder, times, levels, fill_entries=0):
    """The level meter's layout: group main_data with timestamps, level (mm) and rate."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    times = list(times) + [NETCDF_FILL] * fill_entries
    levels = list(levels) + [NETCDF_FILL] * fill_entries
    with h5py.File(folder / lm.DATA_NAME, "w") as f:
        group = f.create_group("main_data")
        group.create_dataset("timestamps", data=np.array(times, dtype=float), maxshape=(None,))
        group.create_dataset("level", data=np.array(levels, dtype=float), maxshape=(None,)).attrs["units"] = "mm"
        group.create_dataset("rate", data=np.zeros(len(times)), maxshape=(None,))
    return folder / lm.DATA_NAME


def falling(now, hours, start_mm, rate_mm_per_h, step_min=10):
    times = now - np.arange(int(hours * 60 / step_min), -1, -1) * step_min * 60.0
    return times, start_mm + rate_mm_per_h * (times - times[0]) / 3600.0


def falling_helium(now, hours, start_mm, helium_per_h, step_min=10):
    """Readings up to ``now`` of a level losing ``helium_per_h`` middle-section mm an hour, through the dewar's shape."""
    times = now - np.arange(int(hours * 60 / step_min), -1, -1) * step_min * 60.0
    start = float(lm.amount(start_mm))
    return times, np.array([lm.level_from_amount(start - helium_per_h * (t - times[0]) / 3600.0) for t in times])


class LevelmeterFileTests(unittest.TestCase):
    def test_reads_a_copy_drops_fill_values_and_sorts(self):
        with tempfile.TemporaryDirectory() as folder:
            now = time.time()
            path = write_level_file(folder, [now - 600, now - 1200, now], [500.0, 510.0, 495.0], fill_entries=3)
            times, levels = lm.read_history(path)
        np.testing.assert_allclose(times, [now - 1200, now - 600, now])
        np.testing.assert_allclose(levels, [510.0, 500.0, 495.0])

    def test_trend_is_the_24_hour_linear_slope(self):
        now = time.time()
        times, levels = falling(now, 48, 600.0, -2.5)
        self.assertAlmostEqual(lm.trend(times, levels), -2.5, places=6)
        self.assertTrue(np.isnan(lm.trend(times[-1:], levels[-1:])))


class DewarShapeTests(unittest.TestCase):
    def test_level_falls_faster_in_the_neck_and_where_the_dewar_narrows(self):
        self.assertEqual([lm.speed(x) for x in (100, 250, 300, 400, 500, 680, 720)],
                         [4.5, 4.0, 15.0, 3.1, 1.0, 4.4, 5.3])
        # One middle-section mm of helium is 15 mm of level in the narrow band and 5.3 mm high in the neck.
        self.assertAlmostEqual(float(lm.amount(320) - lm.amount(305)), 1.0)
        self.assertAlmostEqual(float(lm.amount(500) - lm.amount(499)), 1.0)
        self.assertAlmostEqual(float(lm.amount(740) - lm.amount(734.7)), 1.0)

    def test_amount_and_level_convert_both_ways(self):
        levels = np.linspace(0.0, 760.0, 1521)
        amounts = lm.amount(levels)
        self.assertTrue(np.all(np.diff(amounts) > 0))
        np.testing.assert_allclose([lm.level_from_amount(a) for a in amounts], levels, atol=1e-9)
        self.assertEqual(lm.level_from_amount(-5.0), 0.0)

    def test_after_a_refill_the_rate_from_before_counts_but_at_least_the_typical_rate(self):
        now = time.time()
        after_t = now - np.arange(5, -1, -1) * 600.0
        after_l = np.linspace(752.0, 740.0, 6)                      # only neck readings since the refill
        fast_t, fast_l = falling(now - 7200, 30, 600.0, -5.0)       # middle section: 5 mm/h of helium
        rate, source = lm.helium_rate(np.r_[fast_t, after_t], np.r_[fast_l, after_l])
        self.assertAlmostEqual(rate, 5.0, places=6)
        self.assertIn("before the last refill", source)
        # Slower before the refill: use often rises after one, so the forecast assumes the typical rate.
        slow_t, slow_l = falling(now - 7200, 30, 400.0, -3.0)       # below 435 mm: about 1 mm/h of helium
        self.assertEqual(lm.helium_rate(np.r_[slow_t, after_t], np.r_[slow_l, after_l]),
                         (lm.TYPICAL_RATE, "the typical rate until the new one is measured"))
        self.assertEqual(lm.helium_rate(after_t, after_l), (lm.TYPICAL_RATE, "typical rate, too few recent readings"))

    def test_the_rate_before_a_refill_does_not_reach_across_the_refill_before_it(self):
        now = time.time()
        first_t, first_l = falling(now - 14 * 3600, 10, 500.0, -1.0)   # before refill A: slow
        second_t, second_l = falling(now - 7200, 10, 640.0, -5.0)      # refill A, then 5 mm/h for 10 h
        after_t = now - np.arange(5, -1, -1) * 600.0
        after_l = np.linspace(752.0, 740.0, 6)                         # refill B: neck readings only
        rate, source = lm.helium_rate(np.r_[first_t, second_t, after_t], np.r_[first_l, second_l, after_l])
        self.assertAlmostEqual(rate, 5.0, places=6)  # Only the 10 h between the refills.
        self.assertIn("before the last refill", source)

    def test_the_rate_is_the_median_fall_over_the_last_6_hours_through_the_dewars_shape(self):
        now = time.time()
        times, levels = falling_helium(now, 12, 360.0, 3.0)             # down through the narrow band
        self.assertLess(levels[-1], 295.0)
        rate, source = lm.helium_rate(times, levels)
        self.assertAlmostEqual(rate, 3.0, places=6)
        self.assertEqual(source, "measured over the last 6 h")

    def test_a_sudden_drop_barely_moves_the_rate(self):
        now = time.time()
        times, levels = falling_helium(now, 12, 600.0, 2.5)
        levels[times >= now - 3 * 3600] -= 30.0                           # 30 mm lost at once, 3 h ago
        self.assertLess(abs(lm.helium_rate(times, levels)[0] - 2.5), 0.15)

    def test_after_a_refill_the_measured_rate_takes_over_gradually(self):
        now = time.time()
        before_t, before_l = falling_helium(now - 4 * 3600, 30, 600.0, 5.0)
        after_t, after_l = falling_helium(now, 3, 747.0, 2.0)            # 3 h of readings below full scale
        rate, source = lm.helium_rate(np.r_[before_t, after_t], np.r_[before_l, after_l])
        self.assertAlmostEqual(rate, 0.5 * 2.0 + 0.5 * 5.0, places=6)     # half each after 3 h
        self.assertTrue(source.startswith("measured over 3 h since the refill"), source)
        after_t, after_l = falling_helium(now + 37 * 3600, 40, 747.0, 2.0)  # 40 h of readings: ~93 % measured
        rate, source = lm.helium_rate(np.r_[before_t, after_t], np.r_[before_l, after_l])
        self.assertAlmostEqual(rate, (40 * 2.0 + 3 * 5.0) / 43, places=6)
        self.assertEqual(source, "measured over the last 6 h")

    def test_the_rate_before_a_refill_leaves_out_the_transfer_set_up(self):
        now = time.time()
        before_t, before_l = falling_helium(now - 3600, 3.5, 600.0, 2.0)
        dip = before_t >= before_t[-1] - 1.5 * 3600
        before_l[dip] -= np.linspace(0.0, 40.0, np.count_nonzero(dip))   # setting up the transfer
        after_t = now - np.arange(5, -1, -1) * 600.0
        after_l = np.full(after_t.size, 751.9)                              # the sensor at full scale
        rate, source = lm.helium_rate(np.r_[before_t, after_t], np.r_[before_l, after_l])
        # 2.0 measured before the dip, so the typical rate; with the dip the median would be ~6.4.
        self.assertEqual((rate, source), (lm.TYPICAL_RATE, "the typical rate until the new one is measured"))


class LevelmeterStateTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()

    def summary(self, rate=-1.0, start=600.0, age_min=2.0, **options):
        times, levels = falling(self.now - age_min * 60, 30, start, rate)
        return lm.summarize(times, levels, now=self.now, folder="C:/levelmeter", **options)

    def test_normal_reading_shows_level_trend_and_age(self):
        summary = self.summary()
        self.assertEqual(summary.severity, lm.NORMAL)
        self.assertRegex(summary.text, r"^LHe 570 mm · -1\.0 mm/h · 2 min ago$")
        self.assertIn("Levelmeter-Stop.bat", summary.detail)

    def test_falling_toward_the_threshold_within_a_day_needs_attention(self):
        # 570 -> 450 mm at 4 mm/h in the middle section; below 435 mm it will fall 3-15x faster.
        summary = self.summary(rate=-4.0, start=570.0)
        self.assertEqual(summary.severity, lm.ATTENTION)
        self.assertIn("230 mm in ~", summary.text)
        self.assertAlmostEqual(summary.hours_to_low, lm.hours_until(summary.latest_level, 230.0, 4.0), places=3)
        self.assertLess(summary.hours_to_low, (summary.latest_level - 230.0) / 4.0 - 20)  # sooner than a straight line
        self.assertIn("allows for the dewar's shape", summary.detail)

    def test_the_detail_says_when_the_level_is_in_the_narrow_band_or_the_neck(self):
        times, levels = falling_helium(self.now - 120, 2, 330.0, 2.0)    # from 330 mm into the narrow band
        summary = lm.summarize(times, levels, now=self.now)
        self.assertTrue(295.0 <= summary.latest_level < 320.0)
        self.assertAlmostEqual(summary.falling, 2.0 * 15.0, places=6)
        self.assertIn("in the narrow band, slower below 295 mm", summary.detail)
        times, levels = falling_helium(self.now - 120, 2, 720.0, 2.0)
        self.assertIn("in the neck, slower below 650 mm", lm.summarize(times, levels, now=self.now).detail)

    def test_below_the_threshold_is_low(self):
        summary = self.summary(rate=-1.0, start=250.0)
        self.assertEqual(summary.severity, lm.ATTENTION)
        self.assertIn("LOW", summary.text)

    def test_no_new_reading_for_30_minutes_is_a_problem(self):
        summary = self.summary(age_min=45)
        self.assertEqual(summary.severity, lm.PROBLEM)
        self.assertIn("NO NEW READING for 45 min", summary.text)

    def test_about_zero_mm_means_meter_off_or_empty(self):
        times = self.now - np.arange(5)[::-1] * 600.0
        summary = lm.summarize(times, np.full(5, -1.0), now=self.now)
        self.assertEqual(summary.severity, lm.PROBLEM)
        self.assertIn("meter off or dewar empty", summary.text)

    def test_switched_off_on_purpose_is_grey_even_when_stale(self):
        summary = self.summary(age_min=300, stopped_since=self.now - 3600 * 5)
        self.assertEqual(summary.severity, lm.INACTIVE)
        self.assertIn("level meter OFF since", summary.text)

    def test_no_data_is_shown_without_an_alarm(self):
        summary = lm.summarize([], [], now=self.now, error="FileNotFoundError: no file")
        self.assertEqual(summary.severity, lm.INACTIVE)
        self.assertEqual(summary.text, "LHe: no level-meter data")
        self.assertIn("FileNotFoundError", summary.detail)

    def test_history_keeps_14_days(self):
        times, levels = falling(self.now, 20 * 24, 700.0, -0.5)
        summary = lm.summarize(times, levels, now=self.now)
        self.assertGreaterEqual(summary.times[0], self.now - 14 * 86400 - 1)


try:
    import test_dashboard_workflow as dashboard_checks
except Exception:  # pragma: no cover - GUI dependencies missing
    dashboard_checks = None


@unittest.skipIf(dashboard_checks is None, "Qt dashboard dependencies are unavailable")
class LevelmeterDashboardTests(unittest.TestCase):
    if dashboard_checks is not None:
        setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
        setUp = dashboard_checks.DashboardWorkflowTests.setUp
        close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
        wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def test_worker_reads_the_folder_and_follows_stop_and_new_readings(self):
        from measurements.levelmeter_panel import LevelmeterWorker
        folder = self.directory / "levelmeter_worker"
        now = time.time()
        write_level_file(folder, *falling(now - 60, 30, 600.0, -1.0))
        received = []
        worker = LevelmeterWorker(folder=folder, poll_s=0.1)
        worker.updated.connect(received.append)
        worker.start()
        self.addCleanup(lambda: (worker.stop(), worker.wait(3000)))
        self.wait_for(lambda: received and received[-1].severity == lm.NORMAL)
        (folder / lm.STOP_NAME).write_text("stopped", encoding="utf-8")
        self.wait_for(lambda: received[-1].severity == lm.INACTIVE)
        (folder / lm.STOP_NAME).unlink()
        write_level_file(folder, *falling(now, 30, 200.0, -1.0))  # a new file: re-read
        self.wait_for(lambda: "LOW" in received[-1].text)

    def test_status_bar_and_dashboard_panel_show_the_level(self):
        from measurements.levelmeter_panel import with_gaps
        # The fixture points the dashboard at a missing folder: grey, no alarm.
        self.wait_for(lambda: "no level-meter data" in self.dashboard.levelmeter_label.text())
        now = time.time()
        times, levels = falling(now - 120, 30, 600.0, -1.0)
        summary = lm.summarize(np.r_[times - 5 * 86400, times], np.r_[levels + 100, levels], now=now)
        self.dashboard.on_levelmeter_update(summary)
        self.assertTrue(self.dashboard.levelmeter_label.text().startswith("LHe 570 mm"))
        self.assertIn("Click to show", self.dashboard.levelmeter_label.toolTip())
        panel = self.dashboard.levelmeter_panel
        x, y = panel.history_curve.getData()
        self.assertEqual(np.count_nonzero(np.isnan(y)), 1)  # the 5-day outage is drawn as a break
        self.assertEqual(np.count_nonzero(np.isfinite(y)), summary.times.size)
        self.assertGreater(panel.fit_curve.getData()[0].size, 2)
        self.assertIn("-1.00 mm/h", panel.trend_plot.plotItem.titleLabel.text)
        np.testing.assert_array_equal(with_gaps([0.0, 600.0], [1.0, 2.0])[1], [1.0, 2.0])
        stale = lm.summarize(times, levels, now=now + 3600)
        self.dashboard.on_levelmeter_update(stale)
        self.assertEqual(self.dashboard.levelmeter_label.severity, lm.PROBLEM)
        self.assertIn("background-color", self.dashboard.levelmeter_label.styleSheet())

    def test_clicking_the_status_shows_the_dashboard_tab(self):
        self.dashboard.tab_widget.setCurrentIndex(0)
        self.dashboard.levelmeter_label.clicked.emit()
        self.assertEqual(self.dashboard.tab_widget.currentIndex(), 5)
        self.assertIn(self.dashboard.levelmeter_panel, self.dashboard.position_tab.findChildren(type(self.dashboard.levelmeter_panel)))

    def test_closing_the_dashboard_stops_the_reader(self):
        worker = self.dashboard.levelmeter_worker
        self.assertTrue(worker.isRunning())
        ended = []
        worker.finished.connect(lambda: ended.append(True))
        self.close_dashboard()  # which also deletes the window and everything in it
        self.assertEqual(ended, [True])
        self.station = dashboard_checks.Station()
        self.dashboard = dashboard_checks.LabMainWindow(self.station)


if __name__ == "__main__":
    unittest.main()
