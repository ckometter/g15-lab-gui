"""The gate currents of the Vector Map and Scalar Map: recorded at every point and shown on IV
channel pages, as the Dual-Gate sweep shows them (measurements/map_currents.py)."""
import math
import os
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import h5py
import numpy as np
from PyQt6 import QtCore, QtTest, QtWidgets

import test_dashboard_workflow as dashboard_checks
import theme
from dgs_gate_outputs import DacGateChannel, read_gate_point

VECTOR_TAB, SCALAR_TAB = 3, 4


class Channel:
    """A Keysight channel: its output switch, current and voltage."""

    def __init__(self, on=True, current=2e-9, voltage=0.5, error=None):
        self.on, self.current, self.voltage, self.error = on, current, voltage, error
        self.current_reads = 0

    def output(self):
        if self.error:
            raise self.error
        return self.on

    def measure_curr(self):
        self.current_reads += 1
        return self.current

    def measure_volt(self):
        return self.voltage


class ReadGatePointTests(unittest.TestCase):
    def test_a_keysight_gate_is_read_while_its_output_is_on_and_is_0_while_off(self):
        self.assertEqual(read_gate_point(Channel()), (2e-9, 0.5))
        off = Channel(on=False)
        self.assertEqual(read_gate_point(off), (0.0, 0.0))  # as the Dual-Gate sweep records it
        self.assertEqual(off.current_reads, 0)

    def test_a_current_there_is_nothing_to_read_with_is_nan_not_0_amps(self):
        for channel in (None, Channel(error=RuntimeError("VISA timeout"))):
            with self.subTest(channel=channel), patch("builtins.print") as log:
                current, voltage = read_gate_point(channel, "Map: gate V1")
                self.assertTrue(math.isnan(current))
                self.assertEqual(voltage, 0.0)
        log.assert_called_once()
        self.assertIn("Map: gate V1: could not be read (VISA timeout)", log.call_args.args[0])

    def test_a_dac_gate_gives_its_setpoint_and_no_current(self):
        dac_channel = types.SimpleNamespace(voltage=lambda: 0.25)
        gate = DacGateChannel(types.SimpleNamespace(dac=lambda number: dac_channel), 0, 1)
        current, voltage = read_gate_point(gate)
        self.assertTrue(math.isnan(current))
        self.assertEqual(voltage, 0.25)


def click_plot(plot, x, y):
    """A left click on ``plot`` at the data point (x, y), as the mouse makes it."""
    point = plot.mapFromScene(plot.getViewBox().mapViewToScene(QtCore.QPointF(x, y)))
    QtTest.QTest.mouseClick(plot.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=point)


class MapCurrentPageTests(unittest.TestCase):
    """The dashboard over simulated devices: a map over the scanner with Keysight CH1 on."""
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    setUp = dashboard_checks.DashboardWorkflowTests.setUp
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def scan(self, window, tab, x, y):
        """Run a map over the scanner: ``x`` and ``y`` are (start, end, points), in V."""
        self.dashboard.tab_widget.setCurrentIndex(tab)
        window.x_param_cb.setCurrentText("position X")
        window.y_param_cb.setCurrentText("position Y")
        for prefix, (start, end, points) in (("x", x), ("y", y)):
            getattr(window, f"{prefix}_start_spin").setValue(start)
            getattr(window, f"{prefix}_end_spin").setValue(end)
            getattr(window, f"{prefix}_pts_spin").setValue(points)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=60)
        self.assertTrue(window.data_measured_mask.all())

    def position_current(self):
        """CH1's current at the scanner's position, whoever reads it (the Gates panel polls too)."""
        voltages = self.station.piezo300._voltages
        return 1e-9 * ((voltages[1] - 10) + 10 * (voltages[2] - 19))

    def assert_first_pixel_at_first_point(self, image, x, y):
        """The image's first row and column are drawn at the scan's first Y and X."""
        center = image.mapToView(QtCore.QPointF(0.5, 0.5))
        self.assertLess(abs(center.x() - x[0]), abs(center.x() - x[-1]))
        self.assertLess(abs(center.y() - y[0]), abs(center.y() - y[-1]))

    def test_the_vector_map_records_and_shows_each_gate_current_on_its_iv_channel_page(self):
        window = self.dashboard.pl_map_window
        self.dashboard.resize(1600, 900)
        self.dashboard.show()
        smu = self.station.smu
        smu.ch1.output(True)  # CH2 stays off
        with patch.object(smu.ch1.measure_curr, "get", side_effect=self.position_current):
            self.scan(window, VECTOR_TAB, (10.0, 12.0, 3), (21.0, 19.0, 3))
        x, y = np.array([10.0, 11.0, 12.0]), np.array([21.0, 20.0, 19.0])
        expected = 1e-9 * ((x[None, :] - 10) + 10 * (y[:, None] - 19))
        np.testing.assert_allclose(window.data_current_ch1, expected, rtol=1e-9, atol=1e-18)
        np.testing.assert_array_equal(window.data_current_ch2, 0.0)  # off: 0 A, as the Dual-Gate sweep
        panel = window.right_panel
        self.assertEqual([panel.tabText(i) for i in range(panel.count())],
                         ["Optical signal", "IV channel 1", "IV channel 2"])
        first, second = window.current_pages
        np.testing.assert_allclose(first.image.image, expected, rtol=1e-9, atol=1e-18)
        self.assertTrue(first.image.isVisible() and second.image.isVisible())
        self.assertEqual(first.heatmap.getPlotItem().titleLabel.text, "V1 Current Heatmap")
        self.assertEqual(first.heatmap.getAxis("bottom").labelText, "position X")
        self.assertEqual(first.x_slice.getAxis("left").labelUnits, "A")
        # Y was scanned from 21 down to 19: its first row is drawn at the top, in both maps.
        self.assert_first_pixel_at_first_point(first.image, x, y)
        self.assert_first_pixel_at_first_point(window.map_img, x, y)
        # The crosshair starts at the first point; a click on the current map moves it.
        self.assertEqual((first.cross_v.value(), first.cross_h.value()), (10.0, 21.0))
        np.testing.assert_allclose(first.x_curve.yData, expected[0], rtol=1e-9, atol=1e-18)
        panel.setCurrentWidget(first)
        self.app.processEvents()
        click_plot(first.heatmap, 11.05, 19.95)
        self.assertAlmostEqual(first.cross_v.value(), 11.05, places=1)
        self.assertAlmostEqual(first.cross_h.value(), 19.95, places=1)
        np.testing.assert_allclose(first.x_curve.yData, expected[1], rtol=1e-9, atol=1e-18)  # at y = 20
        np.testing.assert_allclose(first.y_curve.yData, expected[:, 1], rtol=1e-9, atol=1e-18)  # at x = 11
        np.testing.assert_array_equal(first.y_curve.xData, y)
        self.assertEqual((window.cross_v.value(), window.cross_h.value()), (10.0, 21.0))  # the signal page's
        # View Control's squares sit where their plots are, on the signal page and on an IV page
        # (until 8 Dec 2026 the top-right square chose the bottom-left plot of the signal page).
        popup = window.view_control_popup
        squares = popup.findChildren(QtWidgets.QGridLayout)[0]

        def position(layout, widget):
            return layout.getItemPosition(layout.indexOf(widget))[:2]
        self.assertEqual([position(squares, square) for square in
                          (popup.btn_grid_A, popup.btn_grid_B, popup.btn_grid_C, popup.btn_grid_D)],
                         [(0, 0), (0, 1), (1, 0), (1, 1)])
        signal = window.map_plot.parentWidget().layout()
        self.assertEqual([position(signal, plot) for plot in
                          (window.map_plot, window.wl_vs_y_plot, window.wl_vs_x_plot, window.spectrum_plot)],
                         [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertEqual([position(first.layout(), plot) for plot in first.plots()], [(0, 0), (0, 1), (1, 0)])
        # Autoscale Now fits the plots of the page on show whose squares are checked.
        first.heatmap.setRange(xRange=(10.5, 11.0), yRange=(19.5, 20.0))
        window.map_plot.setRange(xRange=(10.5, 11.0), yRange=(19.5, 20.0))
        popup.btn_axis_both.setChecked(True)
        popup.btn_grid_B.setChecked(False)
        popup.btn_scale_now.click()
        self.assertTrue(all(first.heatmap.getViewBox().autoRangeEnabled()))
        self.assertTrue(all(first.x_slice.getViewBox().autoRangeEnabled()))  # bottom left: square C
        self.assertFalse(any(first.y_slice.getViewBox().autoRangeEnabled()))  # top right: B, unchecked
        self.assertFalse(any(window.map_plot.getViewBox().autoRangeEnabled()))
        with h5py.File(window.last_autosave_path, "r") as data:
            np.testing.assert_allclose(data["current_ch1"][()], expected, rtol=1e-9, atol=1e-18)
            np.testing.assert_array_equal(data["current_ch2"][()], 0.0)
        self.errors.assert_not_called()

    def test_the_scalar_map_says_when_a_gate_current_could_not_be_read(self):
        window = self.dashboard.scalar_map_window
        smu = self.station.smu
        smu.ch1.output(True)
        with patch.object(smu.ch1.measure_curr, "get", side_effect=RuntimeError("VISA timeout")):
            self.scan(window, SCALAR_TAB, (12.0, 10.0, 3), (20.0, 21.0, 2))
        self.assertTrue(np.isnan(window.data_current_ch1).all())  # not 0 A
        np.testing.assert_array_equal(window.data_current_ch2, 0.0)
        first, second = window.current_pages
        panel = window.right_panel
        self.assertEqual([panel.tabText(i) for i in range(panel.count())],
                         ["Power", "IV channel 1 (no current)", "IV channel 2"])
        self.assertEqual(first.heatmap.getPlotItem().titleLabel.text, "V1 Current Heatmap: no current readback")
        self.assertFalse(first.image.isVisible())
        self.assertTrue(second.image.isVisible())
        # The power map is [y, x]: 3 columns across X and 2 rows up Y, from the first point (until
        # 8 Dec 2026 it was drawn with X and Y swapped).
        self.assertEqual((window.map_img.width(), window.map_img.height()), (3, 2))
        self.assert_first_pixel_at_first_point(window.map_img, [12.0, 11.0, 10.0], [20.0, 21.0])
        self.assert_first_pixel_at_first_point(second.image, [12.0, 11.0, 10.0], [20.0, 21.0])
        # The next map that reads its currents shows them again.
        with patch.object(smu.ch1.measure_curr, "get", side_effect=self.position_current):
            self.scan(window, SCALAR_TAB, (10.0, 11.0, 2), (19.0, 19.0, 1))
        np.testing.assert_allclose(window.data_current_ch1, [[0.0, 1e-9]], rtol=1e-9, atol=1e-18)
        self.assertEqual(panel.tabText(1), "IV channel 1")
        self.assertEqual(first.heatmap.getPlotItem().titleLabel.text, "V1 Current Heatmap")
        self.assertTrue(first.image.isVisible())
        np.testing.assert_allclose(first.x_curve.yData, [0.0, 1e-9], rtol=1e-9, atol=1e-18)
        self.errors.assert_not_called()

    def test_the_iv_pages_follow_the_dark_theme(self):
        # The theme calls QWidget.window() on every widget: a page attribute of that name made the
        # switch fail half way, leaving the dashboard half dark (found before release, 8 Dec 2026).
        self.addCleanup(theme.set_mode, theme.LIGHT)
        theme.set_mode(theme.DARK)
        background = theme.token("plot_background", theme.DARK)
        for window in (self.dashboard.pl_map_window, self.dashboard.scalar_map_window):
            for page in window.current_pages:
                self.assertIs(page.window(), self.dashboard)
                for plot in page.plots():
                    self.assertEqual(plot.backgroundBrush().color().name().upper(), background)
        theme.set_mode(theme.LIGHT)
        for page in self.dashboard.scalar_map_window.current_pages:
            self.assertEqual(page.heatmap.backgroundBrush().color().name(), "#ffffff")


if __name__ == "__main__":
    unittest.main()
