"""The light and dark themes (theme.py) and the dashboard's Dark theme switch.

Simulated devices and temporary folders only; every test returns to the light theme, and the
saved choice goes to a temporary folder, never to gui_preferences.json next to the code.
"""
import contextlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets
import pyqtgraph as pg

import theme
from window_helpers import close_window, dispose

MEASUREMENT_MODULES = ("single_spectra_gui", "Dual_gate_sweep_gui", "B_V_sweep_gui", "photoluminescence_map_gui",
                       "scalar_map_gui", "polarization_control_gui", "position_dgs_gui", "gate_map_gui",
                       "capacitance_gui", "transport_gui")


def rgb(color):
    color = QtGui.QColor(color)
    return color.red(), color.green(), color.blue()


def contrast(first, second):
    return theme.contrast(rgb(first), rgb(second))


def is_dark(color):
    return QtGui.QColor(color).lightnessF() < 0.3


def is_light(color):
    return QtGui.QColor(color).lightnessF() > 0.6


def hue_difference(first, second):
    a, b = QtGui.QColor(first).hsvHue(), QtGui.QColor(second).hsvHue()
    return min(abs(a - b), 360 - abs(a - b))


def dark(name):
    return theme.token(name, theme.DARK)


class ColourTests(unittest.TestCase):
    """Colours written for the light theme, as the dark theme shows them."""

    def test_light_theme_is_the_stylesheet_as_before(self):
        light = theme.stylesheet(theme.LIGHT)
        self.assertEqual(light, theme.SCIENTIFIC_THEME_QSS)
        self.assertIn("QWidget {\n    background-color: #FFFFFF;\n    color: #0F172A;", light)
        self.assertNotIn("QToolTip", light)  # the light theme leaves these to Windows, as before
        shown = theme.stylesheet(theme.DARK)
        self.assertIn(f"QWidget {{\n    background-color: {dark('window')};\n    color: {dark('text')};", shown)
        for part in ("QToolTip", "QMenu", "QHeaderView::section", "QDockWidget::title"):
            self.assertIn(part, shown)
        self.assertEqual(theme.translate(theme.SCIENTIFIC_THEME_QSS, theme.DARK), shown)

    def test_light_theme_changes_nothing(self):
        sheet = "color: #b91c1c; background: #fef3c7; border: 1px solid #f59e0b;"
        self.assertEqual(theme.translate(sheet, theme.LIGHT), sheet)
        self.assertEqual(theme.adapt("#b91c1c", "text", theme.LIGHT), "#b91c1c")
        html = "<span style='color:#b91c1c'>x</span>"
        self.assertEqual(theme.translate_html(html, theme.LIGHT), html)

    def test_errors_warnings_ok_and_simulated_keep_their_hue_and_are_readable(self):
        window = dark("window")
        for light in ("#b91c1c", "#dc2626", "#b45309", "#92400e", "#059669", "#047857", "#7c3aed", "#1d4ed8"):
            with self.subTest(light=light):
                shown = theme.adapt(light, "text", theme.DARK)
                self.assertGreaterEqual(contrast(shown, window), 4.5)
                self.assertLess(contrast(light, window), contrast(shown, window))
                self.assertLessEqual(hue_difference(shown, light), 25)
        self.assertEqual(theme.adapt("#b91c1c", "text", theme.DARK), dark("error"))
        self.assertEqual(theme.adapt("#b45309", "text", theme.DARK), dark("warning"))
        self.assertEqual(theme.adapt("#059669", "text", theme.DARK), dark("ok"))
        self.assertEqual(theme.adapt("#7c3aed", "text", theme.DARK), dark("simulated"))

    def test_dark_text_turns_light_and_light_surfaces_turn_dark(self):
        for light in ("#000000", "#0F172A", "#1e293b", "#334155", "#475569", "#64748b", "#555555"):
            with self.subTest(light=light):
                shown = theme.adapt(light, "text", theme.DARK)
                self.assertGreaterEqual(contrast(shown, dark("window")), 4.5)
        for light in ("#ffffff", "#F8FAFC", "#f1f5f9", "#E2E8F0", "#eeeeee", "#fef3c7", "#fef2f2"):
            with self.subTest(light=light):
                self.assertTrue(is_dark(theme.adapt(light, "surface", theme.DARK)))
        sheet = theme.translate("color: #0F172A; background-color: #F8FAFC; border: 1px solid #CBD5E1;", theme.DARK)
        self.assertEqual(sheet, f"color: {dark('text')}; background-color: {dark('pane')}; "
                                f"border: 1px solid {dark('border')};")

    def test_coloured_buttons_keep_their_colours(self):
        for sheet in ("background-color: #10b981; color: white;", "background-color: #3b82f6; color: #FFFFFF;",
                      "background: #FBBF24; color: #0F172A;"):
            with self.subTest(sheet=sheet):
                self.assertEqual(theme.translate(sheet, theme.DARK), sheet)
        # Black and dark grey buttons stay dark but stand out from the dark window; white text stays.
        shown = theme.translate("background-color: #000000; color: white; font-weight: bold;", theme.DARK)
        background = shown.split("background-color:")[1].split(";")[0].strip()
        self.assertTrue(is_dark(background))
        self.assertGreater(QtGui.QColor(background).lightnessF(), QtGui.QColor(dark("window")).lightnessF())
        self.assertIn("color: white;", shown)

    def test_rule_blocks_comments_alpha_and_gradients(self):
        shown = theme.translate("QPushButton { color: #000000; } /* hover */ QPushButton:hover { "
                                "background-color: #eeeeee; }", theme.DARK)
        self.assertIn("/* hover */ QPushButton:hover {", shown)
        self.assertNotIn("#000000", shown)
        self.assertNotIn("#eeeeee", shown)
        self.assertEqual(theme.translate("background-color: rgba(16, 185, 129, 40); color: #047857;", theme.DARK),
                         f"background-color: rgba(16, 185, 129, 40); color: {dark('ok_dark')};")
        gradient = theme.translate("background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #FFFFFF, "
                                   "stop:1 #F1F5F9);", theme.DARK)
        self.assertEqual(gradient, f"background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {dark('window')}, "
                                   f"stop:1 {dark('raised')});")

    def test_the_amber_note_box_stays_amber(self):
        from measurements.setup_window import NOTE_STYLE
        shown = theme.translate(NOTE_STYLE, theme.DARK)
        for name in ("note_background", "note_text", "note_border"):
            self.assertIn(dark(name), shown)
        self.assertGreaterEqual(contrast(dark("note_text"), dark("note_background")), 7)
        self.assertLessEqual(hue_difference(dark("note_background"), "#fef3c7"), 15)

    def test_rich_label_text(self):
        html = "<span style='color:#b91c1c'><b>Blocked:</b> no</span> | <font color=#7c3aed>SIM</font>"
        shown = theme.translate_html(html, theme.DARK)
        self.assertEqual(shown, f"<span style='color:{dark('error')}'><b>Blocked:</b> no</span> | "
                                f"<font color={dark('simulated')}>SIM</font>")

    def test_plot_colours(self):
        background = dark("plot_background")
        self.assertTrue(is_dark(background))
        self.assertEqual(theme.adapt(QtGui.QColor("#ffffff"), "plot_surface", theme.DARK).name().upper(), background)
        for light in ("#000000", "#1e293b", "#4f46e5", "#1769aa", "#2563eb", "#10b981", "#d97706"):
            with self.subTest(light=light):
                shown = theme.adapt(QtGui.QColor(light), "plot_line", theme.DARK)
                self.assertGreaterEqual(contrast(shown, background), 3.5)
        # Lines that show well already keep their colour, so a legend still matches.
        self.assertEqual(theme.adapt(QtGui.QColor("#10b981"), "plot_line", theme.DARK).name(), "#10b981")


class SavedChoiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_no_file_or_an_unreadable_one_is_light(self):
        self.assertEqual(theme.saved_mode(self.directory), theme.LIGHT)
        (self.directory / theme.PREFERENCES_FILENAME).write_text("{not json", encoding="utf-8")
        self.assertEqual(theme.saved_mode(self.directory), theme.LIGHT)
        (self.directory / theme.PREFERENCES_FILENAME).write_text('["dark"]', encoding="utf-8")
        self.assertEqual(theme.saved_mode(self.directory), theme.LIGHT)

    def test_the_choice_is_kept_with_other_entries(self):
        path = self.directory / theme.PREFERENCES_FILENAME
        path.write_text(json.dumps({"other": 1}), encoding="utf-8")
        theme.save_mode(theme.DARK, self.directory)
        self.assertEqual(theme.saved_mode(self.directory), theme.DARK)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"other": 1, "theme": "dark"})
        theme.save_mode(theme.LIGHT, self.directory)
        self.assertEqual(theme.saved_mode(self.directory), theme.LIGHT)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), [theme.PREFERENCES_FILENAME])
        with self.assertRaises(ValueError):
            theme.save_mode("blue", self.directory)


class WidgetTests(unittest.TestCase):
    """Widgets and plots made for the light theme, switched while they exist."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.addCleanup(theme.set_mode, theme.LIGHT)

    def test_stylesheets_switch_and_still_read_as_set(self):
        before = QtWidgets.QLabel("before")
        before.setStyleSheet("color: #0F172A;")
        theme.set_mode(theme.DARK)
        after = QtWidgets.QLabel("after")
        after.setStyleSheet("color: #b91c1c; font-weight: bold;")
        for label, source, shown in ((before, "color: #0F172A;", f"color: {dark('text')};"),
                                     (after, "color: #b91c1c; font-weight: bold;",
                                      f"color: {dark('error')}; font-weight: bold;")):
            self.assertEqual(label.styleSheet(), source)
            self.assertEqual(theme.shown_style_sheet(label), shown)
        theme.set_mode(theme.LIGHT)
        for label in (before, after):
            self.assertEqual(theme.shown_style_sheet(label), label.styleSheet())
        self.assertEqual(after.styleSheet(), "color: #b91c1c; font-weight: bold;")

    def test_rich_label_text_switches_and_reads_as_set(self):
        label = QtWidgets.QLabel()
        html = "<span style='color:#b91c1c'>Blocked</span>"
        label.setText(html)
        theme.set_mode(theme.DARK)
        self.assertEqual(label.text(), html)
        self.assertEqual(theme.shown_text(label), f"<span style='color:{dark('error')}'>Blocked</span>")
        later = QtWidgets.QLabel()
        later.setText(html)  # set while the dark theme is on
        self.assertEqual((later.text(), theme.shown_text(later)), (html, theme.shown_text(label)))
        theme.set_mode(theme.LIGHT)
        self.assertEqual((theme.shown_text(label), theme.shown_text(later)), (html, html))

    def test_a_window_closed_for_good_is_not_restyled(self):
        # Every window a program closed stays in memory while something refers to it. Restyling
        # them all at every switch made the test suite take 7 hours instead of 10 minutes.
        windows = {name: QtWidgets.QWidget() for name in ("open", "closed")}
        labels = {}
        for name, window in windows.items():
            self.addCleanup(window.deleteLater)
            window.setStyleSheet("color: #1e293b;")
            labels[name] = QtWidgets.QLabel("text", window)
            labels[name].setStyleSheet("color: #1e293b;")
        theme.forget(windows["closed"])
        with patch.object(theme, "_restyle", wraps=theme._restyle) as restyle:
            theme.set_mode(theme.DARK)
        restyled = [call.args[0] for call in restyle.call_args_list]
        for name in windows:
            for widget in (windows[name], labels[name]):
                with self.subTest(window=name, widget=type(widget).__name__):
                    self.assertEqual(widget in restyled, name == "open")
        self.assertNotEqual(theme.shown_style_sheet(labels["open"]), "color: #1e293b;")
        self.assertEqual(theme.shown_style_sheet(labels["closed"]), "color: #1e293b;")

    def test_a_fixed_window_keeps_its_own_dark_look(self):
        from device_manager_theme import DEVICE_MANAGER_QSS
        manager = QtWidgets.QMainWindow()
        theme.set_mode(theme.DARK)
        manager.setStyleSheet(DEVICE_MANAGER_QSS)  # built while the dark theme is on
        label = QtWidgets.QLabel("ready", manager)
        theme.keep_fixed(manager)
        label.setStyleSheet("color: #62d6a3;")
        self.assertEqual(theme.shown_style_sheet(manager), DEVICE_MANAGER_QSS)
        self.assertEqual(theme.shown_style_sheet(label), "color: #62d6a3;")
        theme.set_mode(theme.LIGHT)
        theme.set_mode(theme.DARK)
        self.assertEqual(theme.shown_style_sheet(manager), DEVICE_MANAGER_QSS)

    def test_plots_switch_and_switch_back(self):
        plot = pg.PlotWidget(title="Spectrum")
        plot.setBackground("#ffffff")
        for side in ("left", "bottom"):
            plot.getAxis(side).setPen(pg.mkPen("#334155"))
            plot.getAxis(side).setTextPen(pg.mkPen("#334155"))
        plot.setLabel("bottom", "Energy", units="eV")
        curve = plot.plot([0, 1], [0, 1], pen=pg.mkPen("#000000", width=2))
        cross = pg.InfiniteLine(angle=90, pen=pg.mkPen("#4f46e5", width=2))
        plot.addItem(cross)
        theme.set_mode(theme.DARK)
        self.assertEqual(plot.backgroundBrush().color().name().upper(), dark("plot_background"))
        self.assertEqual(plot.getAxis("left").pen().color().name().upper(), dark("plot_axis"))
        self.assertEqual(plot.getAxis("bottom").textPen().color().name().upper(), dark("plot_axis_text"))
        self.assertIn(dark("plot_axis_text").lower(), plot.getAxis("bottom").label.toHtml().lower())
        self.assertIn(dark("plot_text")[1:].lower(), plot.getPlotItem().titleLabel.item.toHtml().lower())
        self.assertTrue(is_light(curve.opts["pen"].color()))
        self.assertEqual(curve.opts["pen"].width(), 2)
        self.assertGreaterEqual(contrast(cross.pen.color(), dark("plot_background")), 3.5)
        theme.set_mode(theme.LIGHT)
        self.assertEqual(plot.backgroundBrush().color().name(), "#ffffff")
        self.assertEqual(plot.getAxis("left").pen().color().name(), "#334155")
        self.assertEqual(plot.getAxis("bottom").textPen().color().name(), "#334155")
        self.assertEqual(pg.mkPen(curve.opts["pen"]).color().name(), "#000000")
        self.assertEqual(cross.pen.color().name(), "#4f46e5")

    def test_a_plot_made_while_dark_follows_after_restyle(self):
        theme.set_mode(theme.DARK)
        plot = pg.PlotWidget()
        plot.setBackground("w")  # as the tabs draw their plots
        theme.restyle_plots(plot)
        self.assertEqual(plot.backgroundBrush().color().name().upper(), dark("plot_background"))
        theme.set_mode(theme.LIGHT)
        self.assertEqual(plot.backgroundBrush().color().name(), "#ffffff")


class DashboardThemeTests(unittest.TestCase):
    """The Dark theme switch in the dashboard's top bar, on the real dashboard (simulated)."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        self.addCleanup(theme.set_mode, theme.LIGHT)
        self.directory = Path(self.context.enter_context(tempfile.TemporaryDirectory()))
        (self.directory / "value_storage").write_text(json.dumps({
            "shared": {"exposure_time": 0.01, "settling_time": 0.0}, "single_spectra": {"num_spectra": 2}}))
        for name in MEASUREMENT_MODULES:
            module = importlib.import_module("measurements." + name)
            self.context.enter_context(patch.object(module, "parent_dir", str(self.directory)))
        from measurements.position_tab import PositionTab
        import measurement_setup as ms
        self.context.enter_context(patch.object(PositionTab, "save_storage"))
        for target in ("pyvisa.ResourceManager", "socket.create_connection", "Pyro4.Proxy"):
            self.context.enter_context(patch(target, side_effect=AssertionError("Device access in a theme test")))
        self.context.enter_context(patch.dict(os.environ, {"G15_LEVELMETER_DIR": str(self.directory / "levelmeter"),
                                                           "G15_BRONKHORST_DIR": str(self.directory / "bronkhorst")}))
        self.context.enter_context(patch.object(QtWidgets.QMessageBox, "critical"))
        self.context.enter_context(patch.object(QtWidgets.QMessageBox, "information"))
        self.context.enter_context(patch.object(ms, "CODE_DIR", self.directory))
        self.context.enter_context(patch.object(theme, "CODE_DIR", self.directory))

    def build(self):
        from qcodes.station import Station
        from lab_gui import LabMainWindow
        station = Station()
        dashboard = LabMainWindow(station)
        self.addCleanup(self.close, dashboard, station)
        self.app.processEvents()
        return dashboard

    def close(self, dashboard, station):
        close_window(dashboard)
        for component in list(station.components.values()):
            component.close()
        dispose(dashboard)

    def assert_dark(self, dashboard):
        self.assertEqual(theme.shown_style_sheet(dashboard), theme.stylesheet(theme.DARK))
        plot = dashboard.dual_window.gatemap_win
        self.assertEqual(plot.backgroundBrush().color().name().upper(), dark("plot_background"))
        self.assertEqual(plot.getAxis("left").pen().color().name().upper(), dark("plot_axis"))
        # A tab's own inline colour: the purple "simulated" label keeps its meaning.
        label = dashboard.simulation_label
        self.assertEqual(label.styleSheet(), "color: #7c3aed; font-weight: bold;")
        self.assertEqual(theme.shown_style_sheet(label), f"color: {dark('simulated')}; font-weight: bold;")
        # A plain label of a tab inherits light text from the dashboard's dark stylesheet.
        tab_label = next(label for label in dashboard.tab_widget.widget(1).findChildren(QtWidgets.QLabel)
                         if label.text() and not label.styleSheet())
        tab_label.ensurePolished()
        self.assertTrue(is_light(tab_label.palette().color(QtGui.QPalette.ColorRole.WindowText)))

    def test_switch_in_the_top_bar_turns_everything_dark_saves_and_switches_back(self):
        dashboard = self.build()
        switch = dashboard.theme_switch
        self.assertIsInstance(switch, QtWidgets.QCheckBox)
        self.assertEqual(dashboard.toolBarArea(dashboard.theme_toolbar), QtCore.Qt.ToolBarArea.TopToolBarArea)
        self.assertFalse(switch.isChecked())
        self.assertEqual(theme.mode(), theme.LIGHT)
        self.assertIn("next start", switch.toolTip())
        self.assertEqual(theme.shown_style_sheet(dashboard), theme.SCIENTIFIC_THEME_QSS)

        switch.click()
        self.assertEqual(theme.mode(), theme.DARK)
        self.assertEqual(theme.saved_mode(), theme.DARK)
        self.assertEqual(json.loads((self.directory / theme.PREFERENCES_FILENAME).read_text())["theme"], "dark")
        self.assert_dark(dashboard)

        switch.click()
        self.assertEqual(theme.mode(), theme.LIGHT)
        self.assertEqual(theme.saved_mode(), theme.LIGHT)
        self.assertEqual(theme.shown_style_sheet(dashboard), theme.SCIENTIFIC_THEME_QSS)
        self.assertEqual(theme.shown_style_sheet(dashboard.simulation_label), "color: #7c3aed; font-weight: bold;")
        self.assertEqual(dashboard.dual_window.gatemap_win.backgroundBrush().color().name(), "#ffffff")

    def test_setup_window_and_queue_take_the_dark_colours(self):
        import measurement_setup as ms
        from measurements.setup_window import MeasurementSetupDialog
        dashboard = self.build()
        dashboard.theme_switch.click()
        setup = ms.current() or ms.load_setup(self.directory)[0]
        dialog = MeasurementSetupDialog(setup, parent=dashboard, note="Check the limits.", setpoints={"smu:1": 5.0})
        self.addCleanup(dialog.deleteLater)
        dialog.ensurePolished()
        self.assertTrue(is_dark(dialog.palette().color(QtGui.QPalette.ColorRole.Window)))
        note = theme.shown_style_sheet(dialog.note_label)
        self.assertIn(dark("note_background"), note)
        self.assertIn(dark("note_text"), note)
        self.assertIn(dark("error"), theme.shown_style_sheet(dialog.now_labels["smu:1"]))  # +5 V is beyond +1 V
        dialog.reject()
        # The queue panel's state colours follow the theme in use.
        panel = dashboard.queue_panel
        self.assertEqual(theme.adapt(panel.COLORS["problem"]), dark("warning"))

    def test_saved_dark_theme_comes_back_after_a_restart(self):
        theme.save_mode(theme.DARK)
        theme.set_mode(theme.saved_mode())  # as lab_gui.main starts
        dashboard = self.build()
        self.assertTrue(dashboard.theme_switch.isChecked())
        self.assert_dark(dashboard)


class DataPlotterThemeTests(unittest.TestCase):
    """The Data plotter starts with the dashboard's saved theme and follows a later switch."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        self.addCleanup(theme.set_mode, theme.LIGHT)
        self.directory = Path(self.context.enter_context(tempfile.TemporaryDirectory()))
        (self.directory / "value_storage").write_text(json.dumps({
            "shared": {"exposure_time": 0.01, "settling_time": 0.0}, "single_spectra": {"num_spectra": 2}}))
        for name in MEASUREMENT_MODULES:
            module = importlib.import_module("measurements." + name)
            self.context.enter_context(patch.object(module, "parent_dir", str(self.directory)))
        for target in ("pyvisa.ResourceManager", "socket.create_connection", "Pyro4.Proxy"):
            self.context.enter_context(patch(target, side_effect=AssertionError("Device access in a theme test")))
        for name in ("warning", "critical", "information"):
            self.context.enter_context(patch.object(QtWidgets.QMessageBox, name))
        self.preferences = Path(self.context.enter_context(tempfile.TemporaryDirectory()))
        self.context.enter_context(patch.object(theme, "CODE_DIR", self.preferences))

    def wait_for(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(predicate())

    def test_starts_with_the_saved_theme_and_follows_the_dashboard(self):
        import data_plotter
        theme.save_mode(theme.DARK)
        theme.set_mode(theme.saved_mode())  # as data_plotter.main starts
        station = data_plotter.simulated_station()
        viewer = data_plotter.DataPlotterWindow(station, start=self.directory)

        def close():
            self.wait_for(lambda: not viewer.busy())
            close_window(viewer)
            for component in list(station.components.values()):
                component.close()
            dispose(viewer)
        self.addCleanup(close)
        theme.SavedModeFollower(parent=viewer)
        self.assertEqual(theme.shown_style_sheet(viewer), theme.stylesheet(theme.DARK))
        plot = viewer.dual_window.gatemap_win
        self.assertEqual(plot.backgroundBrush().color().name().upper(), dark("plot_background"))
        theme.save_mode(theme.LIGHT)  # the dashboard's switch, in another program
        self.wait_for(lambda: theme.mode() == theme.LIGHT)
        self.assertEqual(plot.backgroundBrush().color().name(), "#ffffff")
        self.assertEqual(theme.shown_style_sheet(viewer), theme.SCIENTIFIC_THEME_QSS)


if __name__ == "__main__":
    unittest.main()
