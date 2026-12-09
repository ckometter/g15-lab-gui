"""Transport and Capacitance show the current of every electrode on a Keysight output (since
4 Dec 2026): on their Electrode currents page, and in the live readout during a run. A uVoltDAQ
DAC cannot measure current; the page says so.

Everything uses simulated instruments; no hardware is opened.
"""
import unittest

import h5py
import numpy as np

from limits_helpers import use_setup, wide_limits

try:
    import test_dashboard_workflow as dashboard_checks
except Exception:  # pragma: no cover - GUI dependencies missing
    dashboard_checks = None


def title(plot):
    return plot.getPlotItem().titleLabel.text


def electrode_line(window, symbol):
    """The live readout's line of one electrode, e.g. "V_top"."""
    return next(line for line in window.live_electrode_label.text().splitlines() if line.strip().startswith(symbol))


@unittest.skipIf(dashboard_checks is None, "Qt dashboard dependencies are unavailable")
class ElectrodeCurrentTests(unittest.TestCase):
    if dashboard_checks is not None:
        setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
        close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
        wait_for = dashboard_checks.DashboardWorkflowTests.wait_for

    def setUp(self):
        use_setup(self, wide_limits())
        dashboard_checks.DashboardWorkflowTests.setUp(self)

    def tab(self, name):
        import lab_gui
        self.dashboard.tab_widget.setCurrentIndex(getattr(lab_gui, f"{name.upper()}_TAB"))
        return getattr(self.dashboard, f"{name}_window")

    def keysight_gates(self, window, holds=None):
        """The top gate on Keysight CH1 and the bottom gate on CH2, outputs on, swept CH1 by CH2
        over 3 x 2 points near 0 V; ``holds``: the held outputs, if the tab held others before."""
        for channel in (self.station.smu.ch1, self.station.smu.ch2):
            channel.output(True)
        for role, output in (("top", "smu:1"), ("bottom", "smu:2")):
            combo = window.wiring_combos[role]
            combo.setCurrentIndex(combo.findData(output))
        for combo, name in ((window.x_axis_combo, "CH1"), (window.y_axis_combo, "CH2")):
            combo.setCurrentIndex(combo.findText(name))
        self.assertEqual(window.axis_names(), ["CH1", "CH2"])
        if holds is not None:
            window.hold_panel.set_holds(holds)
        values = dict(x_start=-0.2, x_end=0.0, x_points=3, y_start=-0.1, y_end=0.0, y_points=2,
                      point_settle=0.0, line_settle=0.0)
        for key, value in values.items():
            getattr(window, key + "_spin").setValue(value)
        window.refresh_preview()
        self.assertTrue(window._preview_ok, window.preview_label.text())

    def run_to_end(self, window, timeout=60):
        window.begin_sweep()
        self.wait_for(lambda: not window.busy(), timeout)
        self.app.processEvents()
        self.assertEqual(window.run_outcome, "complete", window.run_message)

    def files(self):
        return sorted(self.directory.rglob("*.h5"))

    def assert_maps_show(self, window, data):
        for role in ("top", "bottom", "sample"):
            image = window.current_maps[role][1].image
            np.testing.assert_allclose(image, data[f"leakage_{role}"], err_msg=role)

    def test_transport_records_and_shows_the_current_of_each_keysight_gate(self):
        window = self.tab("transport")
        self.keysight_gates(window)
        # Before the run, the page says whose current will be read.
        self.assertEqual([title(window.current_maps[role][0]) for role in ("top", "bottom", "sample")],
                         ["I_top, Keysight CH1", "I_bottom, Keysight CH2", "I_sample: not measured (held externally)"])
        self.assertEqual(title(window.current_cut_plot), "Current cut: I_top blue, I_bottom red")
        self.assertIn("Read from the Keysight at every point", window.currents_note.text())
        pages = [window.right_tabs.tabText(index) for index in range(window.right_tabs.count())]
        self.assertEqual(pages, ["Resistance", "Lock-in signals", "Electrode currents", "Electrode targets", "Log"])

        shown = []
        on_point = window.on_point

        def recording(iy, ix, values):
            on_point(iy, ix, values)
            shown.append((values["leakage_top"], values["leakage_bottom"], window.live_electrode_label.text()))
        window.on_point = recording
        self.run_to_end(window)

        # Every point read both gates' currents, and the live readout showed each as it came.
        self.assertEqual(len(shown), 6)
        for top, bottom, text in shown:
            lines = {line.split()[0]: line for line in text.splitlines()}
            self.assertIn(f"I {window_format(top)}", lines["V_top"])
            self.assertIn(f"I {window_format(bottom)}", lines["V_bottom"])
            self.assertNotIn(" I ", lines["V_sample"])
        for key in ("leakage_top", "leakage_bottom"):
            self.assertTrue(np.isfinite(window.data[key]).all(), key)
        self.assertFalse(np.isfinite(window.data["leakage_sample"]).any())
        # The maps and the cut through the last point show them.
        self.assert_maps_show(window, window.data)
        for role, count in (("top", 3), ("bottom", 3), ("sample", 0)):
            _x, y = window.current_cut_curves[role].getData()
            self.assertEqual(0 if y is None else int(np.isfinite(y).sum()), count, role)
        self.assertEqual(window.i_top_map_bar.axis.labelUnits, "A")
        self.assertEqual(window.current_cut_plot.getAxis("left").labelUnits, "A")
        self.assertEqual(window.current_cut_plot.getAxis("bottom").labelText, "CH1")

        files = self.files()
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            for key in ("leakage_top", "leakage_bottom", "leakage_sample"):
                np.testing.assert_allclose(data[key][()], window.data[key], err_msg=key)
                self.assertEqual(data[key].attrs["units"], "A")
            saved = {key: data[key][()] for key in ("leakage_top", "leakage_bottom", "leakage_sample")}

        # The page describes the data shown: still the run's after the gates go back to the DACs,
        # and the opened file's.
        for role, output in (("top", "dac:1"), ("bottom", "dac:0")):
            combo = window.wiring_combos[role]
            combo.setCurrentIndex(combo.findData(output))
        self.assertEqual(title(window.i_top_map_plot), "I_top, Keysight CH1")
        window.open_saved(str(files[0]))
        self.assertEqual(title(window.i_bottom_map_plot), "I_bottom, Keysight CH2")
        self.assert_maps_show(window, saved)
        self.errors.assert_not_called()

    def test_gates_on_dacs_say_their_current_is_not_measured(self):
        window = self.tab("transport")
        self.assertEqual(window.collect_settings()["wiring"], {"top": "dac:1", "bottom": "dac:0", "sample": "none"})
        self.assertEqual([title(window.current_maps[role][0]) for role in ("top", "bottom", "sample")],
                         ["I_top: not measured (uVoltDAQ DAC1)", "I_bottom: not measured (uVoltDAQ DAC0)",
                          "I_sample: not measured (held externally)"])
        self.assertEqual(title(window.current_cut_plot), "Current cut: no electrode on a Keysight output")
        self.assertIn("a uVoltDAQ DAC cannot measure current", window.currents_note.text())
        self.assertIn("Keysight CH1 or CH2", window.currents_note.text())
        # One gate on the Keysight: its current only.
        combo = window.wiring_combos["top"]
        combo.setCurrentIndex(combo.findData("smu:2"))
        self.assertEqual(title(window.i_top_map_plot), "I_top, Keysight CH2")
        self.assertEqual(title(window.current_cut_plot), "Current cut: I_top blue")

    def test_a_current_read_from_one_output_is_not_shown_for_the_next(self):
        window = self.tab("transport")
        self.keysight_gates(window)
        report = {"electrodes": {"top": (-0.2, 2e-9), "bottom": (-0.1, 3e-9), "sample": (0.0, None)}}
        window.on_live_status(report)
        self.assertIn("I 2 nA", electrode_line(window, "V_top"))
        self.assertIn("I 3 nA", electrode_line(window, "V_bottom"))
        # Readings between current reads keep the last current...
        window.on_live_status({"electrodes": {"top": (-0.2, None), "bottom": (-0.1, None), "sample": (0.0, None)}})
        self.assertIn("I 2 nA", electrode_line(window, "V_top"))
        # ...but not once the top gate is on a DAC: that current was the Keysight's.
        combo = window.wiring_combos["top"]
        combo.setCurrentIndex(combo.findData("dac:1"))
        window.on_live_status({"electrodes": {"top": (-0.2, None), "bottom": (-0.1, None), "sample": (0.0, None)}})
        self.assertNotIn(" I ", electrode_line(window, "V_top"))

    def test_capacitance_records_the_current_of_each_keysight_gate(self):
        window = self.tab("capacitance")
        # Its default wiring holds the bottom gate's DAC3 at 0 V: now the sample's DAC1 is held.
        self.keysight_gates(window, holds=[["DAC1", 0.0]])
        self.assertEqual(window.collect_settings()["wiring"], {"top": "smu:1", "bottom": "smu:2", "sample": "dac:1"})
        self.assertEqual(title(window.i_sample_map_plot), "I_sample: not measured (uVoltDAQ DAC1)")
        pages = [window.right_tabs.tabText(index) for index in range(window.right_tabs.count())]
        self.assertEqual(pages[-3:], ["Electrode currents", "Electrode targets", "Log"])
        self.run_to_end(window)
        for key in ("leakage_top", "leakage_bottom"):
            self.assertTrue(np.isfinite(window.data[key]).all(), key)
        self.assertFalse(np.isfinite(window.data["leakage_sample"]).any())
        self.assert_maps_show(window, window.data)
        with h5py.File(self.files()[0]) as data:
            np.testing.assert_allclose(data["leakage_top"][()], window.data["leakage_top"])
        self.errors.assert_not_called()


def window_format(value):
    from measurements.gate_map_gui import format_si
    return format_si(value, "A", 3)


if __name__ == "__main__":
    unittest.main()
