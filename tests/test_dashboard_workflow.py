"""Exercise the actual dashboard using simulation and temporary data only."""
import contextlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
import threading
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import h5py
import numpy as np
from PyQt6 import QtCore, QtWidgets, QtTest
from qcodes.station import Station
from lab_gui import LabMainWindow
import channel_limits as cl
import measurement_setup as ms
import sweep_variables as sv
from limits_helpers import use_setup
from window_helpers import close_window, dispose
from measurements.setup_window import hub as setup_hub
from measurements.position_tab import PositionTab
from scanner_frame import ScannerCalibration
from scanner_safety import MAX_RAMP_RATE, ScannerSettings
from station_devices import configure_device, remove_device


class DashboardWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        directory = self.context.enter_context(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        (self.directory / "value_storage").write_text(json.dumps({
            "shared": {"exposure_time": 0.01, "settling_time": 0.0},
            "single_spectra": {"num_spectra": 2},
        }))
        for name in ("single_spectra_gui", "Dual_gate_sweep_gui", "B_V_sweep_gui",
                     "photoluminescence_map_gui", "scalar_map_gui", "polarization_control_gui", "position_dgs_gui",
                     "gate_map_gui", "capacitance_gui", "transport_gui"):
            module = importlib.import_module("measurements." + name)
            self.context.enter_context(patch.object(module, "parent_dir", directory))
        self.context.enter_context(patch.object(PositionTab, "save_storage"))
        self.context.enter_context(patch("scanner_safety.wait_for_motion", side_effect=lambda seconds, keep_running: keep_running()))
        # Any unexpected physical network/VISA access makes the test fail.
        self.context.enter_context(patch("pyvisa.ResourceManager", side_effect=AssertionError("Hardware access in simulation test")))
        self.context.enter_context(patch("socket.create_connection", side_effect=AssertionError("Network access in dashboard test")))
        self.context.enter_context(patch("Pyro4.Proxy", side_effect=AssertionError("Remote access in simulation test")))
        # The helium panel reads a test folder (missing unless a test fills it), never the real level meter.
        self.context.enter_context(patch.dict(os.environ, {"G15_LEVELMETER_DIR": str(self.directory / "levelmeter"),
                                                           "G15_BRONKHORST_DIR": str(self.directory / "bronkhorst")}))
        self.errors = self.context.enter_context(patch.object(QtWidgets.QMessageBox, "critical"))
        self.context.enter_context(patch.object(QtWidgets.QMessageBox, "information"))
        self.station = Station()
        self.dashboard = LabMainWindow(self.station)
        self.addCleanup(self.close_dashboard)
        self.app.processEvents()

    def close_dashboard(self):
        close_window(self.dashboard)
        for component in list(self.station.components.values()):
            component.close()
        dispose(self.dashboard)

    def wait_for(self, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(predicate())

    def test_the_tabs_of_a_closed_dashboard_no_longer_save_when_the_setup_changes(self):
        # In the test suite this wrote the value_storage in the code folder: an earlier test's
        # window heard of a changed setup when its own temporary folder was no longer in use.
        windows = (self.dashboard.dual_window, self.dashboard.position_dgs_window)

        def windows_that_save():
            with patch.object(windows[0], "save_storage") as dual, patch.object(windows[1], "save_storage") as position:
                setup_hub().changed.emit()
            return [dual.called, position.called]
        self.assertEqual(windows_that_save(), [True, True])
        close_window(self.dashboard)
        self.assertEqual(windows_that_save(), [False, False])

    def test_live_never_autosaves_and_recorded_acquisition_still_saves(self):
        window = self.dashboard.single_window
        saved_x = np.array([700., 701.])
        saved_y = np.array([12., 34.])
        window.signal_x, window.signal_y = saved_x, saved_y
        self.station.camera.num_frames(7)
        self.assertEqual(window.run_btn.text(), "Live on")
        window.run_btn.click()
        self.wait_for(lambda: window.signal_y is not saved_y)
        first_curve = window.plot_curves["Signal"].yData.copy()
        self.wait_for(lambda: not np.array_equal(window.plot_curves["Signal"].yData, first_curve))
        np.testing.assert_array_equal(window.plot_curves["Signal"].yData, window.signal_y)
        self.assertTrue(window.is_running)
        self.assertEqual(window.run_btn.text(), "Live off")
        self.dashboard.check_measurement_status()
        for index in (0, 5, 6):
            self.assertTrue(self.dashboard.tab_widget.isTabEnabled(index))
        self.assertFalse(self.dashboard.tab_widget.isTabEnabled(1))
        self.assertFalse(window.save_btn.isEnabled())
        self.assertFalse(self.dashboard.prepare_device_change())
        window.trigger_autosave(was_interrupted=True)
        self.assertEqual(list(self.directory.rglob("*.h5")), [])
        window.run_btn.click()
        self.wait_for(lambda: not window.is_running)
        self.assertIsNot(window.signal_y, saved_y)
        np.testing.assert_array_equal(window.plot_curves["Signal"].yData, window.signal_y)
        self.assertEqual(window.run_btn.text(), "Live on")
        self.assertEqual(self.station.camera.num_frames(), 7)
        self.assertEqual(list(self.directory.rglob("*.h5")), [])
        window.num_spectra_box.setValue(2)
        window.start_acquisition("single")
        self.wait_for(lambda: not window.is_running)
        files = list(self.directory.rglob("*.h5"))
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            self.assertEqual(data["signal/raw_intensities"].shape, (2, 512))
            self.assertEqual(data["signal/wavelength"].shape, (512,))
            self.assertEqual(json.loads(data.attrs["device_modes"])["camera"], "simulated")
        self.errors.assert_not_called()

    def test_device_replacement_keeps_dashboard_data_and_rebinds_controllers(self):
        old_camera = self.station.camera
        old_piezo = self.station.piezo300
        saved = np.ones((1, 1, 512))
        self.dashboard.dual_window.data_spectra = saved
        self.assertTrue(self.dashboard.prepare_device_change())
        remove_device(self.station, "camera")
        remove_device(self.station, "piezo300")
        configure_device(self.station, "camera", "Simulation")
        configure_device(self.station, "piezo300", "Simulation")
        self.dashboard.finish_device_change()
        self.assertIsNot(self.station.camera, old_camera)
        self.assertIsNot(self.station.piezo300, old_piezo)
        self.assertIs(self.dashboard.position_tab.scanner_controller, self.station.piezo300)
        self.assertIs(self.dashboard.single_window.status_worker.camera, self.station.camera)
        self.assertIs(self.dashboard.dual_window.data_spectra, saved)
        self.assertTrue(self.dashboard.centralWidget().isEnabled())
        self.assertIn("camera", self.dashboard.simulation_label.text())

    def test_grating_readback_accepts_actual_unknown_value_without_writes(self):
        window = self.dashboard.single_window
        status = self.station.camera.remote_lf.get_status()
        status.update(grating="[custom 900 g/mm][4][0]", wl=1300.)
        with patch.object(self.station.monochromator, "_set_wavelength") as setter:
            window.on_status_polled(status)
            setter.assert_not_called()
        self.assertEqual(window.grating_combo.currentText(), status["grating"])
        self.assertEqual(window.wl_box.value(), 1300.)
        self.errors.assert_not_called()

    def setup_fake_nirvana(self):
        from drivers.remote_client import NIRvanaSocketWrapper
        window = self.dashboard.single_window
        window.status_worker.stop()
        window.status_worker.wait()
        camera = self.station.camera
        camera.simulated = False
        camera.spectrometer_type = "lightfieldG11"
        camera.remote_lf = NIRvanaSocketWrapper("offline.test", 65432, enable_controls=True)
        status = {
            "success": True, "status_source": "lightfield", "wl": 1100.,
            "grating": "[150 g/mm][0]", "gratings": ["[150 g/mm][0]", "[600 g/mm][1]"],
            "capabilities": {"grating": True, "wavelength": True, "preview": True},
        }
        camera.remote_lf.controls = Mock()
        camera.remote_lf.controls.get_status.return_value = status
        return window, camera.remote_lf, status

    def test_nirvana_discovery_populates_only_real_gratings_without_movement(self):
        window, remote, status = self.setup_fake_nirvana()
        window.on_status_polled({"success": True, "status_source": "local_settings"})
        self.assertFalse(window.grating_combo.isEnabled())
        self.assertFalse(window.run_btn.isEnabled())
        self.assertTrue(window.acquire_btn.isEnabled())
        window.on_status_polled(status)
        self.assertEqual([window.grating_combo.itemText(i) for i in range(window.grating_combo.count())], status["gratings"])
        self.assertEqual(window.grating_combo.currentText(), status["grating"])
        self.assertEqual(window.wl_box.value(), status["wl"])
        self.assertNotEqual(window.wl_box.lineEdit().text(), "Unavailable")
        self.assertTrue(window.grating_combo.isEnabled())
        self.assertTrue(window.wl_box.isEnabled())
        self.assertTrue(window.run_btn.isEnabled())
        remote.controls.set_grating.assert_not_called()
        remote.controls.set_wavelength.assert_not_called()
        window.on_wavelength_changed()  # Leaving an unchanged field cannot move hardware.
        remote.controls.set_wavelength.assert_not_called()

    def test_nirvana_grating_command_runs_in_worker_and_blocks_competing_actions(self):
        window, remote, status = self.setup_fake_nirvana()
        window.on_status_polled(status)
        finish = threading.Event()
        def set_grating(value):
            finish.wait(timeout=3)
            return dict(status, grating=value)
        remote.controls.set_grating.side_effect = set_grating
        try:
            window.grating_combo.setCurrentText(status["gratings"][1])
            self.assertTrue(window.grating_setting)
            self.assertTrue(self.dashboard.measurement_active())
            self.assertFalse(window.acquire_btn.isEnabled())
            self.assertFalse(window.wl_box.isEnabled())
            self.assertFalse(self.dashboard.tab_widget.isTabEnabled(1))
            self.assertFalse(self.dashboard.prepare_device_change())
            window.start_acquisition("single")
            self.assertFalse(window.is_running)
        finally:
            finish.set()
            self.wait_for(lambda: not window.grating_setting)
        remote.controls.set_grating.assert_called_once_with(status["gratings"][1])
        self.assertEqual(window.grating_combo.currentText(), status["gratings"][1])
        self.assertTrue(window.acquire_btn.isEnabled())
        self.assertIn("confirmed", window.status_lbl.text())
        self.errors.assert_not_called()

    def test_native_nirvana_unavailable_stream_stays_disabled_after_acquire(self):
        window, remote, _ = self.setup_fake_nirvana()
        window.on_status_polled({"success": True, "status_source": "local_settings"})
        remote.get_spectrum = Mock(return_value=([[10., 20.]], [1100., 1101.]))
        window.num_spectra_box.setValue(1)
        window.acquire_btn.click()
        self.wait_for(lambda: not window.is_running)
        remote.get_spectrum.assert_called_once()
        self.assertTrue(window.acquire_btn.isEnabled())
        self.assertFalse(window.run_btn.isEnabled())
        self.assertEqual(window.run_btn.text(), "Live on")
        self.assertEqual(len(list(self.directory.rglob("*.h5"))), 1)
        remote.controls.request.assert_not_called()
        self.errors.assert_not_called()

    def test_unchanged_nirvana_live_updates_stops_cleanly_and_does_not_save(self):
        window, remote, _ = self.setup_fake_nirvana()
        remote.controls_enabled = False
        window.on_status_polled(remote.get_status())
        self.assertTrue(window.run_btn.isEnabled())
        self.assertEqual(window.run_btn.text(), "Live on")
        self.station.camera.num_frames(7)
        saved = np.array([81., 82.])
        window.signal_x, window.signal_y = np.array([1100., 1101.]), saved
        calls = []
        waiting, release = threading.Event(), threading.Event()
        def trigger(params, **kwargs):
            calls.append(dict(params))
            if len(calls) == 3:
                waiting.set()
                if not release.wait(timeout=5):
                    raise RuntimeError("Test did not release the current spectrum")
            return np.array([1100., 1101.]), np.tile([len(calls), len(calls) + 1.], (params['num_frames'], 1))
        with patch("NIRvana_send_trigger.trigger", side_effect=trigger), patch.object(self.station.camera, "abort_acquisition") as abort:
            try:
                window.run_btn.click()
                self.wait_for(waiting.is_set)
                self.wait_for(lambda: np.array_equal(window.plot_curves['Signal'].yData, [2., 3.]))
                np.testing.assert_array_equal(window.plot_curves['Signal'].yData, [2., 3.])
                self.assertFalse(window.save_btn.isEnabled())
                self.assertEqual(list(self.directory.rglob('*.h5')), [])
                window.run_btn.click()
                self.assertTrue(window.is_running)
                self.assertIn('current spectrum', window.status_lbl.text())
                abort.assert_not_called()
            finally:
                release.set()
                self.wait_for(lambda: not window.is_running)
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(command['command'] == 'start_acquisition' and command['num_frames'] == 1 for command in calls))
            np.testing.assert_array_equal(window.signal_y, [3., 4.])
            self.assertEqual(self.station.camera.num_frames(), 7)
            self.assertFalse(remote._acquisition_lock.locked())
            self.assertEqual(list(self.directory.rglob('*.h5')), [])
            self.assertTrue(window.run_btn.isEnabled())
            window.num_spectra_box.setValue(2)
            window.acquire_btn.click()
            self.wait_for(lambda: not window.is_running)
            self.assertEqual(len(list(self.directory.rglob('*.h5'))), 1)
            self.assertEqual(calls[-1]['num_frames'], 2)
        remote.controls.request.assert_not_called()
        remote.controls.get_status.assert_not_called()
        self.errors.assert_not_called()

    def test_native_nirvana_unavailable_stream_cannot_start_a_request(self):
        window, remote, _ = self.setup_fake_nirvana()
        window.on_status_polled({"success": True, "status_source": "local_settings"})
        saved = window.signal_y
        window.run_btn.setEnabled(True)  # Reproduce stale/incorrect button state.
        with patch.object(remote, "start_preview") as preview, patch.object(remote, "get_spectrum") as acquire:
            window.run_btn.click()
            preview.assert_not_called()
            acquire.assert_not_called()
        self.assertFalse(window.is_running)
        self.assertFalse(window.run_btn.isChecked())
        self.assertFalse(window.run_btn.isEnabled())
        self.assertIn("Live unavailable", window.status_lbl.text())
        self.assertIs(window.signal_y, saved)
        self.assertEqual(list(self.directory.rglob("*.h5")), [])
        remote.controls.request.assert_not_called()

    def test_nirvana_wavelength_uses_real_camera_connection_and_reports_failure(self):
        window, remote, status = self.setup_fake_nirvana()
        window.on_status_polled(status)
        remote.controls.set_wavelength.return_value = dict(status, wl=1250.)
        window.wl_box.setValue(1250.)
        window.on_wavelength_changed()
        self.wait_for(lambda: not window.grating_setting)
        remote.controls.set_wavelength.assert_called_once_with(1250.)
        self.assertEqual(window.wl_box.value(), 1250.)
        remote.controls.set_grating.side_effect = RuntimeError("motor unavailable")
        window.grating_combo.setCurrentText(status["gratings"][1])
        self.wait_for(lambda: not window.grating_setting)
        self.assertIn("motor unavailable", window.status_lbl.text())
        self.assertFalse(window.grating_combo.isEnabled())
        self.assertTrue(window.acquire_btn.isEnabled())

    def test_scanner_loads_real_readbacks_and_steps_both_directions_from_them(self):
        tab = self.dashboard.position_tab
        scanner = self.station.piezo300
        scanner._write_voltage_step(1, 9.)
        scanner._write_voltage_step(2, 32.099)
        with patch.object(scanner, "_write_voltage_step", wraps=scanner._write_voltage_step) as setter:
            tab.load_storage()
            self.assertEqual(tab.vx_set_spin.value(), 9.)
            self.assertEqual(tab.vy_set_spin.value(), 32.099)
            setter.assert_not_called()
            for button in (tab.s_btn_left, tab.s_btn_right, tab.s_btn_up, tab.s_btn_down):
                self.assertTrue(button.isEnabled())
            tab.s_step_size_edit.setText('0.1')
            tab.s_btn_left.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
            self.assertAlmostEqual(scanner.get_voltage(1), 8.9)
            tab.s_btn_right.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
            self.assertAlmostEqual(scanner.get_voltage(1), 9.)
            tab.s_btn_down.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
            self.assertAlmostEqual(scanner.get_voltage(2), 31.999)
            tab.s_btn_up.click()
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
            self.assertAlmostEqual(scanner.get_voltage(2), 32.099)
        self.assertIn('SIMULATED ANC300', tab.scanner_status.text())

    def test_scanner_failed_read_cannot_move_from_stale_label_or_zero(self):
        tab = self.dashboard.position_tab
        scanner = self.station.piezo300
        scanner._write_voltage_step(1, 9.)
        tab.refresh_scanner_readbacks()
        with patch.object(scanner, 'get_voltage', side_effect=RuntimeError('Disconnected')), patch.object(scanner, '_write_voltage_step') as setter:
            tab.move_scanner('x', -1)
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
            setter.assert_not_called()
            self.assertIn('unavailable', tab.vx_label.text())
            self.assertIn('Disconnected', tab.scanner_status.text())
            self.assertFalse(tab.s_btn_left.isEnabled())
            self.assertFalse(tab.vx_set_spin.isEnabled())
        tab.refresh_scanner_readbacks()
        self.assertEqual(tab.vx_set_spin.value(), 9.)
        self.assertTrue(tab.s_btn_left.isEnabled())

    def test_scanner_failed_write_keeps_readback_and_shows_error(self):
        tab = self.dashboard.position_tab
        scanner = self.station.piezo300
        scanner._write_voltage_step(2, 32.099)
        tab.refresh_scanner_readbacks()
        with patch.object(scanner, '_write_voltage_step', side_effect=RuntimeError('Write failed')):
            tab.move_scanner('y', 1)
            self.wait_for(lambda: not tab.scanner_moving())
            self.app.processEvents()
        self.assertEqual(tab.vy_set_spin.value(), 32.099)
        self.assertIn('Write failed', tab.scanner_status.text())

    def test_viridis_default_and_reset(self):
        from pyqtgraph.graphicsItems.GradientEditorItem import Gradients
        for window, attr in ((self.dashboard.dual_window, "gatemap_colorbar"),
                             (self.dashboard.bv_window, "gatemap_colorbar")):
            state = getattr(window, attr).gradient.saveState()
            self.assertEqual(state["ticks"], Gradients["viridis"]["ticks"])
            window.vslice_colorbar.gradient.loadPreset("thermal")
            window.scale_plots()
            self.assertEqual(window.vslice_colorbar.gradient.saveState()["ticks"], Gradients["viridis"]["ticks"])

        window = self.dashboard.dual_window
        expected_lut = window.gatemap_colorbar.gradient.getLookupTable(256)
        window.gatemap_colorbar.gradient.loadPreset("thermal")
        window.scale_plots()
        window.gatemap_img.setImage(np.arange(4, dtype=float).reshape(2, 2))
        self.assertEqual(window.gatemap_colorbar.gradient.saveState()["ticks"], Gradients["viridis"]["ticks"])
        np.testing.assert_array_equal(window.gatemap_img.lut(window.gatemap_img.image, 256), expected_lut)

    def test_all_measurement_plot_axes_and_ticks_adapt_to_zoom(self):
        import pyqtgraph as pg
        windows = (self.dashboard.single_window, self.dashboard.dual_window,
                   self.dashboard.bv_window, self.dashboard.pl_map_window,
                   self.dashboard.scalar_map_window, self.dashboard.position_dgs_window)
        # The reset action used to restore five fixed labels in the DGS slices.
        self.dashboard.dual_window.reset_plot_scaling()
        self.dashboard.position_dgs_window.reset_plot_scaling()
        checked = 0
        for window in windows:
            plots = [value for value in vars(window).values() if isinstance(value, pg.PlotWidget)]
            self.assertTrue(plots)
            for plot in plots:
                plot.setRange(xRange=(-10, 10), yRange=(-10, 10), padding=0)
                wide = {side: plot.getAxis(side).tickValues(*plot.getAxis(side).range, 400)[0][0]
                        for side in ('bottom', 'left')}
                plot.setRange(xRange=(.0011, .0019), yRange=(.0011, .0019), padding=0)
                for side in ('bottom', 'left'):
                    axis = plot.getAxis(side)
                    with self.subTest(window=type(window).__name__, plot=plot.plotItem.titleLabel.text, axis=side):
                        self.assertIsNone(axis._tickLevels)
                        spacing, values = axis.tickValues(*axis.range, 400)[0]
                        self.assertLess(spacing, wide[side])
                        self.assertGreaterEqual(len(values), 3)
                        labels = axis.tickStrings(values, axis.autoSIPrefixScale, spacing)
                        self.assertEqual(len(labels), len(set(labels)))
                    checked += 1
        self.assertGreater(checked, 60)

    def test_voltage_axes_keep_volts_and_correct_numbers_after_zoom_and_reset(self):
        import pyqtgraph as pg
        for window in (self.dashboard.dual_window, self.dashboard.bv_window,
                       self.dashboard.position_dgs_window):
            window.update_variable_names()
            window.reset_plot_scaling()
            for plot in (value for value in vars(window).values() if isinstance(value, pg.PlotWidget)):
                for side in ('bottom', 'left'):
                    axis = plot.getAxis(side)
                    if axis.labelUnits != 'V': continue
                    with self.subTest(window=type(window).__name__, plot=plot.plotItem.titleLabel.text, axis=side):
                        for low, high in ((-.01, .01), (9.0001, 9.0009), (32, 32.1)):
                            axis.setRange(low, high)
                            self.assertEqual(axis.autoSIPrefixScale, 1)
                            self.assertEqual(axis.labelUnitPrefix, '')
                            self.assertIn('(V)', axis.label.toPlainText())
                        ticks = [9.0002, 9.0004, 9.0006]
                        labels = axis.tickStrings(ticks, axis.autoSIPrefixScale, .0002)
                        np.testing.assert_allclose([float(label) for label in labels], ticks, rtol=0, atol=1e-10)
        # Keep readable prefixes for tiny currents and optical powers.
        current = self.dashboard.dual_window.t2_hslice_win.getAxis('left')
        current.setRange(-1e-9, 1e-9)
        self.assertTrue(current.autoSIPrefix)
        power = self.dashboard.scalar_map_window.slice_x_plot.getAxis('left')
        power.setRange(0, 1e-6)
        self.assertTrue(power.autoSIPrefix)

    def test_compliance_is_editable_only_in_dgs_and_never_applied_from_saved_settings(self):
        from drivers.keysight_b2902b import GATE_CURRENT_COMPLIANCE_A
        settings = self.directory / 'value_storage'
        data = json.loads(settings.read_text())
        data.setdefault('dual_gate', {}).update(v1_compliance=.1, v2_compliance=.01)
        settings.write_text(json.dumps(data))
        self.dashboard.dual_window.reload_gui_from_storage()
        for window in (self.dashboard.dual_window, self.dashboard.position_dgs_window):
            window.set_inputs_enabled(True)
            window.on_mode_changed(write_hardware=False)
            for axis in (1, 2):
                box = getattr(window, f'ch{axis}_compliance')
                self.assertEqual(box.isReadOnly(), window is self.dashboard.position_dgs_window)
                self.assertEqual(box.value(), GATE_CURRENT_COMPLIANCE_A)
                box.setValue(.1)
                window.on_compliance_changed()
                self.assertEqual(box.value(), GATE_CURRENT_COMPLIANCE_A)
        self.dashboard.dual_window.save_storage()
        saved = json.loads(settings.read_text())['dual_gate']
        for axis in (1, 2):
            self.assertEqual(saved[f'v{axis}_compliance'], GATE_CURRENT_COMPLIANCE_A)
            self.assertEqual(getattr(self.station.smu, f'ch{axis}').curr_limit(), GATE_CURRENT_COMPLIANCE_A)
        self.errors.assert_not_called()

    def test_dgs_applies_independent_current_limits_and_preserves_them_in_sweeps(self):
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        limits = {1: 2e-6, 2: 5e-5}
        with patch.object(self.station.smu.ch1.set_r, 'volt') as first_ramp, \
             patch.object(self.station.smu.ch2.set_r, 'volt') as second_ramp:
            for axis, value in limits.items():
                box = getattr(window, f'ch{axis}_compliance')
                self.assertFalse(box.isReadOnly())
                box.setValue(value)
                box.editingFinished.emit()
                self.assertTrue(window._applying_compliance)
                self.assertFalse(window.begin_btn.isEnabled())
                self.wait_for(lambda: not window._applying_compliance and not window.ramp_worker.isRunning())
                self.assertEqual(getattr(self.station.smu, f'ch{axis}').curr_limit(), value)
                if axis == 1:
                    self.assertEqual(self.station.smu.ch2.curr_limit(), 1e-7)
            first_ramp.assert_not_called()
            second_ramp.assert_not_called()
        window.c1_start.setValue(0)
        window.c2_start.setValue(0)
        window.c1_pts.setValue(1)
        window.c2_pts.setValue(1)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running)
        for axis, value in limits.items():
            self.assertEqual(getattr(self.station.smu, f'ch{axis}').curr_limit(), value)
        saved = list(self.directory.rglob('*.h5'))
        self.assertEqual(len(saved), 1)
        with h5py.File(saved[0]) as data:
            for axis, value in limits.items():
                self.assertEqual(data.attrs[f'current_compliance_ch{axis}_A'], value)
        self.errors.assert_not_called()

    def test_polling_cannot_overwrite_a_current_limit_being_edited(self):
        window = self.dashboard.dual_window
        window.ch1_compliance.setValue(2e-6)
        window.on_compliance_readback({1: ('VOLT', 1e-7), 2: ('VOLT', 1e-7)})
        self.assertEqual(window.ch1_compliance.value(), 2e-6)
        self.assertEqual(self.station.smu.ch1.curr_limit(), 1e-7)
        window.ch1_compliance.editingFinished.emit()
        self.wait_for(lambda: not window._applying_compliance and not window.ramp_worker.isRunning())
        self.assertEqual(self.station.smu.ch1.curr_limit(), 2e-6)
        self.errors.assert_not_called()

    def type_and_enter(self, box, text):
        """Type into a spin box as a user does: replace its number, then press Enter."""
        box.selectAll()
        QtTest.QTest.keyClicks(box, text)
        QtTest.QTest.keyClick(box, QtCore.Qt.Key.Key_Return)

    def wait_for_compliance(self, window):
        self.wait_for(lambda: not window._applying_compliance
                      and not (window.ramp_worker and window.ramp_worker.isRunning()))

    def test_typed_current_limit_is_applied_on_enter(self):
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        # Each entry differs from the last, so a value that was not read cannot pass.
        for axis, typed, limit in ((1, '1e-8', 1e-8), (2, '0.00000002', 2e-8),
                                   (1, '30 nA', 3e-8), (2, '40n', 4e-8)):
            with self.subTest(typed=typed):
                box = getattr(window, f'ch{axis}_compliance')
                other = getattr(self.station.smu, f'ch{3 - axis}').curr_limit()
                self.type_and_enter(box, typed)
                self.wait_for_compliance(window)
                channel = getattr(self.station.smu, f'ch{axis}')
                self.assertEqual(channel.curr_limit(), limit)
                self.assertEqual(channel.current_compliance_target, limit)
                self.assertEqual(getattr(self.station.smu, f'ch{3 - axis}').curr_limit(), other)
                self.assertEqual(box.text(), f'{limit / 1e-8:.1f}e-8 A')
                self.assertIn('applied and verified', window.status_lbl.text())
        self.errors.assert_not_called()

    def test_unreadable_current_limit_is_not_applied_and_says_why(self):
        window = self.dashboard.dual_window
        with patch.object(self.station.smu.ch1.curr_limit, 'set') as setter:
            # Read up to the unknown text, "1 E-9" would be 1 A and "10 x" 10 A.
            for typed in ('1 E-9', '10 x', 'ten'):
                with self.subTest(typed=typed):
                    window.status_lbl.setText('')
                    self.type_and_enter(window.ch1_compliance, typed)
                    setter.assert_not_called()
                    self.assertFalse(window._applying_compliance)
                    self.assertEqual(window.ch1_compliance.text(), '1.0e-7 A')
                    self.assertIn(f'"{typed}" is not a current', window.status_lbl.text())
        self.assertEqual(self.station.smu.ch1.curr_limit(), 1e-7)
        self.errors.assert_not_called()

    def test_typed_current_limit_is_written_and_read_back_on_a_b2902b(self):
        from fake_b2902b import connect_fake_b2902b
        window = self.dashboard.dual_window
        self.assertTrue(self.dashboard.prepare_device_change())
        remove_device(self.station, 'smu')
        smu, resource = connect_fake_b2902b('smu')
        self.station.add_component(smu, update_snapshot=False)
        self.dashboard.finish_device_change()
        self.assertFalse(self.station.smu.simulated)
        for axis in (1, 2):
            self.assertEqual(resource.settings[f':SENS{axis}:CURR:PROT'], 1e-7)
        for axis, typed in ((1, '1e-8'), (2, '0.00000001')):
            with self.subTest(typed=typed):
                resource.commands.clear()
                box = getattr(window, f'ch{axis}_compliance')
                self.type_and_enter(box, typed)
                self.wait_for_compliance(window)
                write = resource.commands.index(f':SENS{axis}:CURR:PROT 1.000000e-08')
                self.assertIn(f':SENS{axis}:CURR:PROT?', resource.commands[write + 1:])
                self.assertEqual(resource.settings[f':SENS{axis}:CURR:PROT'], 1e-8)
                self.assertEqual(getattr(smu, f'ch{axis}').current_compliance_target, 1e-8)
                self.assertEqual(box.text(), '1.0e-8 A')
                self.assertIn('applied and verified', window.status_lbl.text())
        # A typed limit changes only the current limit: no voltage, mode or output command.
        self.assertFalse(any(command.startswith((':SOUR', ':OUTP')) and not command.endswith('?')
                             for command in resource.commands))
        self.assertEqual(resource.unexpected, [])
        self.errors.assert_not_called()

    def test_failed_compliance_update_reports_error_and_keeps_previous_target(self):
        window = self.dashboard.dual_window
        with patch.object(self.station.smu.ch1.curr_limit, 'set', side_effect=RuntimeError('Write failed')):
            window.ch1_compliance.setValue(2e-6)
            window.ch1_compliance.editingFinished.emit()
            self.wait_for(lambda: not window._applying_compliance and not window.ramp_worker.isRunning())
        self.assertEqual(self.station.smu.ch1.current_compliance_target, 1e-7)
        self.assertEqual(self.station.smu.ch1.curr_limit(), 1e-7)
        self.assertTrue(window.ch1_compliance.isEnabled())
        self.assertIn('failed', window.status_lbl.text())
        self.errors.assert_called_once()

    def test_compliance_cannot_change_during_another_acquisition_or_in_plotter_mode(self):
        window = self.dashboard.dual_window
        with patch.object(self.station.smu.ch1.curr_limit, 'set') as setter:
            self.dashboard.single_window.is_running = True
            try:
                window.ch1_compliance.setValue(2e-6)
                window.ch1_compliance.editingFinished.emit()
                setter.assert_not_called()
                self.assertFalse(window._applying_compliance)
            finally:
                self.dashboard.single_window.is_running = False
            window.plotter_mode = True
            try:
                window.ch1_compliance.setValue(5e-6)
                window.ch1_compliance.editingFinished.emit()
                setter.assert_not_called()
                self.assertFalse(window._applying_compliance)
            finally:
                window.plotter_mode = False

    def test_current_mode_compliance_is_readback_only_and_never_written_by_gui(self):
        from measurements.Dual_gate_sweep_gui import read_compliance_values
        window = self.dashboard.dual_window
        window.ch1_mode.setCurrentText('CURR')
        self.assertEqual(window.ch1_setpoint.maximum(), 1e-7)
        window.on_compliance_readback(read_compliance_values(self.station.smu))
        self.assertTrue(window.ch1_compliance.isReadOnly())
        self.assertEqual(window.ch1_compliance.value(), 10.)
        with patch.object(self.station.smu.ch1.volt_limit, 'set') as setter:
            window.ch1_compliance.setValue(5.)
            window.on_compliance_changed()
            window.save_storage()
            setter.assert_not_called()
        self.assertEqual(window.ch1_compliance.value(), 10.)
        self.assertEqual(self.station.smu.ch1.volt_limit(), 10.)
        self.errors.assert_not_called()

    def test_compliance_readback_does_not_hide_a_wrong_or_missing_instrument_value(self):
        window = self.dashboard.dual_window
        window.on_compliance_readback({1: ('VOLT', .1), 2: None})
        self.assertEqual(window.ch1_compliance.value(), .1)
        self.assertIn('#b91c1c', window.ch1_compliance.styleSheet())
        self.assertIn('unavailable', window.ch2_compliance.text())
        with patch.object(self.station.smu.ch1.curr_limit, 'set') as setter:
            window.save_storage()
            window.reload_gui_from_storage()
            setter.assert_not_called()
        self.assertEqual(window.ch1_compliance.value(), .1)

    def test_failed_compliance_check_blocks_dgs_and_position_scan_before_any_movement(self):
        for index, window in ((1, self.dashboard.dual_window), (7, self.dashboard.position_dgs_window)):
            self.dashboard.tab_widget.setCurrentIndex(index)
            with patch.object(self.station.smu, 'enforce_current_compliance', side_effect=RuntimeError('100 nA readback failed')), \
                 patch.object(self.station.piezo300, '_write_voltage_step') as move, \
                 patch.object(self.station.smu.ch1.set_r, 'volt') as gate, \
                 patch.object(self.station.camera.remote_lf, 'get_spectrum') as acquire:
                window.begin_sweep()
                self.assertFalse(window.is_running)
                self.assertIn('blocked', window.status_lbl.text())
                move.assert_not_called()
                gate.assert_not_called()
                acquire.assert_not_called()
        self.assertEqual(list(self.directory.rglob('*.h5')), [])
        self.assertEqual(self.errors.call_count, 2)

    def test_busy_tab_change_is_rejected_before_any_settings_reload(self):
        dashboard = self.dashboard
        dashboard.tab_widget.setCurrentIndex(1)
        dashboard.dual_window.is_running = True
        try:
            with patch.object(dashboard.dual_window, 'save_storage') as save, \
                 patch.object(dashboard.single_window, 'reload_gui_from_storage') as reload:
                dashboard.tab_widget.setCurrentIndex(0)
                self.assertEqual(dashboard.tab_widget.currentIndex(), 1)
                save.assert_not_called()
                reload.assert_not_called()
        finally:
            dashboard.dual_window.is_running = False
        dashboard.tab_widget.setCurrentIndex(0)
        dashboard.single_window.is_running = True
        dashboard.single_window.active_acquisition_mode = 'continuous'
        try:
            dashboard.tab_widget.setCurrentIndex(5)
            self.assertEqual(dashboard.tab_widget.currentIndex(), 5)
            dashboard.tab_widget.setCurrentIndex(0)
            self.assertEqual(dashboard.tab_widget.currentIndex(), 0)
        finally:
            dashboard.single_window.is_running = False

    def test_output_enable_ramp_does_not_block_gui_and_is_stoppable(self):
        self.dashboard.tab_widget.setCurrentIndex(1)
        window = self.dashboard.dual_window
        entered, release = threading.Event(), threading.Event()
        def slow_enable(enabled):
            entered.set()
            release.wait(3)
        with patch.object(self.station.smu.ch1.output, 'set', side_effect=slow_enable):
            try:
                window.ch1_out_btn.click()
                self.wait_for(entered.is_set)
                from PyQt6 import QtCore
                ticks = []
                timer = QtCore.QTimer()
                timer.timeout.connect(lambda: ticks.append(True))
                timer.start(5)
                QtTest.QTest.qWait(70)
                timer.stop()
                self.assertGreaterEqual(len(ticks), 3)
                self.assertTrue(window.ch1_stop_btn.isEnabled())
                self.assertFalse(window.begin_btn.isEnabled())
                self.assertTrue(self.dashboard.tab_widget.isTabEnabled(0))
                self.assertFalse(self.dashboard.tab_widget.isTabEnabled(2))
                self.assertFalse(self.dashboard.tab_widget.isTabEnabled(7))
                self.dashboard.tab_widget.setCurrentIndex(0)
                self.assertEqual(self.dashboard.tab_widget.currentIndex(), 0)
                self.assertTrue(window.ramp_worker.isRunning())
                self.dashboard.single_window.is_running = True
                self.dashboard.single_window.active_acquisition_mode = 'continuous'
                self.dashboard.check_measurement_status()
                self.dashboard.tab_widget.setCurrentIndex(1)
                self.assertEqual(self.dashboard.tab_widget.currentIndex(), 1)
                self.dashboard.single_window.is_running = False
                with patch.object(self.station.camera.remote_lf, 'get_spectrum') as capture:
                    window.begin_sweep()
                    capture.assert_not_called()
                    self.assertIsNone(window.sweep_worker)
                window.ch1_stop_btn.click()
                self.assertTrue(window.ramp_worker._stop_requested)
            finally:
                self.dashboard.single_window.is_running = False
                release.set()
                self.wait_for(lambda: not window.ramp_worker.isRunning())
                self.app.processEvents()
        self.errors.assert_not_called()

    def test_keysight_buttons_show_current_state_and_toggle_only_selected_channel(self):
        self.dashboard.tab_widget.setCurrentIndex(1)
        window = self.dashboard.dual_window
        for axis in (1, 2):
            channel = getattr(self.station.smu, f"ch{axis}")
            other = getattr(self.station.smu, f"ch{3-axis}")
            button = getattr(window, f"ch{axis}_out_btn")
            self.assertFalse(channel.output())
            self.assertEqual(button.text(), "OFF")
            button.click()
            self.wait_for(lambda: window.ramp_worker is not None and not window.ramp_worker.isRunning() and button.text() == "ON" and button.isEnabled())
            self.assertTrue(channel.output())
            self.assertTrue(button.isChecked())
            self.assertEqual(button.text(), "ON")
            self.assertFalse(other.output())
            button.click()
            self.assertFalse(channel.output())
            self.assertFalse(button.isChecked())
            self.assertEqual(button.text(), "OFF")
        self.errors.assert_not_called()

    def test_keysight_startup_preserves_enabled_outputs_and_shows_on_state(self):
        from measurements.Dual_gate_sweep_gui import MainWindow, LiveStatusWorker
        ch1, ch2 = self.station.smu.ch1, self.station.smu.ch2
        ch1.output(True)
        ch2.output(True)
        with patch.object(ch1.output, "set", wraps=ch1.output.set) as set1, \
             patch.object(ch2.output, "set", wraps=ch2.output.set) as set2, \
             patch.object(LiveStatusWorker, "start"):
            window = MainWindow(self.station)
            try:
                for button in (window.ch1_out_btn, window.ch2_out_btn):
                    self.assertTrue(button.isChecked())
                    self.assertEqual(button.text(), "ON")
                self.assertTrue(ch1.output())
                self.assertTrue(ch2.output())
                set1.assert_not_called()
                set2.assert_not_called()
            finally:
                window.close()

    def test_simulated_gate_sweep_saves_coordinates_voltages_and_raw_frames(self):
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        for axis in (1, 2):
            getattr(window, f"c{axis}_start").setValue(0)
            getattr(window, f"c{axis}_end").setValue(0.01)
            getattr(window, f"c{axis}_pts").setValue(2)
        window.exposure_box.setValue(0.01)
        window.settling_box.setValue(0)
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=10)
        self.assertTrue(np.all(window.data_measured_mask))
        files = list(self.directory.rglob("*gate_sweep*.h5"))
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            for name in ("c1_coords", "c2_coords", "v1_grid", "v2_grid",
                         "measured_volt_ch1", "measured_volt_ch2", "wavelength_axis", "raw_intensities"):
                self.assertIn(name, data)
            self.assertEqual(data["spectra"].shape, (2, 2, 512))
            self.assertEqual(json.loads(data.attrs["device_modes"])["smu"], "simulated")
        self.errors.assert_not_called()

    def gate_sweep(self, points, settling=0.0):
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        for axis, count in zip((1, 2), points):
            getattr(window, f"c{axis}_start").setValue(0)
            getattr(window, f"c{axis}_end").setValue(0.01)
            getattr(window, f"c{axis}_pts").setValue(count)
        window.exposure_box.setValue(0.01)
        window.settling_box.setValue(settling)
        return window

    def test_gate_sweep_saves_the_time_of_every_step_and_shows_a_dated_estimate(self):
        from sweep_timing import STORAGE_KEY, TIMING_FIELDS
        window = self.gate_sweep((2, 2), settling=0.02)
        with patch.object(QtWidgets.QMessageBox, "information") as finished:
            window.begin_sweep()
            # Before any point: the first guess, with the day, the total and the pace.
            self.assertRegex(window.lbl_expected_end.text(),
                             r"^Expected End: about (today|tomorrow) \d\d:\d\d · .+ in total · "
                             r"\d+\.\d\d s per point \(first guess")
            self.wait_for(lambda: not window.is_running, timeout=10)
        # After three points the estimate is this sweep's own pace.
        self.assertRegex(window.lbl_expected_end.text(), r"^Expected End: (today|tomorrow) \d\d:\d\d · ")
        self.assertIn("4 points in", finished.call_args.args[2])
        self.assertIn("s per point on average: camera", finished.call_args.args[2])
        files = list(self.directory.rglob("*gate_sweep*.h5"))
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            timing = data["timing"]
            self.assertEqual(set(timing), set(TIMING_FIELDS))
            for name in TIMING_FIELDS:
                self.assertEqual(timing[name].shape, (2, 2))
                self.assertTrue(np.all(np.isfinite(timing[name][()])), name)
            self.assertTrue(np.all(timing["settle_s"][()] >= 0.015))
            self.assertTrue(np.all(timing["point_s"][()] >= timing["settle_s"][()] + timing["spectrum_s"][()]))
            self.assertIn("4 points in", timing.attrs["summary"])
            self.assertEqual(timing.attrs["point_overhead_basis"], "measured")
        # A simulated camera's pace is not kept for the next sweep.
        stored = json.loads((self.directory / "value_storage").read_text()).get("dual_gate", {})
        self.assertNotIn(STORAGE_KEY, stored)
        self.errors.assert_not_called()

    def test_measured_pace_of_a_physical_camera_is_the_next_first_estimate(self):
        from sweep_timing import STORAGE_KEY
        import measurements.Dual_gate_sweep_gui as dgs
        modes = {"camera": "physical", "smu": "simulated"}
        window = self.gate_sweep((5, 4))  # 20 points: enough to keep
        with patch.object(dgs, "measurement_device_modes", return_value=modes):
            window.begin_sweep()
            self.wait_for(lambda: not window.is_running, timeout=20)
        stored = json.loads((self.directory / "value_storage").read_text())["dual_gate"][STORAGE_KEY]
        self.assertGreaterEqual(stored, 0.0)
        self.assertLess(stored, 60.0)
        with patch.object(dgs, "measurement_device_modes", return_value=modes):
            window.begin_sweep()
            self.assertRegex(window.lbl_expected_end.text(), r"^Expected End: about .+ \(pace of the last sweep\)$")
            self.wait_for(lambda: not window.is_running, timeout=20)
        self.errors.assert_not_called()

    def set_channel_limits(self, ch1, ch2, differences=()):
        """The Measurement setup's limits for Keysight CH1 and CH2, the Dual-Gate gates by default,
        and its sweep variables VG1 = CH1 + CH2 and VG2 = CH1 - CH2."""
        variables = (sv.Variable.define("VG1", {"smu:1": 1, "smu:2": 1}),
                     sv.Variable.define("VG2", {"smu:1": 1, "smu:2": -1}))
        use_setup(self, {"smu:1": ch1, "smu:2": ch2}, differences=differences, sample_name="G15",
                  variables=variables)
        setup_hub().changed.emit()

    def test_channel_limits_skip_matrix_points_outside_them_and_are_saved(self):
        window = self.gate_sweep((3, 3))
        self.set_channel_limits((-1, 1), (-1, 1))
        self.assertIn("Limits: CH1 -1 V to +1 V · CH2 -1 V to +1 V", window.limits_line.label.text())
        # VG1 = ch1 + ch2 and VG2 = ch1 - ch2: ch1 = (VG1 + VG2) / 2 runs from 0 to +0.4 V and
        # ch2 = (VG1 - VG2) / 2 from -0.2 to +0.2 V. The matrix comes from the setup's variables.
        for axis, name in ((1, "VG1"), (2, "VG2")):
            combo = getattr(window, f"c{axis}_axis_combo")
            combo.setCurrentIndex(combo.findText(name))
        self.assertEqual([getattr(window, f"coeff_{key}").value() for key in "abcd"], [1, 1, 1, -1])
        for axis in (1, 2):
            getattr(window, f"c{axis}_end").setValue(0.4)
        # Until 26 Nov 2026 a point beyond a limit disabled the sweep; now only that point is skipped.
        self.set_channel_limits((-210, 0.3), (-210, 210))
        window.on_sweep_range_changed()
        self.assertIn("ch1: +0.000 to +0.300 V, ch2: -0.200 to +0.200 V · 8 of 9 points within the limits; 1 skipped",
                      window.det_label.text())
        self.assertTrue(window.begin_btn.isEnabled())
        # The negative side has its own limit.
        self.set_channel_limits((-210, 0.4), (-0.1, 210))
        self.assertIn("ch2: -0.100 to +0.200 V · 8 of 9 points within the limits", window.det_label.text())
        # Inside both windows every point is measured.
        self.set_channel_limits((-210, 0.4), (-0.2, 210))
        self.assertIn("ch1: +0.000 to +0.400 V, ch2: -0.200 to +0.200 V", window.det_label.text())
        self.assertNotIn("skipped", window.det_label.text())
        # A difference limit between the gates: |ch1 - ch2| = |VG2| up to 0.25 V leaves out the row VG2 = 0.4 V.
        self.set_channel_limits((-1, 1), (-1, 1), [("smu:1", "smu:2", 0.25)])
        self.assertIn("6 of 9 points within the limits; 3 skipped", window.det_label.text())
        self.assertIn("|CH1 − CH2| ≤ 0.25 V", window.limits_line.label.text())
        # A sweep with ch1 at most +0.3 V measures all but VG1 = VG2 = 0.4 V (ch1 = +0.4 V).
        self.set_channel_limits((-210, 0.3), (-210, 210))
        window.begin_sweep()
        self.assertFalse(window.limits_line.button.isEnabled())
        self.wait_for(lambda: not window.is_running, timeout=10)
        expected = np.ones((3, 3), dtype=bool)
        expected[2, 2] = False
        np.testing.assert_array_equal(window.data_measured_mask, expected)
        self.assertTrue(window.limits_line.button.isEnabled())
        # The limits are the Measurement setup's: value_storage no longer holds them.
        stored = json.loads((self.directory / "value_storage").read_text())["dual_gate"]
        self.assertFalse({"v1_min", "v1_max", "v2_min", "v2_max"} & set(stored))
        files = list(self.directory.rglob("*gate_sweep*.h5"))
        self.assertEqual(len(files), 1)
        with h5py.File(files[0]) as data:
            self.assertEqual(tuple(data.attrs[f"gate_limit_ch{axis}_{side}_V"]
                                   for axis in (1, 2) for side in ("min", "max")), (-210, 0.3, -210, 210))
            self.assertEqual(data.attrs["sample_name"], "G15")
            recorded = cl.ChannelLimits.from_dict(json.loads(data.attrs["channel_limits_json"]))
            self.assertEqual(recorded.window("smu:1"), (-210.0, 0.3))
            np.testing.assert_array_equal(data["in_limits_mask"][()], expected)
            np.testing.assert_array_equal(data["measured_mask"][()], expected)
            # The skipped point holds no data; v1_grid keeps the voltage it would have needed.
            for name in ("spectra", "raw_intensities", "current_ch1", "current_ch2",
                         "measured_volt_ch1", "measured_volt_ch2", "measured_b"):
                self.assertTrue(np.isnan(data[name][2, 2]).all(), name)
                self.assertTrue(np.isfinite(data[name][()][expected]).all(), name)
            self.assertLessEqual(np.max(data["measured_volt_ch1"][()][expected]), 0.3 + 1e-9)
            self.assertAlmostEqual(data["v1_grid"][2, 2], 0.4)
        self.errors.assert_not_called()

    def test_manual_setpoint_or_switch_on_outside_the_channel_limits_is_refused(self):
        window = self.gate_sweep((2, 2))
        smu = self.station.smu
        self.set_channel_limits((-1, 1), (-1, 1))
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.ch2_setpoint.setValue(1.5)
            window.on_setpoint_enter(2)
            QtTest.QTest.qWait(200)
            self.assertEqual(smu.ch2.volt(), 0.0)
            self.assertIn("Keysight CH2 would reach +1.5 V, above its highest allowed +1 V", warning.call_args.args[2])
            self.set_channel_limits((-0.3, 0.2), (-0.2, 0.2))
            for value, message in ((0.5, "+0.5 V, above its highest allowed +0.2 V"),
                                   (-0.4, "-0.4 V, below its lowest allowed -0.3 V")):
                window.ch1_setpoint.setValue(value)
                window.on_setpoint_enter(1)
                QtTest.QTest.qWait(200)
                self.assertEqual(smu.ch1.volt(), 0.0)
                self.assertIn(f"The setpoint is refused. Keysight CH1 would reach {message}", warning.call_args.args[2])
            window.ch1_setpoint.setValue(0.1)
            window.on_setpoint_enter(1)
            self.wait_for(lambda: smu.ch1.volt() == 0.1)
            self.wait_for(lambda: not (window.ramp_worker and window.ramp_worker.isRunning()))
            # Switching on ramps to the programmed setpoint: refused while that is beyond the limit.
            smu.ch2.output(False)
            smu.ch2.volt(0.5)
            window.on_output_updated("Channel 2", False)
            self.wait_for(window.ch2_out_btn.isEnabled)  # Controls unlock once the manual ramp is reported.
            warning.reset_mock()
            window.ch2_out_btn.click()
            QtTest.QTest.qWait(200)
            self.assertIn("The output switch-on is refused. Keysight CH2 would reach +0.5 V", warning.call_args.args[2])
            self.assertFalse(smu.ch2.output())
            self.assertFalse(window.ch2_out_btn.isChecked())
        self.errors.assert_not_called()

    def test_a_manual_setpoint_keeps_a_difference_limit_with_the_other_gate(self):
        window = self.gate_sweep((2, 2))
        self.set_channel_limits((-1, 1), (-1, 1), [("smu:1", "smu:2", 0.15)])
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.ch1_setpoint.setValue(0.2)
            window.on_setpoint_enter(1)
            QtTest.QTest.qWait(200)
            self.assertEqual(self.station.smu.ch1.volt(), 0.0)
            self.assertIn("The setpoint is refused. |CH1 - CH2| would reach 0.2 V, above its limit of 0.15 V",
                          warning.call_args.args[2])
        self.errors.assert_not_called()

    def fake_setup_dialog(self, result):
        """Replace the Measurement setup window: it answers OK with ``result``, or Cancel (None)."""
        opened = []

        class FakeDialog:
            def __init__(self, setup, **kwargs):
                opened.append((setup, kwargs))
                self.result_setup = result

            def exec(self):
                return (QtWidgets.QDialog.DialogCode.Accepted if result is not None
                        else QtWidgets.QDialog.DialogCode.Rejected)

        self.context.enter_context(patch("lab_gui.MeasurementSetupDialog", FakeDialog))
        self.context.enter_context(patch.object(ms, "CODE_DIR", self.directory))
        self.addCleanup(ms.reset)
        return opened

    def test_the_first_open_asks_for_the_setup_which_every_tab_then_uses(self):
        guard = cl.install(cl.ChannelLimits(), confirmed=())  # as at startup: outputs only toward 0 V
        self.addCleanup(cl.uninstall)
        setup = ms.MeasurementSetup("G15", str(self.directory / "G15 data"),
                                    cl.ChannelLimits({"smu:1": (-0.3, 0.3), "dac:0": (-4, 4.7)},
                                                     {"dac:0": "top gate"}))
        opened = self.fake_setup_dialog(setup)
        self.dashboard.setup_note = "First start with the Measurement setup"
        self.assertTrue(self.dashboard.confirm_setup_on_open())
        self.assertEqual(opened[0][1]["note"], "First start with the Measurement setup")
        self.assertEqual(ms.current(), setup)
        self.assertEqual(ms.load_setup(self.directory), (setup, ""))  # saved next to the code
        self.assertTrue(all(guard.is_confirmed(name) for name in cl.INSTRUMENTS))
        self.assertIn("Sample: G15", self.dashboard.setup_label.text())
        self.assertIn("CH1 ±0.3", self.dashboard.setup_label.text())
        self.assertIn("CH1 -0.3 V to +0.3 V", self.dashboard.dual_window.limits_line.label.text())
        self.assertIn("DAC0 -4 V to +4.7 V", self.dashboard.capacitance_window.limits_line.label.text())
        self.assertIn("CH1 -0.3 V to +0.3 V", self.dashboard.bv_window.limits_line.label.text())
        # Once per start: returning from the Device Manager does not ask again.
        self.assertTrue(self.dashboard.confirm_setup_on_open())
        self.assertEqual(len(opened), 1)
        # Files go to the setup's data folder.
        from measurement_data_paths import measurement_data_dir
        self.assertTrue(Path(measurement_data_dir(self.directory)).is_relative_to(self.directory / "G15 data"))

    def test_cancel_keeps_the_dashboard_closed_and_the_limits_unconfirmed(self):
        guard = cl.install(cl.ChannelLimits(), confirmed=())
        self.addCleanup(cl.uninstall)
        self.fake_setup_dialog(None)
        self.assertFalse(self.dashboard.confirm_setup_on_open())
        self.assertFalse(self.dashboard.setup_confirmed)
        self.assertEqual(guard.unconfirmed(), cl.INSTRUMENTS)
        self.assertFalse((self.directory / ms.SETUP_FILENAME).exists())

    def test_the_setup_cannot_change_while_a_measurement_runs(self):
        opened = self.fake_setup_dialog(ms.MeasurementSetup("G15"))
        with patch.object(self.dashboard, "measurement_active", return_value=True), \
                patch.object(QtWidgets.QMessageBox, "information") as info:
            self.assertFalse(self.dashboard.edit_measurement_setup())
        self.assertEqual(opened, [])
        self.assertIn("cannot change while a measurement", info.call_args.args[2])

    def test_dgs_optional_end_ramp_returns_gates_to_zero_and_is_persisted(self):
        window = self.dashboard.dual_window
        self.dashboard.tab_widget.setCurrentIndex(1)
        for axis, end in ((1, 0.3), (2, -0.2)):
            getattr(window, f"c{axis}_start").setValue(end / 2)
            getattr(window, f"c{axis}_end").setValue(end)
            getattr(window, f"c{axis}_pts").setValue(2)
        window.exposure_box.setValue(0.01)
        window.settling_box.setValue(0)
        # Raster order, so the last point is (C1 end, C2 end) = (0.3, -0.2).
        window.sweep_mode_combo.setCurrentText("Hold C2, sweep C1")
        window.serpentine_box.setChecked(False)
        # Default off: the gates hold the last sweep point, as before.
        self.assertFalse(window.ramp_zero_box.isChecked())
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=10)
        self.assertAlmostEqual(self.station.smu.ch1.volt(), 0.3)
        self.assertAlmostEqual(self.station.smu.ch2.volt(), -0.2)
        window.ramp_zero_box.setChecked(True)
        self.assertTrue(json.loads((self.directory / "value_storage").read_text())["dual_gate"]["ramp_to_zero"])
        window.begin_sweep()
        self.assertFalse(window.ramp_zero_box.isEnabled())
        self.wait_for(lambda: not window.is_running, timeout=10)
        self.assertTrue(np.all(window.data_measured_mask))
        self.assertEqual(self.station.smu.ch1.volt(), 0.0)
        self.assertEqual(self.station.smu.ch2.volt(), 0.0)
        self.assertTrue(window.ramp_zero_box.isEnabled())
        # Position DGS reuses this panel but never offers the end ramp.
        self.assertTrue(self.dashboard.position_dgs_window.ramp_zero_box.isHidden())
        self.assertFalse(self.dashboard.position_dgs_window.ramp_zero_box.isChecked())
        self.errors.assert_not_called()

    def test_position_dgs_records_all_positions_and_reopens_without_motion(self):
        window = self.dashboard.position_dgs_window
        calibration_x = np.asarray(self.station.camera.remote_lf.get_wavelengths_cache())
        self.dashboard.single_window.bg_x = calibration_x
        self.dashboard.single_window.bg_y = np.full(calibration_x.size, 2.)
        self.dashboard.single_window.ref_x = calibration_x
        self.dashboard.single_window.ref_y = np.full(calibration_x.size, 10.)
        self.dashboard.single_window.num_spectra_box.setValue(2)
        scanner = self.station.piezo300
        self.assertTrue(scanner.simulated)
        scanner._write_voltage_step(1, 9.)
        scanner._write_voltage_step(2, 32.)
        self.dashboard.tab_widget.setCurrentIndex(7)
        for axis, start, end, points in ((1, -.01, .01, 3), (2, .02, .03, 2)):
            getattr(window, f"c{axis}_start").setValue(start)
            getattr(window, f"c{axis}_end").setValue(end)
            getattr(window, f"c{axis}_pts").setValue(points)
        for axis in ('x', 'y'):
            window.scan_inputs[axis + '_size'].setValue(0.01)
            window.scan_inputs[axis + '_step'].setValue(0.01)
        window.scan_inputs['settle'].setValue(0)
        window.exposure_box.setValue(0.001)
        window.settling_box.setValue(0)
        motion, acquired_at = [], []
        raw_by_point = {}
        setter = scanner._write_voltage_step
        def move(axis, target):
            motion.append((axis, target, scanner.get_voltage(1), scanner.get_voltage(2)))
            return setter(axis, target)
        def spectrum():
            x, y = scanner.get_voltage(1), scanner.get_voltage(2)
            acquired_at.append((x, y))
            ix, iy = round((x - 9) / .01), round((y - 32) / .01)
            i = round((self.station.smu.ch1.volt() + .01) / .01)
            j = round((self.station.smu.ch2.volt() - .02) / .01)
            # Distinct data for every scanner pixel, gate pair, frame and wavelength.
            signal = 1 + 1000 * iy + 100 * ix + 10 * j + i + np.arange(512) / 1000
            raw = np.stack((signal, signal + 1))
            raw_by_point[iy, ix, j, i] = raw
            return raw, calibration_x
        with patch.object(scanner, '_write_voltage_step', side_effect=move), \
             patch.object(self.station.camera.remote_lf, 'get_spectrum', side_effect=spectrum):
            window.begin_sweep()
            self.assertTrue(window.is_running)
            self.assertTrue(self.dashboard.measurement_active())
            self.assertFalse(self.dashboard.prepare_device_change())
            self.dashboard.check_measurement_status()
            self.assertFalse(self.dashboard.tab_widget.isTabEnabled(5))
            self.wait_for(lambda: not window.is_running, timeout=20)
        np.testing.assert_allclose(acquired_at, np.repeat([[9, 32], [9.01, 32], [9, 32.01], [9.01, 32.01]], 6, axis=0))
        self.assertTrue(any(axis == 2 for axis, *_ in motion))
        for axis, target, x_before, y_before in motion:
            if axis == 2: self.assertAlmostEqual(x_before, 9)  # X returned before EVERY Y step.
        self.errors.assert_not_called()
        self.assertTrue(window.sweep_worker.completed)
        with h5py.File(window.store.path) as data:
            self.assertEqual(data['spectra'].shape, (2, 2, 2, 3, 512))
            self.assertEqual(data['raw_intensities'].shape, (2, 2, 2, 3, 2, 512))
            self.assertTrue(data['measured_mask'][:].all())
            self.assertTrue(data['position_complete'][:].all())
            self.assertEqual(data['spectra'].dims[0].label, 'y_voltages')
            self.assertEqual(data['spectra'].dims[1].label, 'x_voltages')
            self.assertEqual(len(raw_by_point), 24)
            for key, raw in raw_by_point.items():
                np.testing.assert_allclose(data['raw_intensities'][key], raw[:, window.energy_sort_idx])
            per_pixel = data['spectra'][:]
            expected = data['spectra'][0, 1]
            self.assertEqual(data.attrs['status'], 'complete')
        # Browsing pixels must replace all DGS data, without commanding any motion.
        with patch.object(scanner, '_write_voltage_step') as move:
            for iy, ix in ((1, 1), (0, 0), (1, 0), (0, 1)):
                window.select_position(iy, ix)
                np.testing.assert_array_equal(window.data_spectra, per_pixel[iy, ix])
                np.testing.assert_array_equal(window.spectrum_curve.yData,
                                             per_pixel[iy, ix, np.argmin(abs(window.c2_coords - window.cross1_h.value())),
                                                       np.argmin(abs(window.c1_coords - window.cross1_v.value()))])
                self.assertIn('6/6 gate points', window.selected_label.text())
            move.assert_not_called()
        filename = self.directory / window.default_sweep_filename()
        self.assertTrue(filename.name.startswith('PSDGS_RC_'))
        window.save_sweep_data(str(filename))
        self.assertTrue(filename.exists())
        window.c1_pts.setValue(4)
        self.dashboard.single_window.ref_y = np.full(calibration_x.size, 99.)
        with patch.object(self.station.piezo300, '_write_voltage_step') as move:
            with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(filename), '')):
                window.open_scan()
            window.select_position(0, 1)
            move.assert_not_called()
        np.testing.assert_array_equal(window.data_spectra, expected)
        with patch.object(window.view_control_popup, 'get_source_option', return_value='(S-R)/(R-B)'):
            np.testing.assert_allclose(window.get_processed_spectra(), (expected - 10) / 8)
        self.assertAlmostEqual(self.station.piezo300.get_voltage(1), 9)
        self.assertAlmostEqual(self.station.piezo300.get_voltage(2), 32.01)
        self.errors.assert_not_called()

    def test_position_dgs_rates_go_up_to_the_dashboard_rate_cap(self):
        # They stopped at 1 V/s, the Dashboard's cap until 18 Nov 2026.
        window = self.dashboard.position_dgs_window
        for key in ('move_rate', 'return_rate'):
            box = window.scan_inputs[key]
            self.assertEqual(box.maximum(), MAX_RAMP_RATE)
            self.type_and_enter(box, '5')
            self.assertEqual(box.value(), 5)

    def position_dgs_motion(self):
        window = self.dashboard.position_dgs_window
        return [window.scan_inputs[key].value() for key in ('move_rate', 'return_rate', 'settle')]

    def test_position_dgs_saves_its_rates_and_settling_in_its_own_section(self):
        # Until 2 Dec 2026 this tab saved nothing: every start began at 0.5 V/s forward,
        # a 0.2 V/s return and 0.2 s settling.
        window = self.dashboard.position_dgs_window
        storage = self.directory / 'value_storage'
        others = {'dual_gate': {'c1_start': -1.0}, 'shared': {'exposure_time': 0.3}}
        storage.write_text(json.dumps(others))
        self.type_and_enter(window.scan_inputs['return_rate'], '0.6')
        window.scan_inputs['move_rate'].setValue(0.8)
        window.scan_inputs['settle'].setValue(0.5)
        window.save_storage()
        saved = json.loads(storage.read_text())
        self.assertEqual(saved.pop('position_dgs'), {'move_rate': 0.8, 'return_rate': 0.6, 'settle': 0.5,
                                                     'angle': 0.0})
        self.assertEqual(saved, others)  # the Dual-Gate settings it inherits are not its to save
        # Leaving the tab saves them too.
        self.dashboard.tab_widget.setCurrentIndex(7)
        window.scan_inputs['return_rate'].setValue(0.7)
        self.dashboard.tab_widget.setCurrentIndex(5)
        self.assertEqual(json.loads(storage.read_text())['position_dgs']['return_rate'], 0.7)
        # A value_storage it cannot read is left as it is.
        storage.write_text('{not json')
        window.save_storage()
        self.assertEqual(storage.read_text(), '{not json')

    def test_position_dgs_restores_its_rates_and_settling_after_a_restart(self):
        storage = self.directory / 'value_storage'
        window = self.dashboard.position_dgs_window
        for key, value in (('move_rate', 0.8), ('return_rate', 0.6), ('settle', 0.5)):
            window.scan_inputs[key].setValue(value)
        self.close_dashboard()  # closing the GUI saves them

        def restart():
            self.station = Station()
            self.dashboard = LabMainWindow(self.station)
            return self.position_dgs_motion()
        self.assertEqual(restart(), [0.8, 0.6, 0.5])
        self.close_dashboard()
        # A value outside its box's range gives the default, never the nearest allowed value.
        data = json.loads(storage.read_text())
        data['position_dgs'] = {'move_rate': -1, 'return_rate': MAX_RAMP_RATE + 1, 'settle': 11}
        storage.write_text(json.dumps(data))
        self.assertEqual(restart(), [0.5, 0.2, 0.2])

    def test_position_dgs_ignores_saved_motion_settings_it_cannot_use(self):
        from measurements import position_dgs_gui
        storage = self.directory / 'value_storage'
        for content in ({'position_dgs': {'move_rate': 'fast', 'return_rate': True, 'settle': float('nan')}},
                        {'position_dgs': ['not', 'a', 'section']}, ['not', 'settings']):
            storage.write_text(json.dumps(content))
            self.assertEqual(position_dgs_gui.remembered_motion(), {})
        storage.write_text('{not json')
        self.assertEqual(position_dgs_gui.remembered_motion(), {})
        storage.unlink()
        self.assertEqual(position_dgs_gui.remembered_motion(), {})

    def test_position_dgs_remembers_the_settings_a_scan_starts_with(self):
        from measurements.Dual_gate_sweep_gui import MainWindow
        window = self.dashboard.position_dgs_window
        self.station.piezo300._write_voltage_step(1, 9.)
        self.station.piezo300._write_voltage_step(2, 32.)
        window.read_origin_btn.click()
        window.scan_inputs['return_rate'].setValue(0.4)
        with patch.object(MainWindow, 'begin_sweep') as begin:  # the scan passes its checks, then stops here
            window.begin_sweep()
        begin.assert_called_once()
        saved = json.loads((self.directory / 'value_storage').read_text())['position_dgs']
        self.assertEqual(saved['return_rate'], 0.4)
        self.errors.assert_not_called()

    def map_over_scanner(self, window):
        """A Vector or Scalar Map over the scanner: X 10 to 12, Y 20 to 21 (V without a calibration)."""
        window.x_param_cb.setCurrentText('position X')
        window.y_param_cb.setCurrentText('position Y')
        for box, value in ((window.x_start_spin, 10.0), (window.x_end_spin, 12.0),
                           (window.y_start_spin, 20.0), (window.y_end_spin, 21.0)):
            box.setValue(value)

    def test_vector_map_turns_its_position_axes_and_shows_them_in_microns(self):
        window = self.dashboard.pl_map_window
        self.map_over_scanner(window)
        self.assertEqual(window.scan_headers['x'].text(), 'X (V)')
        self.type_and_enter(window.angle_spin, '30')
        self.assertEqual(window.angle_spin.value(), 30)
        self.assertIn("The map's X runs along 30° and its Y along 120°", window.scan_frame_label.text())
        # A µm per V in the Measurement setup: the boxes show the same volts in µm.
        use_setup(self, scanner=ScannerCalibration(0.5, 0.25))
        setup_hub().changed.emit()
        self.assertEqual([box.value() for box in (window.x_start_spin, window.x_end_spin,
                                                  window.y_start_spin, window.y_end_spin)], [5.0, 6.0, 5.0, 5.25])
        self.assertEqual(window.scan_headers['x'].text(), 'X (µm)')
        self.assertIn('Scanner positions in µm (X 0.5 µm/V, Y 0.25 µm/V)', window.scan_frame_label.text())
        self.assertEqual(window.scan_axis_label('position X'), 'position X along 30° (µm)')
        self.assertEqual(window.scanner_params(), {'angle': 30.0,
                                                   'scanner_calibration': {'x_um_per_V': 0.5, 'y_um_per_V': 0.25}})
        window.save_storage()
        saved = json.loads((self.directory / 'value_storage').read_text())['photoluminescence_map']
        self.assertEqual((saved['x_start'], saved['angle'], saved['scanner_calibration']),
                         (5.0, 30.0, {'x_um_per_V': 0.5, 'y_um_per_V': 0.25}))

    def test_position_dgs_scans_at_an_angle_in_microns_and_checks_every_position_first(self):
        from measurements.Dual_gate_sweep_gui import MainWindow
        window = self.dashboard.position_dgs_window
        scanner = self.station.piezo300
        use_setup(self, scanner=ScannerCalibration(0.5, 0.5))
        setup_hub().changed.emit()
        self.assertEqual(window.scan_headers['start'].text(), 'Start (µm)')
        scanner._write_voltage_step(1, 10.)
        scanner._write_voltage_step(2, 20.)
        window.read_origin_btn.click()
        self.assertEqual((window.scan_inputs['x_start'].value(), window.scan_inputs['y_start'].value()), (5.0, 10.0))
        self.assertIn('X=5 µm (10 V), Y=10 µm (20 V)', window.scan_info.text())
        self.type_and_enter(window.scan_inputs['angle'], '90')
        for key, text in (('x_size', '1'), ('x_step', '0.5'), ('y_size', '0.5'), ('y_step', '0.5')):
            self.type_and_enter(window.scan_inputs[key], text)
        preview = window.scan_preview.text()
        self.assertIn('X along 90°: 5 → 6 µm (3 positions)', preview)
        self.assertIn('Y along 180°: 10 → 10.5 µm (2 positions)', preview)
        self.assertIn('Scanner X 9.0000 to 10.0000 V, Y 20.0000 to 22.0000 V', preview)
        with patch.object(MainWindow, 'begin_sweep') as begin:  # the scan passes its checks, then stops here
            window.begin_sweep()
        begin.assert_called_once()
        self.errors.assert_not_called()
        scan = window._pending_scan
        np.testing.assert_allclose(scan['x_V'], [[10, 10, 10], [9, 9, 9]])  # along +Y, then a line towards -X
        np.testing.assert_allclose(scan['y_V'], [[20, 21, 22], [20, 21, 22]])
        self.assertEqual(json.loads((self.directory / 'value_storage').read_text())['position_dgs']['angle'], 90)
        # A position beyond the Dashboard's scanner limits refuses the scan before anything moves.
        scanner.configure_motion(ScannerSettings(maximum=21.5))
        with patch.object(MainWindow, 'begin_sweep') as begin, patch.object(scanner, '_write_voltage_step') as write:
            window.begin_sweep()
        begin.assert_not_called()
        write.assert_not_called()
        self.assertTrue(window.status_lbl.text().startswith(
            'Scan blocked: scanner Y would be 22.0000 V at the position X along 90° = 6 µm'), window.status_lbl.text())
        self.errors.assert_called_once()

    def test_queued_scans_keep_their_volts_when_the_scanner_factor_changes(self):
        adapter = self.dashboard.queue_adapters['vector_map']
        window = self.dashboard.pl_map_window
        self.map_over_scanner(window)
        window.angle_spin.setValue(30.0)
        entry = adapter.capture()
        self.assertEqual((entry['angle'], entry['scanner_calibration']), (30.0, {}))
        self.assertIn(' · turned 30°', adapter.summary(entry))
        use_setup(self, scanner=ScannerCalibration(0.5, 0.25))
        setup_hub().changed.emit()
        shown = adapter.for_tab(entry)
        self.assertEqual([shown[key] for key in ('x_start', 'x_end', 'y_start', 'y_end')], [5.0, 6.0, 5.0, 5.25])
        self.assertIn('µm', adapter.summary(shown))
        self.assertEqual(adapter.problems(entry), [])
        # Queued before 6 Dec 2026: at 0°, in V.
        old = {key: value for key, value in entry.items() if key not in ('angle', 'scanner_calibration')}
        self.assertEqual(adapter.problems(old), [])
        shown = adapter.for_tab(old)
        self.assertEqual((shown['angle'], shown['x_start']), (0.0, 5.0))
        self.assertNotIn('turned', adapter.summary(old))
        # Position DGS: an old scan in V, shown in µm; a turned one is refused where it leaves the limits.
        position_dgs = self.dashboard.queue_adapters['position_dgs']
        old_scan = dict(x_start=10.0, x_size=1.0, x_step=0.5, y_start=20.0, y_size=0.0, y_step=0.1,
                        move_rate=0.5, return_rate=0.2, settle=0.2)
        shown = position_dgs.scan_for_tab(old_scan)
        self.assertEqual([shown[key] for key in ('x_start', 'x_size', 'x_step', 'y_start', 'angle')],
                         [5.0, 0.5, 0.25, 5.0, 0.0])
        self.assertEqual(position_dgs.scan_problems(old_scan), [])
        problems = position_dgs.scan_problems(dict(old_scan, angle=90.0, x_size=50.0, x_step=10.0))
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith('Scan blocked: scanner Y would be 80.0000 V at the position X along '
                                               '90° = 20 µm'), problems[0])

    def test_position_dgs_offset_button_reads_fresh_values_without_movement_or_mode_query(self):
        window = self.dashboard.position_dgs_window
        scanner = self.station.piezo300
        scanner._write_voltage_step(1, 9)
        scanner._write_voltage_step(2, 32.099)
        with patch.object(scanner, 'get_axis_status', side_effect=RuntimeError('Mode query unavailable')) as status, \
             patch.object(scanner, '_write_voltage_step') as setter:
            window.read_origin_btn.click()
            self.assertEqual(window.scan_inputs['x_start'].value(), 9)
            self.assertEqual(window.scan_inputs['y_start'].value(), 32.099)
            self.assertTrue(window._scan_origin_loaded)
            self.assertIn('copied to Start', window.scan_info.text())
            self.assertIn('SIMULATED', window.scan_info.text())
            self.assertAlmostEqual(window.scan_inputs['x_size'].value(), .1)
            self.assertAlmostEqual(window.scan_inputs['x_step'].value(), .1)
            status.assert_not_called()
            setter.assert_not_called()
            window.begin_sweep()  # Reading does not bypass movement validation.
            self.assertFalse(window.is_running)
            setter.assert_not_called()
        self.errors.assert_called_once()
        scanner._write_voltage_step(1, 9.25)
        window.read_origin_btn.click()
        self.assertEqual(window.scan_inputs['x_start'].value(), 9.25)

    def test_position_dgs_failed_offset_read_preserves_start_values_and_blocks_scan(self):
        window = self.dashboard.position_dgs_window
        window.scan_inputs['x_start'].setValue(9)
        window.scan_inputs['y_start'].setValue(32)
        with patch.object(self.station.piezo300, 'get_voltage', side_effect=[10, RuntimeError('Disconnected')]), \
             patch.object(self.station.piezo300, '_write_voltage_step') as setter:
            window.read_origin_btn.click()
            self.assertEqual(window.scan_inputs['x_start'].value(), 9)
            self.assertEqual(window.scan_inputs['y_start'].value(), 32)
            self.assertFalse(window._scan_origin_loaded)
            self.assertIn('Disconnected', window.scan_info.text())
            window.begin_sweep()
            setter.assert_not_called()
        self.assertFalse(window.is_running)

    def test_position_dgs_invalid_session_then_reconnect_refreshes_open_gui(self):
        from pyvisa.errors import InvalidSession
        self.dashboard.tab_widget.setCurrentIndex(7)
        window = self.dashboard.position_dgs_window
        old = self.station.piezo300
        other = self.station.smu
        saved = np.ones((2, 2, 512))
        window.data_spectra = saved
        with patch.object(old, 'get_voltage', side_effect=InvalidSession()):
            window.read_origin_btn.click()
        self.assertFalse(window._scan_origin_loaded)
        self.assertIn('connection is closed', window.scan_info.text())
        self.assertIn('Connect / Retry', window.scan_info.text())
        self.assertTrue(self.dashboard.prepare_device_change())
        remove_device(self.station, 'piezo300')
        configure_device(self.station, 'piezo300', 'Simulation')
        new = self.station.piezo300
        new._write_voltage_step(1, 9.25)
        new._write_voltage_step(2, 32.099)
        with patch.object(new, '_write_voltage_step') as move:
            self.dashboard.finish_device_change()
            move.assert_not_called()
        self.assertTrue(window._scan_origin_loaded)
        self.assertEqual(window.scan_inputs['x_start'].value(), 9.25)
        self.assertEqual(window.scan_inputs['y_start'].value(), 32.099)
        self.assertIn('copied to Start', window.scan_info.text())
        self.assertIs(window.data_spectra, saved)
        self.assertIs(self.station.smu, other)
        self.assertIs(self.dashboard.position_tab.scanner_controller, new)
        self.errors.assert_not_called()

    def test_position_dgs_preview_explains_span_steps_and_limit_after_read(self):
        window = self.dashboard.position_dgs_window
        self.station.piezo300.set_voltage(1, 9)
        window.read_origin_btn.click()
        window.scan_inputs['x_size'].setValue(.2)
        window.scan_inputs['x_step'].setValue(.1)
        window.scan_inputs['y_size'].setValue(0)
        self.assertIn('X: 9 → 9.2 V (3 positions)', window.scan_preview.text())
        self.assertIn('3 positions total', window.scan_preview.text())
        self.station.piezo300._voltages[1] = 61  # External controller change, outside software limits.
        window.read_origin_btn.click()
        self.assertEqual(window.scan_inputs['x_start'].value(), 61)
        self.assertIn('Scan settings invalid', window.scan_preview.text())
        with patch.object(self.station.piezo300, '_write_voltage_step') as setter:
            window.begin_sweep()
            setter.assert_not_called()
        self.errors.assert_called_once()

    def test_position_dgs_over_limit_fails_before_scanner_or_gate_writes(self):
        window = self.dashboard.position_dgs_window
        window.read_scan_origin()
        window.scan_inputs['x_start'].setValue(59.9)
        window.scan_inputs['x_size'].setValue(0.2)
        with patch.object(self.station.piezo300, '_write_voltage_step') as move, \
             patch.object(self.station.smu.ch1.volt, 'set') as gate:
            window.begin_sweep()
            move.assert_not_called()
            gate.assert_not_called()
        self.assertFalse(window.is_running)
        self.assertIsNone(window.store)
        self.assertIn('60', window.status_lbl.text())
        self.errors.assert_called_once()

    def test_position_dgs_stop_keeps_partial_data_without_return_motion(self):
        window = self.dashboard.position_dgs_window
        self.dashboard.tab_widget.setCurrentIndex(7)
        for axis in (1, 2):
            getattr(window, f'c{axis}_pts').setValue(1)
            getattr(window, f'c{axis}_start').setValue(0)
        window.scan_inputs['x_size'].setValue(.01)
        window.scan_inputs['x_step'].setValue(.01)
        window.scan_inputs['y_size'].setValue(0)
        window.scan_inputs['settle'].setValue(0)
        window.settling_box.setValue(0)
        window.exposure_box.setValue(.001)
        waiting, release = threading.Event(), threading.Event()
        acquire = self.station.camera.remote_lf.get_spectrum
        calls = []
        def spectrum():
            calls.append(1)
            if len(calls) == 2:
                waiting.set()
                release.wait(timeout=5)
            return acquire()
        with patch.object(self.station.camera.remote_lf, 'get_spectrum', side_effect=spectrum):
            try:
                window.begin_sweep()
                self.wait_for(waiting.is_set)
                window.pause_sweep()
                self.assertTrue(window.is_paused)
                self.assertFalse(window.read_origin_btn.isEnabled())
                self.assertFalse(self.dashboard.prepare_device_change())
                window.reset_sweep()
            finally:
                release.set()
                self.wait_for(lambda: not window.is_running)
        with h5py.File(window.store.path) as data:
            self.assertEqual(data.attrs['status'], 'interrupted')
            self.assertEqual(np.count_nonzero(data['measured_mask']), 1)
        self.assertAlmostEqual(self.station.piezo300.get_voltage(1), .01)
        self.assertTrue(window.save_btn.isEnabled())
        self.errors.assert_not_called()

    def test_position_dgs_acquisition_failure_retains_first_point(self):
        window = self.dashboard.position_dgs_window
        self.dashboard.tab_widget.setCurrentIndex(7)
        for axis in (1, 2):
            getattr(window, f'c{axis}_pts').setValue(1)
            getattr(window, f'c{axis}_start').setValue(0)
        window.scan_inputs['x_size'].setValue(.01)
        window.scan_inputs['x_step'].setValue(.01)
        window.scan_inputs['y_size'].setValue(0)
        window.scan_inputs['settle'].setValue(0)
        window.exposure_box.setValue(.001)
        window.settling_box.setValue(0)
        acquire = self.station.camera.remote_lf.get_spectrum
        calls = []
        def spectrum():
            calls.append(1)
            if len(calls) == 2: raise RuntimeError('Simulated camera disconnect')
            return acquire()
        with patch.object(self.station.camera.remote_lf, 'get_spectrum', side_effect=spectrum):
            window.begin_sweep()
            self.wait_for(lambda: not window.is_running)
        with h5py.File(window.store.path) as data:
            self.assertEqual(data.attrs['status'], 'error')
            self.assertIn('disconnect', data.attrs['error'])
            self.assertEqual(np.count_nonzero(data['measured_mask']), 1)
        self.assertAlmostEqual(self.station.piezo300.get_voltage(1), .01)
        self.errors.assert_called_once()

    def test_live_error_stops_cleanly_without_saving_old_data(self):
        window = self.dashboard.single_window
        saved = np.array([11., 12.])
        window.signal_x = np.array([700., 701.])
        window.signal_y = saved
        with patch.object(self.station.camera.remote_lf, "get_latest_preview_data", side_effect=RuntimeError("Camera disconnected")):
            window.run_btn.click()
            self.wait_for(lambda: not window.is_running)
        self.errors.assert_called_once()
        self.assertIn("Camera disconnected", window.status_lbl.text())
        self.assertIs(window.signal_y, saved)
        self.assertEqual(list(self.directory.rglob("*.h5")), [])
        self.assertTrue(window.run_btn.isEnabled())


if __name__ == "__main__":
    unittest.main()
