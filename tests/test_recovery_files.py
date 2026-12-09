"""Recovery (autosave) files when the Measurement setup's data folder is on a network drive: a run
writes its file on this computer, so that a network drop cannot interrupt it, and the file moves
into the data folder's YYYY-MM-DD/autosave when the run ends (measurement_data_paths.
move_recovery_file). Until 9 Dec 2026 the files stayed in the code folder's data folder."""
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import h5py
import numpy as np

import measurement_data_paths as paths
import test_capacitance as capacitance_checks
import test_dashboard_workflow as dashboard_checks
import test_map_currents as map_checks

STARTED = datetime(2026, 12, 9, 16, 30).astimezone()
POSITION_DGS_TAB = 7


def use_network_folder(test, share):
    """``share`` is the data folder, and a network drive, until the test ends."""
    paths.set_data_folder(share)
    test.addCleanup(paths.set_data_folder, None)
    patcher = patch.object(paths, "is_network_path", side_effect=lambda path: Path(path) == Path(share))
    patcher.start()
    test.addCleanup(patcher.stop)


class MoveRecoveryFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.code, self.share = Path(directory.name) / "code", Path(directory.name) / "share"
        use_network_folder(self, self.share)

    def recovery_file(self, content=b"run", name="2026_12_09_autosave_gate_sweep_163000.h5"):
        directory = Path(paths.measurement_data_dir(self.code, STARTED, autosave=True))
        self.assertEqual(directory, self.code / "data" / "2026-12-09" / "autosave")  # where the run writes it
        path = directory / name
        path.write_bytes(content)
        return path

    def test_after_the_run_the_file_moves_into_the_data_folder(self):
        local = self.recovery_file()
        with patch("builtins.print") as log:
            moved = paths.move_recovery_file(str(local), self.code)
        self.assertEqual(Path(moved), self.share / "2026-12-09" / "autosave" / local.name)
        self.assertEqual(Path(moved).read_bytes(), b"run")
        self.assertFalse(local.exists())
        self.assertEqual(list(self.share.rglob("*.part")), [])
        self.assertIn(f"moved to the data folder: {moved}", log.call_args.args[0])

    def test_a_file_in_the_data_folder_is_never_replaced(self):
        with patch("builtins.print"):
            first = paths.move_recovery_file(self.recovery_file(b"first"), self.code)
            second = paths.move_recovery_file(self.recovery_file(b"second"), self.code)
        self.assertEqual(Path(second).name, "2026_12_09_autosave_gate_sweep_163000_2.h5")
        self.assertEqual((Path(first).read_bytes(), Path(second).read_bytes()), (b"first", b"second"))

    def test_the_file_stays_here_when_the_data_folder_cannot_be_reached(self):
        local = self.recovery_file()

        def network_drop(source, target):
            Path(target).write_bytes(b"ru")  # the share went away during the copy
            raise OSError("The specified network name is no longer available")
        with patch.object(paths.shutil, "copyfile", side_effect=network_drop), patch("builtins.print") as log:
            self.assertEqual(paths.move_recovery_file(str(local), self.code), str(local))
        self.assertEqual(local.read_bytes(), b"run")
        self.assertEqual([path for path in self.share.rglob("*") if path.is_file()], [])  # no partial copy
        self.assertIn(f"stays on this computer, {local}", log.call_args.args[0])
        self.assertIn("network name is no longer available", log.call_args.args[0])

    def test_a_local_copy_that_cannot_be_deleted_is_reported(self):
        local = self.recovery_file()
        with patch.object(Path, "unlink", side_effect=PermissionError("in use")), patch("builtins.print") as log:
            moved = paths.move_recovery_file(local, self.code)
        self.assertEqual(Path(moved).read_bytes(), b"run")  # the data folder's copy is the one used
        self.assertTrue(local.exists())
        self.assertIn(f"its local copy {local} could not be deleted", log.call_args.args[0])

    def test_any_other_file_stays_where_it_is(self):
        local = self.recovery_file()
        saved = self.code / "data" / "2026-12-09" / "saved.h5"  # not a recovery file
        saved.write_bytes(b"saved")
        missing = local.with_name("missing.h5")
        self.assertEqual(paths.move_recovery_file(saved, self.code), str(saved))
        self.assertEqual(paths.move_recovery_file(missing, self.code), str(missing))
        self.assertIsNone(paths.move_recovery_file(None, self.code))  # the run saved nothing
        # A data folder on this computer: the run wrote its file there, and nothing moves.
        paths.set_data_folder(self.code / "data" / "G15")
        self.assertEqual(paths.move_recovery_file(local, self.code), str(local))
        self.assertTrue(local.exists() and saved.exists())
        self.assertFalse(self.share.exists())


class RecoveryFileRunTests(unittest.TestCase):
    """The dashboard over simulated devices, its data folder on a (pretend) network drive."""
    setUpClass = classmethod(dashboard_checks.DashboardWorkflowTests.setUpClass.__func__)
    close_dashboard = dashboard_checks.DashboardWorkflowTests.close_dashboard
    wait_for = dashboard_checks.DashboardWorkflowTests.wait_for
    gate_sweep = dashboard_checks.DashboardWorkflowTests.gate_sweep
    scan = map_checks.MapCurrentPageTests.scan
    capacitance = capacitance_checks.CapacitanceDashboardTests.window
    run_to_end = capacitance_checks.CapacitanceDashboardTests.run_to_end

    def setUp(self):
        dashboard_checks.DashboardWorkflowTests.setUp(self)
        self.share = self.directory / "share"
        use_network_folder(self, self.share)

    def assert_in_data_folder(self, path):
        """The run's file is in the data folder's dated autosave folder, and none stayed here."""
        self.assertIsNotNone(path)
        path = Path(path)
        self.assertTrue(path.is_file(), path)
        self.assertEqual((path.parent.name, path.parent.parent.parent), ("autosave", self.share))
        self.assertEqual(list((self.directory / "data").rglob("*.h5")), [])
        return path

    def test_a_dual_gate_run_ends_with_its_file_in_the_data_folder(self):
        window = self.gate_sweep((2, 2))
        window.begin_sweep()
        self.wait_for(lambda: not window.is_running, timeout=10)
        with h5py.File(self.assert_in_data_folder(window.last_autosave_path)) as data:
            self.assertEqual(data["spectra"].shape, (2, 2, 512))
        self.errors.assert_not_called()

    def test_runs_keep_their_files_here_when_the_data_folder_cannot_be_reached(self):
        # Nothing can be made in the "share", as on a network drive that went away. Until 9 Dec 2026
        # these tabs made the share's dated folder before writing even a local autosave, so the
        # autosave failed with it.
        self.share.write_text("not a folder")
        runs = [(self.gate_sweep((2, 2)), None)]
        runs += [(self.dashboard.pl_map_window, map_checks.VECTOR_TAB),
                 (self.dashboard.scalar_map_window, map_checks.SCALAR_TAB)]
        for window, tab in runs:
            with self.subTest(window=type(window).__name__), patch("builtins.print") as log:
                if tab is None:
                    window.begin_sweep()
                    self.wait_for(lambda: not window.is_running, timeout=10)
                else:
                    self.scan(window, tab, (10.0, 12.0, 2), (20.0, 21.0, 2))
                path = Path(window.last_autosave_path)
                self.assertTrue(path.is_file(), path)
                self.assertEqual(path.parent, self.directory / "data" / path.parent.parent.name / "autosave")
                said = [str(call.args[0]) for call in log.call_args_list if call.args]
                self.assertTrue(any(f"stays on this computer, {path}" in line for line in said), said)
        self.errors.assert_not_called()

    def test_the_maps_end_with_their_files_in_the_data_folder(self):
        for tab, window in ((map_checks.VECTOR_TAB, self.dashboard.pl_map_window),
                            (map_checks.SCALAR_TAB, self.dashboard.scalar_map_window)):
            with self.subTest(tab=tab):
                self.scan(window, tab, (10.0, 12.0, 2), (20.0, 21.0, 2))
                with h5py.File(self.assert_in_data_folder(window.last_autosave_path)) as data:
                    self.assertTrue(np.all(data["measured_mask"][()]))
        self.errors.assert_not_called()

    def test_a_capacitance_map_ends_with_its_file_in_the_data_folder(self):
        window = self.capacitance(x_points=3)
        paths.set_data_folder(self.share)  # the setup of capacitance() has no data folder
        self.run_to_end(window)
        self.assertEqual(window.run_outcome, "complete", window.run_message)
        with h5py.File(self.assert_in_data_folder(window.last_autosave_path)) as data:
            self.assertEqual(data.attrs["status"], "complete")
        self.errors.assert_not_called()

    def test_a_spectrum_ends_with_its_file_in_the_data_folder(self):
        window = self.dashboard.single_window
        window.signal_x, window.signal_y = np.array([700.0, 701.0]), np.array([12.0, 34.0])
        window.trigger_autosave()
        self.assert_in_data_folder(window.last_autosave_path)

    def test_a_position_scan_streams_here_and_its_file_moves_when_it_ends(self):
        window = self.dashboard.position_dgs_window
        scanner = self.station.piezo300
        scanner._write_voltage_step(1, 9.0)
        scanner._write_voltage_step(2, 32.0)
        self.dashboard.tab_widget.setCurrentIndex(POSITION_DGS_TAB)
        for axis, start, end, points in ((1, -0.01, 0.01, 2), (2, 0.02, 0.03, 2)):
            getattr(window, f"c{axis}_start").setValue(start)
            getattr(window, f"c{axis}_end").setValue(end)
            getattr(window, f"c{axis}_pts").setValue(points)
        for axis in ("x", "y"):
            window.scan_inputs[axis + "_size"].setValue(0.01)
            window.scan_inputs[axis + "_step"].setValue(0.01)
        window.scan_inputs["settle"].setValue(0)
        window.exposure_box.setValue(0.001)
        window.settling_box.setValue(0)
        window.begin_sweep()
        local = Path(window.store.path)
        self.assertTrue(local.is_relative_to(self.directory / "data" / local.parent.parent.name / "autosave"))
        self.wait_for(lambda: not window.is_running, timeout=20)
        self.assertTrue(window.sweep_worker.completed)
        path = self.assert_in_data_folder(window.store.path)
        self.assertEqual(path.name, local.name)
        self.assertFalse(local.exists())
        self.assertEqual(window.status_lbl.toolTip(), str(path))
        with h5py.File(path) as data:
            self.assertEqual(data.attrs["status"], "complete")
            self.assertTrue(data["measured_mask"][()].all())
        self.errors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
