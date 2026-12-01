"""Channel limits in Dual Gate sweeps and Position DGS, with fake instruments only."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PyQt6 import QtCore

import channel_limits as cl
from gate_safety import DEFAULT_GATE_LIMITS_V, GATE_MAX_ABS_VOLTAGE_V, validate_gate_limits
from measurements import Dual_gate_sweep_gui as dgs
from position_dgs import PositionSweepWorker

DIRECT = QtCore.Qt.ConnectionType.DirectConnection


def limits(ch1=(-1.0, 1.0), ch2=(-1.0, 1.0), differences=()):
    return cl.ChannelLimits({'smu:1': ch1, 'smu:2': ch2}, differences=differences)


class GateWindowTests(unittest.TestCase):
    def test_window_includes_0_v_and_stays_within_the_instrument_range(self):
        self.assertEqual(validate_gate_limits(*DEFAULT_GATE_LIMITS_V), (-1.0, 1.0))
        self.assertEqual(validate_gate_limits("-3", 4, 1), (-3.0, 4.0))
        self.assertEqual(validate_gate_limits(0, 0), (0.0, 0.0))
        self.assertEqual(validate_gate_limits(-GATE_MAX_ABS_VOLTAGE_V, GATE_MAX_ABS_VOLTAGE_V),
                         (-GATE_MAX_ABS_VOLTAGE_V, GATE_MAX_ABS_VOLTAGE_V))
        self.assertEqual(validate_gate_limits(-10, 10, max_abs=10), (-10.0, 10.0))
        for lowest, highest, side in ((0.5, 4, "lowest"), (-GATE_MAX_ABS_VOLTAGE_V - 1, 4, "lowest"),
                                      (float("nan"), 4, "lowest"), (-3, -0.5, "highest"),
                                      (-3, GATE_MAX_ABS_VOLTAGE_V + 1, "highest"), (-3, float("inf"), "highest")):
            with self.subTest(lowest=lowest, highest=highest), \
                    self.assertRaisesRegex(ValueError, f"Channel 2: the {side} voltage must be between"):
                validate_gate_limits(lowest, highest, 2)
        with self.assertRaisesRegex(ValueError, r"uVoltDAQ DAC1: the highest voltage must be between 0 V and \+10 V"):
            validate_gate_limits(-1, 11, max_abs=10, label="uVoltDAQ DAC1")

    def test_matrix_points_outside_the_limits_are_skipped_and_only_an_empty_sweep_is_blocked(self):
        # VG1 = V1 + V2 and VG2 = V1 - V2, so V1 = (VG1 + VG2) / 2 and V2 = (VG1 - VG2) / 2:
        # over this rectangle both range from -1 V to +5 V. Until 26 Nov 2026 a single point
        # outside a window blocked the sweep; now only that point is skipped.
        params = dict(a=1., b=1., c=1., d=-1., c1_start=0., c1_end=8., c1_pts=5,
                      c2_start=-2., c2_end=2., c2_pts=3)
        self.assertEqual(dgs.validate_dgs_parameters({**params, 'channel_limits': limits((-1, 5), (-1, 5))}).skipped, 0)
        plan = dgs.validate_dgs_parameters({**params, 'channel_limits': limits((-0.5, 5), (-1, 5))})
        self.assertEqual(np.argwhere(~plan.in_limits).tolist(), [[0, 0]])  # V1 = -1 V at c1 = 0, c2 = -2
        plan = dgs.validate_dgs_parameters({**params, 'channel_limits': limits((-1, 5), (-1, 4))})
        self.assertEqual(np.argwhere(~plan.in_limits).tolist(), [[0, 4]])  # V2 = +5 V at c1 = 8, c2 = -2
        with self.assertRaisesRegex(ValueError, r"^No point of this sweep is within the channel limits"):
            dgs.validate_dgs_parameters({**params, 'c1_start': 6., 'channel_limits': limits((-1, 5), (-1, 1))})


class FakeGate:
    """A gate output that remembers its voltage and every ramp target."""

    def __init__(self, axis, log):
        self.axis, self.log, self.value = axis, log, 0.0
        self.ramp_stop_requested = False
        self.set_r = SimpleNamespace(volt=self.ramp)

    def ramp(self, target):
        self.value = float(target)
        self.log.append((self.axis, self.value))

    def volt(self):
        return self.value

    def source_mode(self):
        return 'VOLT'

    def output(self):
        return True

    def measure_curr(self):
        return 0.0

    def measure_volt(self):
        return self.value


class SweepWorkerLimitTests(unittest.TestCase):
    def setUp(self):
        self.params = dict(a=1., b=0., c=0., d=1., c1_start=0., c1_end=.3, c1_pts=4,
                           c2_start=0., c2_end=.1, c2_pts=2, sweep_mode='Hold C2, sweep C1',
                           serpentine=False, exposure_time=.01, settling_time=0., num_pixels=3,
                           num_spectra=1, channel_limits=limits((-1.0, 0.25), (-1.0, 1.0)))
        self.station = SimpleNamespace(smu=Mock(), camera=Mock(), monochromator=Mock(),
                                       piezo300=Mock(spec=['get_axis_status', 'get_voltage', 'set_voltage']))
        for axis in (1, 2):
            channel = getattr(self.station.smu, f'ch{axis}')
            channel.source_mode.return_value = 'VOLT'
            channel.volt.return_value = 0.
            channel.ramp_stop_requested = False
            channel.output.return_value = True
            channel.measure_curr.return_value = 0.
            channel.measure_volt.return_value = 0.
        offsets = {1: 9., 2: 32.}
        self.station.piezo300.get_axis_status.side_effect = lambda axis: {'offset': offsets[axis], 'mode': 'off'}
        self.station.piezo300.get_voltage.side_effect = offsets.__getitem__
        self.enterContext(patch.object(dgs, 'acquire_sweep_spectrum', return_value=(np.ones(3), np.ones((1, 3)))))
        self.enterContext(patch.object(dgs.os.path, 'exists', return_value=False))

    def run_sweep(self):
        worker = dgs.SweepWorker(self.station, self.params)
        errors, points = [], []
        worker.error_occurred.connect(errors.append, DIRECT)
        worker.point_measured.connect(lambda *point: points.append(point), DIRECT)
        worker._do_run()
        return errors, points

    def test_points_beyond_a_limit_are_skipped_and_never_written(self):
        # c1 = 0.3 V is above Keysight CH1's +0.25 V: both rows skip it and measure the rest.
        errors, points = self.run_sweep()
        self.assertEqual(errors, [])
        self.assertEqual([(i, j) for i, j, *_ in points], [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)])
        targets = [call.args[0] for call in self.station.smu.ch1.set_r.volt.call_args_list]
        self.assertLessEqual(max(targets), 0.25)

    def test_a_sweep_with_no_point_within_the_limits_never_writes(self):
        self.params.update(c1_start=0.3, c1_end=0.5)
        errors, points = self.run_sweep()
        self.assertIn("No point of this sweep is within the channel limits (channel 1 -1 to +0.25 V",
                      " ".join(errors))
        self.assertEqual(points, [])
        self.station.smu.ch1.set_r.volt.assert_not_called()
        self.station.smu.ch2.set_r.volt.assert_not_called()
        self.station.camera.exposure_time.assert_not_called()

    def test_each_point_is_checked_again_before_its_ramp(self):
        # Even if the plan held a point beyond the limit, its own check stops the sweep there.
        unlimited = dgs.plan_sweep({**self.params, 'channel_limits': cl.ChannelLimits.instrument_ranges()})
        worker = dgs.SweepWorker(self.station, self.params)
        errors, points = [], []
        worker.error_occurred.connect(errors.append, DIRECT)
        worker.point_measured.connect(lambda *point: points.append(point), DIRECT)
        with patch.object(dgs, 'validate_dgs_parameters', return_value=unlimited):
            worker._do_run()
        self.assertIn("Keysight CH1 would reach +0.3 V, above its highest allowed +0.25 V", " ".join(errors))
        self.assertEqual(len(points), 3)  # 0, 0.1 and 0.2 V; not 0.3 V
        targets = [call.args[0] for call in self.station.smu.ch1.set_r.volt.call_args_list]
        self.assertLessEqual(max(targets), 0.25)

    def test_negative_side_has_its_own_limit(self):
        self.params.update(c1_start=-0.3, c1_end=0.3, channel_limits=limits((-0.2, 1.0)))
        errors, points = self.run_sweep()
        self.assertEqual(errors, [])
        self.assertEqual(sorted({round(point[2], 6) for point in points}), [-0.1, 0.1, 0.3])  # not -0.3 V
        targets = [call.args[0] for call in self.station.smu.ch1.set_r.volt.call_args_list]
        self.assertGreaterEqual(min(targets), -0.2)

    def test_sweep_within_the_limits_runs_every_point(self):
        self.params['channel_limits'] = limits((0.0, 0.3), (0.0, 0.1))
        errors, points = self.run_sweep()
        self.assertEqual(errors, [])
        self.assertEqual(len(points), 8)

    def test_a_difference_limit_between_the_gates_holds_on_every_ramp(self):
        # n = V1 + V2 swept at p = V1 - V2 = 0.1 V, with |V1 - V2| <= 0.15 V: both gates rise by
        # 0.1 V from point to point, and V1 first would put them 0.2 V apart on the way.
        log = []
        gates = {1: FakeGate(1, log), 2: FakeGate(2, log)}
        self.params.update(a=1., b=1., c=1., d=-1., c1_start=0., c1_end=0.6, c1_pts=4,
                           c2_start=0.1, c2_end=0.1, c2_pts=1,
                           channel_limits=limits((-1, 1), (-1, 1), [('smu:1', 'smu:2', 0.15)]))
        worker = dgs.SweepWorker(self.station, self.params)
        errors, points = [], []
        worker.error_occurred.connect(errors.append, DIRECT)
        worker.point_measured.connect(lambda *point: points.append(point), DIRECT)
        with patch.object(dgs.SweepWorker, 'gate', lambda worker, axis: gates[axis]):
            worker._do_run()
        self.assertEqual(errors, [])
        self.assertEqual(len(points), 4)
        state = {1: 0.0, 2: 0.0}
        for axis, value in log:
            state[axis] = value
            self.assertLessEqual(abs(state[1] - state[2]), 0.15 + 1e-9, log)
        # From (0, 0) V1 goes first, as always; from each point to the next, V2 does.
        self.assertEqual([(axis, round(value, 9)) for axis, value in log],
                         [(1, 0.05), (2, -0.05), (2, 0.05), (1, 0.15), (2, 0.15), (1, 0.25), (2, 0.25), (1, 0.35)])

    def test_the_final_ramp_to_0_v_keeps_a_difference_limit(self):
        log = []
        gates = {1: FakeGate(1, log), 2: FakeGate(2, log)}
        gates[1].value, gates[2].value = 0.3, 0.6
        self.params.update(channel_limits=limits((-1, 1), (-1, 1), [('smu:1', 'smu:2', 0.3)]))
        worker = dgs.SweepWorker(self.station, self.params)
        with patch.object(dgs.SweepWorker, 'gate', lambda worker, axis: gates[axis]):
            self.assertTrue(worker.ramp_gates_to_zero())
        self.assertEqual((gates[1].value, gates[2].value), (0.0, 0.0))
        state = {1: 0.3, 2: 0.6}
        for axis, value in log:
            state[axis] = value
            self.assertLessEqual(abs(state[1] - state[2]), 0.3 + 1e-9)
        self.assertEqual(log[0][0], 2)  # V1 first would put them 0.31 V apart

    def test_position_scan_with_no_gate_point_within_the_limits_never_moves(self):
        self.params.update(c1_start=0.3, c1_end=0.5)
        scan = dict(x=np.array([9.]), y=np.array([32.]), move_rate=.5, return_rate=.2, settle=0)
        store = Mock()
        worker = PositionSweepWorker(self.station, self.params, scan, store)
        worker.run()
        self.assertIn("No point of this sweep is within the channel limits", worker.failure)
        self.station.smu.ch1.set_r.volt.assert_not_called()
        self.station.piezo300.set_voltage.assert_not_called()

    def test_position_scan_measures_only_gate_points_within_the_limits(self):
        scan = dict(x=np.array([9.]), y=np.array([32.]), move_rate=.5, return_rate=.2, settle=0)
        store = Mock()
        store.position_finished.return_value = True
        worker = PositionSweepWorker(self.station, self.params, scan, store)
        worker.run()
        self.assertEqual(worker.failure, '')
        self.assertTrue(worker.completed)  # 6 of the 8 gate points: c1 = 0.3 V is beyond +0.25 V
        written = [call.args[2] for call in store.write_point.call_args_list]  # (i, j, c1, c2, ...)
        self.assertEqual(sorted((point[0], point[1]) for point in written),
                         [(i, j) for i in range(3) for j in range(2)])


if __name__ == '__main__':
    unittest.main()
