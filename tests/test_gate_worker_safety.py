"""Whole-grid gate safety and ramp/settle/acquire ordering on fake devices."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import types
import unittest
from unittest.mock import Mock, patch
import numpy as np

import channel_limits as cl
import sweep_variables as sv

# s = CH1 + CH2 and d = CH1 - CH2; c = (CH1 - CH2) / 2 and q = (CH1 + CH2) / 2; h = CH1 / 2.
SUM_DIFF = sv.Variables([sv.Variable.define("s", {"smu:1": 1, "smu:2": 1}),
                         sv.Variable.define("d", {"smu:1": 1, "smu:2": -1})])
HALVES = sv.Variables([sv.Variable.define("c", {"smu:1": .5, "smu:2": -.5}),
                       sv.Variable.define("q", {"smu:1": .5, "smu:2": .5}),
                       sv.Variable.define("h", {"smu:1": .5})])
from gate_safety import GateRampCancelled, GATE_MAX_ABS_VOLTAGE_V
from measurements import B_V_sweep_gui as bv_module
from measurements import photoluminescence_map_gui as pl_module
from measurements import scalar_map_gui as scalar_module


class FakeChannel:
    def __init__(self, number, events):
        self.channel_num = number
        self.events = events
        self.ramp_stop_requested = False
        self.mode = 'VOLT'
        self.value = 0.0
        self.source_mode = lambda: self.mode
        self.volt = lambda: self.value
        self.measure_volt = lambda: self.value
        self.measure_curr = lambda: 0.0
        self.set_r = types.SimpleNamespace(volt=Mock(side_effect=self.ramp))

    def ramp(self, target):
        self.events.append(('ramp', self.channel_num, target))
        self.value = target

    def output(self, *args):
        if args:
            self.events.append(('output', self.channel_num, args[0]))
        return True

    def enforce_current_compliance(self):
        self.events.append(('compliance', self.channel_num))


class FakeMagnet:
    """Reaches its target at goto_set, unless ``stuck``; it never reports sweeping."""
    simulated = True
    _sim_sweep_rate = 60.0
    SWITCH_HEATER_FITTED = False

    def __init__(self, events):
        self.events = events
        self.value = self.target = 0.0
        self.stuck = False

    def field_sweep_rate(self, *args):
        if not args:
            return 60
        self.events.append(('magnet_rate', args))

    def output_field(self):
        return self.value

    def is_sweeping(self):
        return False

    def activity(self):
        return 'hold'

    def field(self, value):
        self.events.append(('magnet', value))

    def target_field_param(self, value):
        self.events.append(('magnet_target', value))
        self.target = value

    def goto_set(self):
        self.events.append(('magnet_go',))
        if not self.stuck:
            self.value = self.target

    def hold(self):
        self.events.append(('magnet_hold',))


class GateWorkerSafetyTests(unittest.TestCase):
    def setUp(self):
        guard = patch('pyvisa.ResourceManager', side_effect=AssertionError('Physical hardware forbidden'))
        guard.start()
        self.addCleanup(guard.stop)
        self.events = []
        self.errors = []
        smu = types.SimpleNamespace(
            ch1=FakeChannel(1, self.events), ch2=FakeChannel(2, self.events),
            simulated=True, return_to_local=lambda: None,
            enforce_current_compliance=lambda: self.events.append(('compliance',)),
        )
        # The fake magnet is at its field once goto_set returns: B/V need not wait for its sweep status.
        start_wait = patch.object(bv_module, 'FIELD_START_WAIT_S', 0)
        start_wait.start()
        self.addCleanup(start_wait.stop)
        self.station = types.SimpleNamespace(
            smu=smu, magnet=FakeMagnet(self.events),
            camera=types.SimpleNamespace(
                num_frames=lambda value: self.events.append(('camera_frames', value)),
                exposure_time=lambda value: self.events.append(('camera_exposure', value))),
            monochromator=types.SimpleNamespace(wavelength=lambda: 800),
            powermeter=types.SimpleNamespace(power=self.acquire_power),
            piezo300=types.SimpleNamespace(simulated=True,
                set_voltage=lambda axis, value: self.events.append(('piezo', axis, value))),
        )
        for module in (bv_module, pl_module):
            acquire = patch.object(module, 'acquire_sweep_spectrum', side_effect=self.acquire)
            acquire.start()
            self.addCleanup(acquire.stop)

    def acquire(self, *args, **kwargs):
        self.events.append(('acquire',))
        return np.zeros(4), np.zeros((1, 4))

    def acquire_power(self):
        self.events.append(('acquire',))
        return 1e-9

    def map_worker(self, module, **overrides):
        params = dict(x_start=0, x_end=.1, x_pts=2, y_start=0, y_end=0, y_pts=1,
                      x_param='V1', y_param='V2', settling_time=0,
                      num_pixels=4, wl_axis=np.arange(4), num_spectra=1)
        params.update(overrides)
        cls = module.PLMapWorker if module is pl_module else module.ScalarMapWorker
        worker = cls(self.station, params)
        worker.error.connect(self.errors.append)
        return worker

    def bv_worker(self, **overrides):
        # CH1 swept, CH2 held at 0 V (what "Control = 1*CH1 + 0*CH2" did before 27 Nov 2026).
        params = dict(variables=sv.Variables(), sweep_variable='CH1', held=[('CH2', 0.0)], present={},
                      v_start=0, v_end=.1, v_pts=2,
                      b_start=0, b_end=0, b_pts=1,
                      variable_order='Hold B, scan Control', serpentine=False,
                      settling_time=0, exposure_time=.01, num_pixels=4,
                      faraday_comp=False, faraday_rot=0, end_ramp_zero=False,
                      end_ramp_ground=False, num_spectra=1, wl_axis=np.arange(4))
        params.update(overrides)
        worker = bv_module.BVSweepWorker(self.station, params)
        worker.error_occurred.connect(self.errors.append)
        return worker

    def assert_difference_kept(self, limit):
        """Replay every ramp: |CH1 - CH2| never went beyond the limit in between."""
        state = {1: 0.0, 2: 0.0}
        for event in self.events:
            if event[0] == 'ramp':
                state[event[1]] = event[2]
                self.assertLessEqual(abs(state[1] - state[2]), limit + 1e-9, self.events)

    def test_maps_and_bv_refuse_targets_beyond_the_channel_limits_before_any_device_changes(self):
        # The Measurement setup's limits since 26 Nov 2026; before, only the SMU's +/-210 V.
        limits = cl.ChannelLimits({'smu:1': (-0.05, 0.05), 'smu:2': (-1, 1)})
        for module in (pl_module, scalar_module):
            with self.subTest(module=module.__name__):
                self.events.clear()
                self.errors.clear()
                self.map_worker(module, channel_limits=limits).run()
                self.assertIn('Map blocked: Keysight CH1 would reach +0.1 V, above its highest allowed +0.05 V',
                              ' '.join(self.errors))
                self.assertEqual([event for event in self.events if event[0] in ('ramp', 'acquire')], [])
        self.events.clear()
        self.errors.clear()
        self.bv_worker(channel_limits=limits).run()
        self.assertIn('B/V sweep blocked: Keysight CH1 would reach +0.1 V', ' '.join(self.errors))
        self.assertEqual([event for event in self.events if event[0] in ('ramp', 'magnet_rate', 'camera_exposure')], [])

    def test_maps_and_bv_keep_a_difference_limit_on_every_ramp(self):
        # Both channels move together (CH1 = CH2), 0.1 V per point: whole ramps one after the
        # other would put them 0.1 V apart, beyond 0.06 V, so the moves come in smaller steps.
        limits = cl.ChannelLimits({'smu:1': (-1, 1), 'smu:2': (-1, 1)}, differences=[('smu:1', 'smu:2', 0.06)])
        for module in (pl_module, scalar_module):
            with self.subTest(module=module.__name__):
                self.events.clear()
                self.errors.clear()
                self.station.smu.ch1.value = self.station.smu.ch2.value = 0.0
                # s = CH1 + CH2 from 0 to 0.2 V with d = CH1 - CH2 held at 0: CH1 = CH2 = s / 2.
                self.map_worker(module, x_param='s', y_param='B', x_end=.2, variables=SUM_DIFF, held=[('d', 0.0)],
                                channel_limits=limits).run()
                self.assertEqual(self.errors, [])
                self.assertEqual((self.station.smu.ch1.value, self.station.smu.ch2.value), (0.1, 0.1))
                self.assert_difference_kept(0.06)
        self.events.clear()
        self.station.smu.ch1.value = self.station.smu.ch2.value = 0.0
        # s = CH1 + CH2 from 0 to 0.2 V with d = CH1 - CH2 held at 0: CH1 = CH2 = s / 2.
        self.bv_worker(variables=SUM_DIFF, sweep_variable='s', held=[('d', 0.0)], v_end=.2, v_pts=3,
                       end_ramp_ground=True, channel_limits=limits).run()
        self.assertEqual(self.errors, [])
        self.assertEqual((self.station.smu.ch1.value, self.station.smu.ch2.value), (0.0, 0.0))
        self.assert_difference_kept(0.06)
        self.assertEqual(len([event for event in self.events if event[0] == 'acquire']), 3)

    def test_later_invalid_map_target_blocks_all_movement_and_camera_configuration(self):
        for module in (pl_module, scalar_module):
            for params in (dict(x_end=GATE_MAX_ABS_VOLTAGE_V + 1, y_param='position Y'),
                           # CH1 = q + c reaches 420 V at the last corner.
                           dict(x_param='q', y_param='c', x_end=GATE_MAX_ABS_VOLTAGE_V, y_end=GATE_MAX_ABS_VOLTAGE_V,
                                y_pts=2, variables=HALVES),
                           # CH1 = 2 h reaches 212 V.
                           dict(x_param='h', x_end=106, variables=HALVES)):
                with self.subTest(module=module.__name__, params=params):
                    self.events.clear()
                    self.errors.clear()
                    self.map_worker(module, **params).run()
                    self.assertEqual(self.events, [])
                    self.assertEqual(len(self.errors), 1)
                    self.assertIn(str(GATE_MAX_ABS_VOLTAGE_V), self.errors[0])

    def test_invalid_bv_grid_blocks_every_device_even_with_cleanup_options(self):
        for params in (dict(v_end=GATE_MAX_ABS_VOLTAGE_V + 1),
                       dict(sweep_variable='n0'),  # not a variable of the setup
                       dict(variables=SUM_DIFF, sweep_variable='s', held=[]),  # CH1 and CH2 not fixed
                       dict(variables=HALVES, sweep_variable='h', v_end=GATE_MAX_ABS_VOLTAGE_V),  # CH1 = 420 V
                       dict(held=[('CH2', float('nan'))])):
            with self.subTest(params=params):
                self.events.clear()
                self.errors.clear()
                self.bv_worker(**params, end_ramp_ground=True, end_ramp_zero=True).run()
                self.assertEqual(self.events, [])
                self.assertEqual(len(self.errors), 1)

    def test_map_axes_are_the_setups_variables_solved_for_the_channels(self):
        # Until 27 Nov 2026 the maps took CH1 = a * Vc1 (the Dual-Gate matrix the wrong way round).
        # Now h = CH1 / 2 at 20 puts CH1 at 40 V, and n0 = 1 with p0 held at 0 puts the gates
        # where the Dual-Gate sweep puts them.
        n0_p0 = sv.Variables([sv.Variable.define("n0", {"smu:1": 0.7111, "smu:2": 1.2889}),
                              sv.Variable.define("p0", {"smu:1": 0.7111, "smu:2": -1.2889})])
        for module in (pl_module, scalar_module):
            with self.subTest(module=module.__name__):
                self.events.clear()
                self.errors.clear()
                self.map_worker(module, x_param='h', variables=HALVES, x_start=20, x_end=20, x_pts=1).run()
                self.assertFalse(self.errors)
                self.assertIn(('ramp', 1, 40), self.events)
                self.assertIn(('acquire',), self.events)
                self.map_worker(module, x_param='n0', y_param='B', variables=n0_p0, held=[('p0', 0.0)],
                                x_start=1, x_end=1, x_pts=1).run()
                self.assertFalse(self.errors)
                self.assertAlmostEqual(self.station.smu.ch1.value, 0.703136, places=6)
                self.assertAlmostEqual(self.station.smu.ch2.value, 0.387928, places=6)
                self.station.smu.ch1.value = self.station.smu.ch2.value = 0.0

    def test_bv_sweeps_the_defined_control_and_acquires_every_field_control_pair(self):
        for order in ('Hold B, scan Control', 'Hold Control, scan B'):
            for serpentine in (False, True):
                with self.subTest(order=order, serpentine=serpentine):
                    self.events.clear()
                    self.errors.clear()
                    # c = (CH1 - CH2) / 2 swept, q = (CH1 + CH2) / 2 held at 0: CH1 = c, CH2 = -c.
                    worker = self.bv_worker(variables=HALVES, sweep_variable='c', held=[('q', 0.0)],
                                            v_start=-.1, v_end=.1, v_pts=3,
                                            b_start=-.1, b_end=.1, b_pts=2,
                                            variable_order=order, serpentine=serpentine)
                    points = []
                    worker.point_measured.connect(lambda *args: points.append(args))
                    worker.run()
                    self.assertFalse(self.errors)
                    self.assertEqual(len(points), 6)
                    self.assertEqual(sum(e[0] == 'acquire' for e in self.events), 6)
                    self.assertEqual({(p[0], p[1]) for p in points},
                                     {(i, j) for i in range(3) for j in range(2)})
                    for point in points:
                        control, ch1, ch2 = point[2], point[4], point[5]
                        self.assertAlmostEqual(.5 * ch1 - .5 * ch2, control)
                        self.assertAlmostEqual(ch1, control)
                        self.assertAlmostEqual(ch2, -control)

    def test_current_source_mode_preflight_blocks_all_changes(self):
        self.station.smu.ch1.mode = 'CURR'
        for make in (self.bv_worker, lambda: self.map_worker(pl_module), lambda: self.map_worker(scalar_module)):
            self.events.clear()
            self.errors.clear()
            make().run()
            self.assertEqual(self.events, [])
            self.assertTrue(self.errors)

    def test_failed_or_cancelled_ramps_never_acquire_or_retry(self):
        for exception in (RuntimeError('SMU failed'), GateRampCancelled('Stopped')):
            for make in (self.bv_worker, lambda: self.map_worker(pl_module), lambda: self.map_worker(scalar_module)):
                self.events.clear()
                self.errors.clear()
                ramp = self.station.smu.ch1.set_r.volt
                ramp.reset_mock()
                ramp.side_effect = exception
                make().run()
                self.assertNotIn(('acquire',), self.events)
                self.assertEqual(ramp.call_count, 1)
                self.assertTrue(self.errors)

    def test_stop_during_first_channel_never_clears_stop_for_second_channel(self):
        for make in (self.bv_worker, lambda: self.map_worker(pl_module), lambda: self.map_worker(scalar_module)):
            self.events.clear()
            self.errors.clear()
            worker = make()
            second = self.station.smu.ch2.set_r.volt
            second.reset_mock()
            self.station.smu.ch1.set_r.volt.side_effect = lambda target: worker.stop()
            worker.run()
            self.assertNotIn(('acquire',), self.events)
            self.assertEqual(second.call_count, 0)
            self.assertTrue(self.station.smu.ch2.ramp_stop_requested)
            self.assertFalse(self.errors)

    def test_zero_settling_still_checks_stop_before_acquisition(self):
        for make in (self.bv_worker, lambda: self.map_worker(pl_module), lambda: self.map_worker(scalar_module)):
            self.events.clear()
            self.errors.clear()
            worker = make()
            self.station.smu.ch1.set_r.volt.side_effect = self.station.smu.ch1.ramp
            self.station.smu.ch2.set_r.volt.side_effect = lambda target: worker.stop()
            worker.run()
            self.assertNotIn(('acquire',), self.events)
            self.assertFalse(self.errors)

    def test_bv_stop_holds_gates_even_with_end_ground_selected(self):
        # Stop is not a new permission to ramp/disconnect gates. Grounding is
        # reserved for a successfully completed sweep or a new explicit action.
        for stop_stage in ('ramp', 'settle', 'magnet'):
            with self.subTest(stop_stage=stop_stage):
                self.events.clear()
                self.errors.clear()
                worker = self.bv_worker(end_ramp_ground=True, settling_time=.02,
                                        b_start=1 if stop_stage == 'magnet' else 0)
                self.station.smu.ch1.set_r.volt.side_effect = self.station.smu.ch1.ramp
                self.station.smu.ch2.set_r.volt.side_effect = self.station.smu.ch2.ramp
                if stop_stage == 'ramp':
                    def cancel(target):
                        self.station.smu.ch1.ramp(target)
                        worker.stop()
                        raise GateRampCancelled('Stopped mid-ramp')
                    self.station.smu.ch1.set_r.volt.side_effect = cancel
                if stop_stage == 'magnet':
                    self.station.magnet.goto_set = worker.stop
                    self.station.magnet.is_sweeping = lambda: True
                with patch.object(bv_module.time, 'sleep', side_effect=lambda delay: worker.stop()):
                    worker.run()
                self.assertFalse(self.errors)
                self.assertNotIn(('acquire',), self.events)
                self.assertFalse(any(e[0] == 'output' and e[2] is False for e in self.events))
                expected_ramps = 0 if stop_stage == 'magnet' else (1 if stop_stage == 'ramp' else 2)
                self.assertEqual(sum(e[0] == 'ramp' for e in self.events), expected_ramps)

    def test_bv_ends_with_an_error_when_the_magnet_stops_short_of_the_field(self):
        # Until 3 Dec 2026 a ramp ended once the magnet no longer reported sweeping, and the points
        # were measured wherever it had stopped, recorded at the target field.
        self.station.magnet.stuck = True
        with patch.object(bv_module, 'FIELD_STALL_S', .2):
            self.bv_worker(b_start=0, b_end=.1, b_pts=2).run()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('The magnet stopped at +0.0000 T, short of +0.1000 T (activity: hold). It holds there',
                      self.errors[0])
        acquired = [i for i, event in enumerate(self.events) if event == ('acquire',)]
        self.assertEqual(len(acquired), 2)  # both points at 0 T, none at 0.1 T
        self.assertLess(acquired[-1], self.events.index(('magnet_target', .1)))
        self.assertEqual(self.events[-1], ('magnet_hold',))

    def test_bv_successful_completion_still_ramps_to_ground_before_output_off(self):
        self.bv_worker(end_ramp_ground=True).run()
        self.assertFalse(self.errors)
        channel_events = [e for e in self.events if e[0] in ('ramp', 'output')]
        self.assertEqual(channel_events[-4:], [('ramp', 1, 0), ('ramp', 2, 0),
                                               ('output', 1, False), ('output', 2, False)])

    def test_each_point_ramps_both_channels_then_waits_then_acquires(self):
        for module, make in (
            (bv_module, lambda: self.bv_worker(settling_time=.03)),
            (pl_module, lambda: self.map_worker(pl_module, settling_time=.03)),
            (scalar_module, lambda: self.map_worker(scalar_module, settling_time=.03)),
        ):
            with self.subTest(module=module.__name__):
                self.events.clear()
                self.errors.clear()
                elapsed = [0.0]
                def sleep(duration):
                    elapsed[0] += duration
                    self.events.append(('settle', duration))
                with patch.object(module.time, 'time', side_effect=lambda: elapsed[0]), \
                     patch.object(module.time, 'sleep', side_effect=sleep):
                    make().run()
                self.assertFalse(self.errors)
                points = [i for i, event in enumerate(self.events) if event[0] == 'acquire']
                self.assertEqual(len(points), 2)
                last = 0
                for end in points:
                    section = self.events[last:end]
                    ramps = [i for i, event in enumerate(section) if event[0] == 'ramp']
                    waits = [i for i, event in enumerate(section) if event[0] == 'settle']
                    self.assertEqual(len(ramps), 2)
                    self.assertTrue(waits)
                    self.assertGreater(min(waits), max(ramps))
                    self.assertGreaterEqual(sum(section[i][1] for i in waits), .03)
                    last = end + 1


if __name__ == '__main__': unittest.main()
