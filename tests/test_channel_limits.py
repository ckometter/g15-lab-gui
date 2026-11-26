"""The channel limits of the Measurement setup: one window per output, difference limits,
the ramp orders that keep them, the drivers' check of every voltage step, and the setup file."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

import channel_limits as cl
import measurement_setup as ms
from drivers.keysight_b2902b import KeysightB2902B
from drivers.qpg_uvoltdaq import QPGuVoltDAQ
from measurement_data_paths import is_network_path, measurement_data_dir


class ChannelLimitsTests(unittest.TestCase):
    def test_each_output_has_a_window_that_includes_0_v_within_its_instrument(self):
        limits = cl.ChannelLimits({"smu:1": (-4, 4.7), "dac:0": (-10, 10)}, {"smu:1": " top   gate "})
        self.assertEqual(limits.window("smu:1"), (-4.0, 4.7))
        self.assertEqual(limits.window("smu:2"), (-1.0, 1.0))  # an output without a window
        self.assertEqual(limits.name("smu:1"), "Keysight CH1 (top gate)")
        self.assertEqual(limits.name("dac:2"), "uVoltDAQ DAC2")
        for windows, message in (({"dac:0": (-11, 1)}, r"uVoltDAQ DAC0: the lowest voltage must be between -10 V and 0 V"),
                                 ({"smu:2": (0.5, 1)}, r"Keysight CH2: the lowest voltage must be between -210 V and 0 V"),
                                 ({"smu:1": (-1, -0.5)}, r"Keysight CH1: the highest voltage must be between 0 V and \+210 V"),
                                 ({"smu:1": (float("nan"), 1)}, r"the lowest voltage"),
                                 ({"smu:3": (-1, 1)}, r"Unknown output")):
            with self.subTest(windows=windows), self.assertRaisesRegex(ValueError, message):
                cl.ChannelLimits(windows)

    def test_a_pair_of_outputs_has_at_most_one_difference_limit(self):
        limit = cl.DifferenceLimit("smu:2", "smu:1", 6)
        self.assertEqual(limit.outputs, ("smu:1", "smu:2"))
        self.assertEqual(limit.text(), "|CH1 − CH2| ≤ 6 V")
        with self.assertRaisesRegex(ValueError, "two different outputs"):
            cl.DifferenceLimit("dac:1", "dac:1", 1)
        with self.assertRaisesRegex(ValueError, "at most 20 V"):
            cl.DifferenceLimit("dac:0", "dac:1", 25)
        with self.assertRaisesRegex(ValueError, "more than 0 V"):
            cl.DifferenceLimit("dac:0", "smu:1", 0)
        with self.assertRaisesRegex(ValueError, "at most one difference limit"):
            cl.ChannelLimits(differences=[("smu:1", "smu:2", 1), ("smu:2", "smu:1", 2)])

    def test_limits_survive_a_round_trip_and_unreadable_tables_are_refused(self):
        limits = cl.ChannelLimits({"dac:3": (-2, 3)}, {"dac:3": "bottom gate"}, [("dac:0", "dac:3", 1.5)])
        self.assertEqual(cl.ChannelLimits.from_dict(json.loads(json.dumps(limits.to_dict()))), limits)
        for data in ([], {"outputs": []}, {"outputs": {"smu:1": {"lowest_V": "x", "highest_V": 1}}},
                     {"outputs": {"smu:9": {"lowest_V": -1, "highest_V": 1}}}, {"differences": [{"first": "smu:1"}]}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                cl.ChannelLimits.from_dict(data)

    def test_targets_are_checked_against_windows_and_differences(self):
        limits = cl.ChannelLimits({"smu:1": (-3, 4), "smu:2": (-8, 2)}, differences=[("smu:1", "smu:2", 5)])
        v1 = np.array([-3.0, 0.0, 4.0, 4.2, 4.0])
        v2 = np.array([0.0, 0.0, 0.0, 0.0, -2.0])
        self.assertEqual(limits.allowed({"smu:1": v1, "smu:2": v2}).tolist(), [True, True, True, False, False])
        limits.check({"smu:1": [4.0 + 1e-12], "smu:2": [0.0]})  # rounding in a matrix
        # The target farthest outside is named: +4.2 V is 0.2 V above, -3.1 V only 0.1 V below.
        with self.assertRaisesRegex(cl.ChannelLimitError,
                                    r"^Keysight CH1 would reach \+4\.2 V, above its highest allowed \+4 V\.$"):
            limits.check({"smu:1": [1.0, -3.1, 4.2]})
        with self.assertRaisesRegex(cl.ChannelLimitError,
                                    r"^Keysight CH2 would reach -8\.5 V, below its lowest allowed -8 V\.$"):
            limits.check({"smu:2": np.array([[-8.5, 1.0]])})
        with self.assertRaisesRegex(cl.ChannelLimitError,
                                    r"^Sweep: \|CH1 - CH2\| would reach 6 V, above its limit of 5 V\.$"):
            limits.check({"smu:1": [3.0], "smu:2": [-3.0]}, context="Sweep")
        # An output the measurement does not drive counts with its voltage now; unknown, it is
        # left to the drivers.
        limits.check({"smu:1": [3.0]})
        with self.assertRaisesRegex(cl.ChannelLimitError, r"\|CH1 - CH2\| would reach 5\.5 V"):
            limits.check({"smu:1": [3.0]}, fixed={"smu:2": -2.5})
        self.assertEqual(limits.allowed({"smu:1": [3.0, 2.0]}, fixed={"smu:2": -2.5}).tolist(), [False, True])

    def test_without_a_setup_only_the_instrument_ranges_apply(self):
        ms.reset()
        self.assertEqual(ms.limits().window("smu:1"), (-210.0, 210.0))
        self.assertEqual(ms.limits().window("dac:2"), (-10.0, 10.0))
        self.assertEqual(ms.limits().differences, ())
        self.assertEqual(ms.sample_name(), "")


class RampOrderTests(unittest.TestCase):
    LIMITS = cl.ChannelLimits({"smu:1": (-3, 3), "smu:2": (-3, 3)}, differences=[("smu:1", "smu:2", 1.0)])

    @staticmethod
    def walk(start, moves):
        """Every state between the ramps; each ramp moves one output along a straight line."""
        state, states = dict(start), [dict(start)]
        for output, value in moves:
            state[output] = value
            states.append(dict(state))
        return states

    def test_without_a_difference_limit_each_output_ramps_once_in_the_given_order(self):
        limits = cl.ChannelLimits({"smu:1": (-3, 3), "smu:2": (-3, 3)})
        self.assertEqual(cl.plan_moves(limits, {"smu:1": 0, "smu:2": 0}, {"smu:1": 2, "smu:2": -2}),
                         [("smu:1", 2.0), ("smu:2", -2.0)])
        self.assertEqual(cl.plan_moves(self.LIMITS, {"smu:1": 0, "smu:2": 0}, {"smu:1": 0, "smu:2": 0.5}),
                         [("smu:2", 0.5)])

    def test_the_order_that_keeps_the_difference_is_chosen(self):
        moves = cl.plan_moves(self.LIMITS, {"smu:1": 0.5, "smu:2": -0.5}, {"smu:1": 2.5, "smu:2": 1.5})
        self.assertEqual(moves, [("smu:2", 1.5), ("smu:1", 2.5)])  # CH1 first: |2.5 - (-0.5)| = 3 V

    def test_a_long_move_is_split_into_the_fewest_steps_that_keep_it(self):
        start, target = {"smu:1": -2.0, "smu:2": -2.0}, {"smu:1": 2.0, "smu:2": 2.0}
        moves = cl.plan_moves(self.LIMITS, start, target)
        states = self.walk(start, moves)
        self.assertEqual(states[-1], target)
        self.assertEqual(len(moves), 8)  # four steps of 1 V, each a ramp of CH1 and one of CH2
        for state in states:
            self.assertLessEqual(abs(state["smu:1"] - state["smu:2"]), 1.0 + 1e-12)

    def test_an_output_beyond_a_narrowed_limit_never_gets_further_out(self):
        start, target = {"smu:1": 2.5, "smu:2": -0.5}, {"smu:1": 0.0, "smu:2": 0.0}
        states = self.walk(start, cl.plan_moves(self.LIMITS, start, target))
        excess = [max(abs(state["smu:1"] - state["smu:2"]) - 1.0, 0.0) for state in states]
        self.assertEqual(excess, sorted(excess, reverse=True))
        self.assertEqual(states[-1], target)


class DriverCheckTests(unittest.TestCase):
    """The simulated Keysight and uVoltDAQ drivers refuse a step beyond the installed limits."""

    def setUp(self):
        self.limits = cl.ChannelLimits({"smu:1": (-2, 2), "smu:2": (-2, 2), "dac:0": (-1, 1)},
                                       differences=[("smu:1", "smu:2", 1.5)])
        self.guard = cl.install(self.limits, confirmed=cl.INSTRUMENTS)
        self.addCleanup(cl.uninstall)
        self.smu = KeysightB2902B("limits_smu_" + self._testMethodName, "simulated", configure_defaults=False)
        self.addCleanup(self.smu.close)
        self.dac = QPGuVoltDAQ("limits_dac_" + self._testMethodName, address="simulated")
        self.addCleanup(self.dac.close)

    def test_a_keysight_target_beyond_the_limits_writes_nothing(self):
        self.smu.ch1.volt(1.0)
        self.assertEqual(self.smu.ch1.volt(), 1.0)
        # The tabs ramp with set_r.volt; qcodes adds its own context to errors from ch1.volt(value).
        with self.assertRaisesRegex(cl.ChannelLimitError,
                                    r"^Keysight CH1: \+2\.5 V is above its highest allowed \+2 V \(Measurement setup\)"):
            self.smu.ch1.set_r.volt(2.5)
        with self.assertRaisesRegex(cl.ChannelLimitError, r"Keysight CH1: \+2\.5 V is above"):
            self.smu.ch1.volt(2.5)
        self.assertEqual(self.smu.ch1.volt(), 1.0)

    def test_a_difference_limit_uses_the_other_outputs_voltage_now(self):
        self.smu.ch2.volt(-1.0)
        with self.assertRaisesRegex(cl.ChannelLimitError,
                                    r"\|CH1 - CH2\| at 2\.5 V, above its limit of 1\.5 V \(CH2 is at -1 V\)"):
            self.smu.ch1.volt(1.5)
        self.smu.ch1.volt(0.5)
        self.assertEqual(self.smu.ch1.volt(), 0.5)

    def test_dac_writes_are_checked_too(self):
        self.dac.dac(0).voltage(0.5)
        with self.assertRaisesRegex(cl.ChannelLimitError, r"^uVoltDAQ DAC0: \+1\.5 V is above its highest allowed \+1 V"):
            self.dac.dac(0).ramp_to(1.5)
        self.assertEqual(self.dac.dac(0).voltage(), 0.5)

    def test_an_unconfirmed_instrument_only_moves_toward_0_v(self):
        self.smu.ch1.volt(1.0)
        self.guard.unconfirm("smu")
        with self.assertRaisesRegex(cl.ChannelLimitError, "the Keysight B2902B's channel limits are not confirmed yet"):
            self.smu.ch1.volt(1.2)
        self.smu.ch1.volt(0.4)
        self.assertEqual(self.smu.ch1.volt(), 0.4)
        self.dac.dac(1).voltage(0.2)  # the uVoltDAQ's limits are still confirmed
        self.assertEqual(self.dac.dac(1).voltage(), 0.2)

    def test_an_output_beyond_narrowed_limits_may_only_move_back(self):
        self.guard.set_limits(cl.ChannelLimits({"smu:1": (-2, 2), "smu:2": (-2, 2)}))
        self.smu.ch1.volt(1.8)
        self.guard.set_limits(cl.ChannelLimits({"smu:1": (-1, 1), "smu:2": (-2, 2)}))
        with self.assertRaisesRegex(cl.ChannelLimitError, "it may only move back toward them"):
            self.smu.ch1.volt(1.9)
        self.smu.ch1.volt(1.2)  # closer, though still outside
        self.smu.ch1.volt(0.5)
        self.assertEqual(self.smu.ch1.volt(), 0.5)

    def test_current_sourcing_keeps_the_voltage_within_the_limits(self):
        # CH2 within +/-2 V and within 1.5 V of CH1 at 0 V: compliance 1.5 V, not the SMU's 210 V.
        self.smu.ch2.enforce_voltage_compliance()
        self.assertEqual(self.smu.ch2.volt_limit(), 1.5)
        self.guard.set_limits(cl.ChannelLimits({"smu:2": (0, 2)}))
        with self.assertRaisesRegex(RuntimeError, "do not leave room on both sides of 0 V"):
            self.smu.ch2.enforce_voltage_compliance()

    def test_the_ramp_to_0_v_before_initialize_keeps_a_difference_limit(self):
        self.guard.set_limits(cl.ChannelLimits({"dac:0": (-3, 3), "dac:1": (-3, 3)}))
        self.dac.dac(0).ramp_to(0.8)
        self.dac.dac(1).ramp_to(1.1)
        # 0.3 V apart, at the limit. Each step must move DAC1 first: DAC0 first would put them
        # 0.34 V apart in between.
        self.guard.set_limits(cl.ChannelLimits({"dac:0": (-3, 3), "dac:1": (-3, 3)},
                                               differences=[("dac:0", "dac:1", 0.3)]))
        written = []
        original = self.dac.dac(0)._write_step.__func__

        def record(channel, value):
            written.append((channel.channel, value))
            return original(channel, value)

        with patch.object(type(self.dac.dac(0)), "_write_step", record):
            self.dac.ramp_outputs_to_zero()
        self.assertEqual(self.dac.setpoints(), {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0})
        self.assertEqual(written[0][0], 1)

    def test_without_install_only_the_instrument_ranges_apply(self):
        cl.uninstall()
        self.smu.ch1.volt(5.0)
        self.assertEqual(self.smu.ch1.volt(), 5.0)


class SetupFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(ms.reset)

    def test_a_saved_setup_loads_as_it_was(self):
        setup = ms.MeasurementSetup("G15 hBN/BLG", str(self.folder / "data G15"),
                                    cl.ChannelLimits({"dac:0": (-4, 4.7)}, {"dac:0": "top gate"},
                                                     [("dac:0", "dac:1", 6)]))
        ms.save_setup(setup, self.folder)
        self.assertEqual(ms.load_setup(self.folder), (setup, ""))
        self.assertEqual([path.name for path in self.folder.iterdir()], [ms.SETUP_FILENAME])

    def test_an_unreadable_file_gives_1_v_limits_never_the_full_range(self):
        (self.folder / ms.SETUP_FILENAME).write_text("{not json", encoding="utf-8")
        setup, note = ms.load_setup(self.folder)
        self.assertEqual(setup.limits, cl.ChannelLimits())
        self.assertEqual(setup.limits.window("smu:1"), (-1.0, 1.0))
        self.assertIn("could not be read", note)

    def test_the_first_start_takes_the_narrowest_limits_the_tabs_kept(self):
        storage = {
            "dual_gate": {"gate_output_1": "dac:0", "gate_output_2": "dac:1",
                          "v1_min": -4.0, "v1_max": 4.7, "v2_min": -5.0, "v2_max": 4.2},
            "capacitance": {"wiring": {"top": "dac:0", "bottom": "dac:3", "sample": "dac:1"}, "max_abs": 10.0,
                            "max_top_sample": 10.0, "max_bottom_sample": 8.0, "sample_name": "G15"},
            "transport": {"wiring": {"top": "dac:0", "bottom": "dac:1", "sample": "none"}, "max_abs": 3.0,
                          "max_top_sample": 0.8, "max_bottom_sample": 10.0},
        }
        (self.folder / "value_storage").write_text(json.dumps(storage), encoding="utf-8")
        setup, note = ms.load_setup(self.folder)
        limits = setup.limits
        self.assertEqual(limits.window("dac:0"), (-3.0, 3.0))  # Transport's Max |V| within Dual-Gate's window
        self.assertEqual(limits.window("dac:1"), (-3.0, 3.0))
        self.assertEqual(limits.window("dac:3"), (-10.0, 10.0))
        self.assertEqual(limits.window("smu:1"), (-1.0, 1.0))  # no tab limited it
        self.assertEqual(limits.label("dac:0"), "top gate")
        self.assertEqual(limits.label("dac:1"), "")  # the sample in one tab, the bottom gate in the other
        self.assertEqual({limit.outputs: limit.max_v for limit in limits.differences},
                         {("dac:0", "dac:1"): 10.0, ("dac:1", "dac:3"): 8.0})
        self.assertEqual(setup.sample_name, "G15")
        self.assertIn("First start", note)
        self.assertIn("DAC1 is wired as bottom gate and as sample", note)

    def test_files_go_to_the_setups_data_folder_and_recovery_files_stay_local(self):
        started = datetime(2026, 11, 26, 9, 30).astimezone()
        code = self.folder / "code"
        ms.apply(ms.MeasurementSetup(data_folder=str(self.folder / "G15")))
        self.assertEqual(Path(measurement_data_dir(code, started)), self.folder / "G15" / "2026-11-26")
        self.assertEqual(Path(measurement_data_dir(code, started, autosave=True)),
                         self.folder / "G15" / "2026-11-26" / "autosave")
        with patch("measurement_data_paths.is_network_path", return_value=True):
            self.assertEqual(Path(measurement_data_dir(code, started, autosave=True)),
                             code / "data" / "2026-11-26" / "autosave")
        ms.reset()
        self.assertEqual(Path(measurement_data_dir(code, started)), code / "data" / "2026-11-26")
        self.assertTrue(is_network_path("\\\\server\\share\\G15"))
        self.assertFalse(is_network_path(self.folder))

    def test_every_file_records_the_sample_and_the_limits(self):
        limits = cl.ChannelLimits({"smu:1": (-2, 3)}, differences=[("smu:1", "smu:2", 1)])
        ms.apply(ms.MeasurementSetup("G15", "", limits))
        attributes = ms.snapshot().file_attributes()
        self.assertEqual(attributes["sample_name"], "G15")
        self.assertEqual(cl.ChannelLimits.from_dict(json.loads(attributes["channel_limits_json"])), limits)

    def test_a_run_needs_its_instruments_limits_confirmed(self):
        ms.require_confirmed(("dac:0",))  # without the drivers' check there is nothing to confirm
        guard = cl.install(cl.ChannelLimits(), confirmed=("smu",))
        self.addCleanup(cl.uninstall)
        ms.require_confirmed(("smu:1", "smu:2"))
        with self.assertRaisesRegex(RuntimeError, "The channel limits of the uVoltDAQ are not confirmed yet"):
            ms.require_confirmed(("smu:1", "dac:0"))
        guard.confirm("dac")
        ms.require_confirmed(("dac:0",))


if __name__ == "__main__":
    unittest.main()
