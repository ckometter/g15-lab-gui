"""The ramp rate and current limit of each output in the Measurement setup: what is taken over
from the tabs' old settings, what never is, and how the drivers get them."""
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtWidgets
from qcodes.station import Station

import channel_limits as cl
import measurement_setup as ms
from gate_safety import DEFAULT_GATE_RAMP_RATE_V_PER_S, GATE_CURRENT_COMPLIANCE_A
from measurements import setup_window as sw
from station_devices import ensure_simulated_devices

# The Dual-Gate tab's stored values in November 2026. The program only ever showed these current
# limits; every start began at 100 nA.
TABS = {"dual_gate": {"ramprate1": 1.0, "ramprate2": 0.5, "gate_output_1": "dac:0", "gate_output_2": "smu:2",
                      "v1_compliance": 1e-7, "v2_compliance": 5e-3},
        "capacitance": {"dac_ramp_rate": 0.2, "wiring": {"top": "dac:0", "bottom": "dac:1", "sample": "none"}},
        "transport": {"dac_ramp_rate": 99.0, "wiring": {"top": "dac:3"}}}


class OutputSettingsTests(unittest.TestCase):
    def test_values_round_trip_and_bad_ones_are_refused(self):
        settings = ms.OutputSettings((("smu:1", 0.5), ("dac:0", DEFAULT_GATE_RAMP_RATE_V_PER_S)),
                                     (("smu:2", 1e-8),))
        self.assertEqual((settings.ramp_rate("smu:1"), settings.ramp_rate("dac:0")), (0.5, 0.1))
        self.assertEqual((settings.current_limit("smu:1"), settings.current_limit("smu:2")), (1e-7, 1e-8))
        self.assertEqual(settings, ms.OutputSettings((("smu:1", 0.5),), (("smu:2", 1e-8),)))  # defaults left out
        self.assertEqual(ms.OutputSettings.from_dict(json.loads(json.dumps(settings.to_dict()))), settings)
        for rates, limits in (((("smu:9", 1),), ()), ((("dac:0", 0),), ()), ((("dac:0", 11),), ()),
                              ((("dac:0", float("nan")),), ()), ((("dac:0", True),), ()),
                              ((), (("dac:0", 1e-7),)), ((), (("smu:1", 5),)), ((), (("smu:1", "1e-7"),))):
            with self.subTest(rates=rates, limits=limits), self.assertRaises(ValueError):
                ms.OutputSettings(rates, limits)

    def test_stored_current_limits_are_never_taken_over(self):
        settings, notes = ms.output_settings_from_tab_settings(TABS)
        self.assertEqual({output: settings.ramp_rate(output) for output in cl.OUTPUTS},
                         {"smu:1": 0.1, "smu:2": 0.5, "dac:0": 1.0, "dac:1": 0.2, "dac:2": 0.1, "dac:3": 0.1})
        self.assertEqual(notes, ["DAC0 ramps at 1 V/s (Dual-Gate)", "CH2 ramps at 0.5 V/s (Dual-Gate)",
                                 "DAC1 ramps at 0.2 V/s (Capacitance)"])
        # Keysight CH2's stored 5 mA: it starts at 100 nA, as it always did.
        self.assertEqual(settings.current_limits, ())
        for output in ms.KEYSIGHT_OUTPUTS:
            self.assertEqual(settings.current_limit(output), GATE_CURRENT_COMPLIANCE_A)

    def test_no_first_start_takes_them_over_either(self):
        with tempfile.TemporaryDirectory() as folder:
            code = Path(folder)
            (code / "value_storage").write_text(json.dumps(TABS), encoding="utf-8")
            fresh, _note = ms.load_setup(code)
            # A setup file from before the setup held the ramp rates and current limits (version 2).
            old = {"version": 2, "sample_name": "D3", "channel_limits": {}, "sweep_variables": []}
            (code / ms.SETUP_FILENAME).write_text(json.dumps(old), encoding="utf-8")
            upgraded, note = ms.load_setup(code)
        for setup in (fresh, upgraded):
            self.assertEqual(setup.outputs.ramp_rate("smu:2"), 0.5)
            self.assertEqual(setup.outputs.current_limits, ())
        self.assertIn("CH2 ramps at 0.5 V/s (Dual-Gate)", note)
        self.assertIn("current limits of Keysight CH1 and CH2, which start at 100 nA", note)

    def test_the_drivers_get_what_the_setup_says(self):
        station = Station()
        ensure_simulated_devices(station)
        self.addCleanup(lambda: [component.close() for component in list(station.components.values())])
        self.addCleanup(ms.reset)
        ms.apply(ms.MeasurementSetup(outputs=ms.OutputSettings((("smu:1", 0.25),), (("smu:2", 1e-8),))))
        ms.apply_output_settings(station)
        self.assertEqual(station.smu.ch1.ramp_rate(), 0.25)
        self.assertEqual(station.smu.ch1.current_compliance_target, GATE_CURRENT_COMPLIANCE_A)
        self.assertEqual(station.smu.ch2.current_compliance_target, 1e-8)
        station.smu.ch2.enforce_current_compliance()  # what every ramp does first
        self.assertEqual(station.smu.ch2.curr_limit(), 1e-8)


class OutputColumnsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_the_window_edits_them_and_marks_a_current_limit_above_the_gate_default(self):
        setup = ms.MeasurementSetup(outputs=ms.OutputSettings((("dac:1", 0.5),), (("smu:2", 5e-3),)))
        with tempfile.TemporaryDirectory() as folder:
            dialog = sw.MeasurementSetupDialog(setup, code_dir=Path(folder))
            self.addCleanup(dialog.deleteLater)
            self.assertEqual(dialog.build_setup().outputs, setup.outputs)
            first, second = dialog.current_boxes["smu:1"], dialog.current_boxes["smu:2"]
            self.assertEqual((first.value(), second.value()), (100.0, 5e6))
            self.assertEqual(first.styleSheet(), "")
            self.assertIn("#b45309", second.styleSheet())
            self.assertIn("Above the 100 nA default for a gate", second.toolTip())
            second.setValue(10.0)
            self.assertEqual(second.styleSheet(), "")
            self.assertNotIn("Above", second.toolTip())
            dialog.ramp_boxes["smu:1"].setValue(2.0)
            result = dialog.build_setup().outputs
            self.assertEqual((result.ramp_rate("smu:1"), result.ramp_rate("dac:1"), result.current_limit("smu:2")),
                             (2.0, 0.5, 1e-8))
            self.assertNotIn("dac:0", dialog.current_boxes)  # the uVoltDAQ has no current limit


if __name__ == "__main__":
    unittest.main()
