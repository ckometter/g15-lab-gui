"""Sweep variables: definitions, solving for the outputs, and what a sweep must hold."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import channel_limits as cl
import measurement_setup as ms
import sweep_variables as sv
from gate_sweep_plan import transform_c_to_v

N0 = sv.Variable.define("n0", {"smu:1": 0.7111, "smu:2": 1.2889})
P0 = sv.Variable.define("p0", {"smu:1": 0.7111, "smu:2": -1.2889})
VARIABLES = sv.Variables([N0, P0])


class DefinitionTests(unittest.TestCase):
    def test_a_variable_reads_as_its_formula(self):
        self.assertEqual(N0.text(), "n0 = 0.7111·CH1 + 1.2889·CH2")
        self.assertEqual(P0.text(ascii=True), "p0 = 0.7111*CH1 - 1.2889*CH2")
        self.assertEqual(sv.Variable.define("d", {"dac:1": -1, "dac:0": 1, "smu:2": 0}).text(), "d = DAC0 − DAC1")
        self.assertEqual(sv.Variable.define("x", {"dac:3": 2.5}).text(), "x = 2.5·DAC3")
        self.assertEqual(N0.outputs, ("smu:1", "smu:2"))

    def test_values_no_field_could_hold_and_bad_names_are_refused(self):
        cases = [("n0", {"smu:1": 0}, "at least one output"),
                 ("n0", {"smu:1": 0.12345}, "more than 4 decimals"),
                 ("n0", {"smu:1": 150}, "within ±100"),
                 ("n0", {"smu:1": float("nan")}, "finite"),
                 ("n0", {"smu:9": 1}, "no output"),
                 ("", {"smu:1": 1}, "needs a name"),
                 ("ch1", {"smu:1": 1}, "name of an output"),
                 ("V2", {"smu:1": 1}, "name of an output"),
                 ("smu:1", {"smu:1": 1}, "cannot contain :"),
                 ("b", {"smu:1": 1}, "another sweep axis"),
                 ("Position X", {"smu:1": 1}, "another sweep axis"),
                 ("n=0", {"smu:1": 1}, "cannot contain ="),
                 ("x" * 33, {"smu:1": 1}, "at most 32")]
        for name, coefficients, text in cases:
            with self.subTest(name=name, coefficients=coefficients):
                with self.assertRaisesRegex(sv.VariableError, text):
                    sv.Variable.define(name, coefficients)
        with self.assertRaisesRegex(sv.VariableError, "Two variables are called N0"):
            sv.Variables([N0, sv.Variable.define("N0", {"smu:1": 1})])

    def test_names_find_variables_and_outputs(self):
        self.assertIs(VARIABLES.get("n0"), N0)
        self.assertIs(VARIABLES.get("N0"), N0)
        self.assertEqual(VARIABLES.get("CH2"), sv.Variable.of_output("smu:2"))
        self.assertEqual(VARIABLES.get("V1"), sv.Variable.of_output("smu:1"))  # the maps' old name
        self.assertTrue(VARIABLES.get("DAC3").is_output)
        self.assertIsNone(VARIABLES.get("n1"))
        with self.assertRaisesRegex(sv.VariableError, "n1 is not a sweep variable"):
            VARIABLES.require("n1")
        dac = sv.Variable.define("nd", {"dac:0": 1, "dac:3": 1})
        both = sv.Variables([N0, P0, dac])
        self.assertEqual(both.choices(("smu:1", "smu:2")), ["n0", "p0", "CH1", "CH2"])
        self.assertEqual(both.choices(("dac:0", "dac:1", "dac:3")), ["nd", "DAC0", "DAC1", "DAC3"])

    def test_the_setup_keeps_them(self):
        setup = ms.MeasurementSetup("S1", "", variables=VARIABLES)
        again = ms.MeasurementSetup.from_dict(json.loads(json.dumps(setup.to_dict())))
        self.assertEqual(again.variables, VARIABLES)
        self.assertEqual(json.loads(setup.file_attributes()["sweep_variables_json"]),
                         [{"name": "n0", "coefficients": {"smu:1": 0.7111, "smu:2": 1.2889}},
                          {"name": "p0", "coefficients": {"smu:1": 0.7111, "smu:2": -1.2889}}])


class SolveTests(unittest.TestCase):
    def test_two_variables_give_the_dual_gate_matrix_inverse(self):
        n0, p0 = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-0.5, 0.5, 3))
        volts = sv.solve(VARIABLES, [("n0", n0), ("p0", p0)])
        v1, v2 = transform_c_to_v(n0, p0, 0.7111, 1.2889, 0.7111, -1.2889)
        np.testing.assert_allclose(volts["smu:1"], v1, atol=1e-12)
        np.testing.assert_allclose(volts["smu:2"], v2, atol=1e-12)
        self.assertEqual(volts["smu:1"].shape, (3, 5))

    def test_one_swept_one_held_keeps_the_held_one_and_needs_no_orthogonality(self):
        n0 = np.linspace(-5, -3, 51)
        volts = sv.solve(VARIABLES, [("n0", n0), ("p0", 0.3)])
        np.testing.assert_allclose(N0.value(volts), n0)
        np.testing.assert_allclose(P0.value(volts), 0.3)
        # A held output: CH2 stays at 0 V and CH1 alone moves n0.
        volts = sv.solve(VARIABLES, [("n0", n0), ("CH2", 0.0)])
        np.testing.assert_allclose(volts["smu:2"], 0.0)
        np.testing.assert_allclose(volts["smu:1"], n0 / 0.7111)
        # Rows at 72 degrees to each other work as well as orthogonal ones.
        tilted = sv.Variables([sv.Variable.define("q", {"dac:0": 1, "dac:1": 1}),
                               sv.Variable.define("r", {"dac:0": 1, "dac:1": 2})])
        volts = sv.solve(tilted, [("q", 3.0), ("r", 4.0)])
        self.assertAlmostEqual(float(volts["dac:0"]), 2.0)
        self.assertAlmostEqual(float(volts["dac:1"]), 1.0)

    def test_variables_that_do_not_fix_their_outputs_are_refused_with_the_reason(self):
        twice = sv.Variables([N0, P0, sv.Variable.define("n0x2", {"smu:1": 1.4222, "smu:2": 2.5778})])
        cases = [([("n0", 1.0)], "n0 uses CH1 and CH2, so one more variable over them must be held"),
                 ([("n0", 1.0), ("p0", 0.0), ("CH1", 0.0)],
                  "n0, p0 and CH1 are 3 variables for 2 outputs \\(CH1 and CH2\\); set at most 2"),
                 ([("n0", 1.0), ("n0x2", 2.0)], "n0 and n0x2 depend on each other, so they do not fix CH1 and CH2"),
                 ([("n0", 1.0), ("n0", 2.0)], "n0 is set twice"),
                 ([("nx", 1.0)], "nx is not a sweep variable")]
        for settings, text in cases:
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(sv.VariableError, text):
                    sv.solve(twice, settings)
        with self.assertRaisesRegex(sv.VariableError, "CH1, CH2 and DAC1 must all be set, so one more"):
            sv.solve(VARIABLES, [("n0", 1.0), ("p0", 0.0)], required=("smu:1", "smu:2", "dac:1"))
        with self.assertRaisesRegex(sv.VariableError, "DAC1 must be set: sweep or hold a variable over it"):
            sv.solve(VARIABLES, [], required=("dac:1",))
        self.assertEqual(sv.solve(VARIABLES, []), {})

    def test_the_holds_a_sweep_needs_are_suggested_best_first(self):
        keysight = ("smu:1", "smu:2")
        self.assertEqual(sv.suggest_holds(VARIABLES, ["n0"], [], keysight), ["p0"])
        self.assertEqual(sv.suggest_holds(VARIABLES, ["p0"], [], keysight), ["n0"])
        self.assertEqual(sv.suggest_holds(VARIABLES, ["n0", "p0"], [], keysight), [])
        self.assertEqual(sv.suggest_holds(VARIABLES, ["CH1"], [], keysight), [])  # CH2 stays where it is
        # Three wired electrodes, n0 and p0 over two of them: the third is held.
        gates = sv.Variables([sv.Variable.define("n", {"dac:0": 1, "dac:3": 1}),
                              sv.Variable.define("p", {"dac:0": 1, "dac:3": -1})])
        wired = ("dac:0", "dac:1", "dac:3")
        self.assertEqual(sv.suggest_holds(gates, ["n", "p"], [], wired, required=wired), ["DAC1"])
        self.assertEqual(sv.problem(gates, ["n", "p", "DAC1"], wired), "")

    def test_the_dual_gate_matrix_becomes_the_first_variables(self):
        storage = {"shared": {"c1_name": "n0", "c2_name": "p0", "coeff_a": 0.7111, "coeff_b": 1.2889,
                              "coeff_c": 0.7111, "coeff_d": -1.2889},
                   "dual_gate": {"gate_output_1": "dac:0", "gate_output_2": "dac:1"},
                   "capacitance": {"coordinate_mode": "density"}}
        variables, notes = sv.variables_from_tab_settings(storage)
        self.assertEqual(variables.text(), "n0 = 0.7111·DAC0 + 1.2889·DAC1; p0 = 0.7111·DAC0 − 1.2889·DAC1")
        self.assertIn("n0 and p0 come from the Dual-Gate tab's matrix", notes[0])
        self.assertIn("Capacitance swept n0 and p0 of their own", notes[1])
        # Names no variable may have, and a row of zeros.
        variables, _notes = sv.variables_from_tab_settings(
            {"dual_gate": {"c1_name": "V1", "c2_name": "", "coeff_a": 1, "coeff_b": 0, "coeff_c": 0, "coeff_d": 0}})
        self.assertEqual(variables.text(), "Vc1 = CH1")
        self.assertEqual(sv.variables_from_tab_settings({})[0].text(), "Vc1 = CH1; Vc2 = CH2")


class SetupFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(ms.reset)

    def test_a_setup_saved_before_the_variables_gets_the_dual_gate_matrix(self):
        old = {"version": 1, "sample_name": "G15", "data_folder": "", "channel_limits": cl.ChannelLimits().to_dict()}
        (self.folder / ms.SETUP_FILENAME).write_text(json.dumps(old), encoding="utf-8")
        storage = {"shared": {"c1_name": "n0", "c2_name": "p0", "coeff_a": 0.7111, "coeff_b": 1.2889,
                              "coeff_c": 0.7111, "coeff_d": -1.2889}}
        (self.folder / "value_storage").write_text(json.dumps(storage), encoding="utf-8")
        setup, note = ms.load_setup(self.folder)
        self.assertEqual((setup.sample_name, setup.variables), ("G15", VARIABLES))
        self.assertIn("now holds the sweep variables", note)
        self.assertIn("n0 and p0 come from the Dual-Gate tab's matrix", note)
        ms.save_setup(setup, self.folder)  # saved with them, it asks nothing more
        self.assertEqual(ms.load_setup(self.folder), (setup, ""))

    def test_a_variable_no_setup_may_have_makes_the_file_unreadable(self):
        data = ms.MeasurementSetup("G15").to_dict()
        data["sweep_variables"] = [{"name": "CH1", "coefficients": {"smu:1": 1}}]
        (self.folder / ms.SETUP_FILENAME).write_text(json.dumps(data), encoding="utf-8")
        setup, note = ms.load_setup(self.folder)
        self.assertEqual(setup.variables, sv.Variables())
        self.assertIn("could not be read (CH1 is the name of an output", note)


if __name__ == "__main__":
    unittest.main()
