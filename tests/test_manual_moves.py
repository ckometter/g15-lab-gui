"""Moves by hand (manual_moves.py): what moves, what stays, and the path in between."""
import unittest

import channel_limits as cl
import manual_moves as mm
import sweep_variables as sv

N0 = sv.Variable.define("n0", {"dac:0": 0.7111, "dac:1": 1.2889})
P0 = sv.Variable.define("p0", {"dac:0": 0.7111, "dac:1": -1.2889})
VARIABLES = sv.Variables([N0, P0])
ZERO = {output: 0.0 for output in cl.OUTPUTS}
WIDE = cl.ChannelLimits({output: (-5, 5) for output in cl.OUTPUTS})


def path(start, moves):
    """The outputs' voltages after every ramp of the moves."""
    position, points = dict(start), []
    for output, value in moves:
        position[output] = value
        points.append(dict(position))
    return points


class PlanTests(unittest.TestCase):
    def test_a_variable_keeps_the_other_where_it_is(self):
        targets, held = mm.plan(VARIABLES, ZERO, {"n0": 2})
        self.assertEqual(held, [("p0", 0.0)])
        self.assertAlmostEqual(targets["dac:0"], 2 / 1.4222, places=9)
        self.assertAlmostEqual(targets["dac:1"], 2 / 2.5778, places=9)
        self.assertEqual(set(targets), {"dac:0", "dac:1"})  # nothing else moves
        self.assertEqual(mm.describe(VARIABLES, {"n0": 2}, targets, held),
                         "n0 = 2 with p0 held at 0: DAC0 +1.4063 V, DAC1 +0.7759 V")
        # From elsewhere, p0 keeps the value it has there.
        present = {**ZERO, "dac:0": 1.0, "dac:1": 0.2}
        targets, held = mm.plan(VARIABLES, present, {"n0": 0.5})
        self.assertAlmostEqual(held[0][1], float(P0.value(present)), places=9)
        self.assertAlmostEqual(float(P0.value({**present, **targets})), held[0][1], places=9)
        self.assertAlmostEqual(float(N0.value({**present, **targets})), 0.5, places=9)

    def test_an_output_moves_alone_and_two_variables_move_together(self):
        self.assertEqual(mm.plan(VARIABLES, ZERO, {"CH2": 0.3}), ({"smu:2": 0.3}, []))
        targets, held = mm.plan(VARIABLES, ZERO, {"n0": 1, "p0": 0.5})
        self.assertEqual(held, [])
        self.assertAlmostEqual(float(N0.value({**ZERO, **targets})), 1, places=9)
        self.assertAlmostEqual(float(P0.value({**ZERO, **targets})), 0.5, places=9)

    def test_it_refuses_what_it_cannot_do(self):
        with self.assertRaisesRegex(ValueError, "voltage of DAC1 is not known. Read the outputs first"):
            mm.plan(VARIABLES, {"dac:0": 0.0}, {"n0": 1})
        with self.assertRaisesRegex(ValueError, "voltage of CH1 is not known. Read the outputs first"):
            mm.plan(VARIABLES, {"dac:0": 0.0}, {"CH1": 1})
        with self.assertRaises(ValueError):
            mm.plan(VARIABLES, ZERO, {"n0": 1, "p0": 0, "DAC0": 0.2})  # one value too many
        with self.assertRaises(ValueError):
            mm.plan(VARIABLES, ZERO, {"gone": 1})
        with self.assertRaisesRegex(ValueError, "finite"):
            mm.plan(VARIABLES, ZERO, {"n0": float("nan")})
        targets, _held = mm.plan(VARIABLES, ZERO, {"n0": 2})
        with self.assertRaisesRegex(cl.ChannelLimitError, "Move refused: uVoltDAQ DAC0 would reach \\+1.406 V"):
            mm.check(cl.ChannelLimits(), ZERO, targets)

    def test_the_held_variable_stays_put_on_the_way(self):
        targets, _held = mm.plan(VARIABLES, ZERO, {"n0": 2})
        moves = mm.writes(WIDE, ZERO, targets)
        points = path(ZERO, moves)
        steps = [abs(value - before[output]) for (output, value), before in zip(moves, [ZERO] + points)]
        self.assertLessEqual(max(steps), 0.05 + 1e-9)
        # One output at a time, so p0 moves by at most one step's worth, never by a whole ramp's.
        self.assertLess(max(abs(float(P0.value(point))) for point in points), 1.2889 * 0.05 + 1e-9)
        self.assertEqual({output: points[-1][output] for output in targets}, targets)
        # Ramping one gate after the other would have swung p0 by 1 V.
        self.assertAlmostEqual(float(P0.value({**ZERO, "dac:0": targets["dac:0"]})), 1.0, places=3)

    def test_difference_limits_hold_on_the_way(self):
        limits = cl.ChannelLimits({output: (-5, 5) for output in cl.OUTPUTS},
                                  differences=[cl.DifferenceLimit("dac:0", "dac:1", 0.5)])
        start = {**ZERO, "dac:0": -1.0, "dac:1": -1.2}
        targets = {"dac:0": 1.0, "dac:1": 0.8}
        points = path(start, mm.writes(limits, start, targets))
        self.assertLessEqual(max(abs(point["dac:0"] - point["dac:1"]) for point in points), 0.5 + 1e-9)
        self.assertEqual({output: points[-1][output] for output in targets}, targets)

    def test_one_output_is_one_ramp(self):
        self.assertEqual(mm.writes(WIDE, ZERO, {"dac:2": 1.0}), [("dac:2", 1.0)])
        self.assertEqual(mm.writes(WIDE, ZERO, {"dac:2": 0.0}), [])
        # Ramps are only joined while they go the same way, so the path stays the same.
        self.assertEqual(mm.merge_ramps({"a": 0.0}, [("a", 0.1), ("a", 0.2), ("a", 0.1)]), [("a", 0.2), ("a", 0.1)])
        self.assertEqual(mm.merge_ramps({"a": 0.0, "b": 0.0}, [("a", 0.1), ("b", 0.1), ("a", 0.2)]),
                         [("a", 0.1), ("b", 0.1), ("a", 0.2)])
        self.assertAlmostEqual(mm.duration(ZERO, {"dac:0": 1.0, "smu:1": -0.5}, {"dac:0": 0.5, "smu:1": 0.1}), 7.0)


if __name__ == "__main__":
    unittest.main()
