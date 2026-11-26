"""Which grid points a dual-gate sweep measures when part of its grid is beyond a limit."""
import unittest

import numpy as np

import channel_limits as cl
from gate_sweep_plan import HOLD_C2, channel_window, plan_sweep

IDENTITY = dict(a=1.0, b=0.0, c=0.0, d=1.0)
# n0 = V1 + V2 and p0 = V1 - V2: with V1 and V2 each within +/-1 V, (n0, p0) fills a diamond.
N0_P0 = dict(a=1.0, b=1.0, c=1.0, d=-1.0)
# Every output -1 V to +1 V, as in a new Measurement setup.
ONE_VOLT = cl.ChannelLimits()


def sweep(c1=(-1, 1, 3), c2=(-1, 1, 3), matrix=IDENTITY, **extra):
    params = dict(matrix, c1_start=c1[0], c1_end=c1[1], c1_pts=c1[2],
                  c2_start=c2[0], c2_end=c2[1], c2_pts=c2[2],
                  sweep_mode=HOLD_C2, serpentine=False, channel_limits=ONE_VOLT)
    params.update(extra)
    return params


def old_order(c1_pts, c2_pts, sweep_mode, serpentine):
    """The order the sweep loop used before 26 Nov 2026, when every point had to be within the limits."""
    hold_c2 = sweep_mode == HOLD_C2
    outer, inner = (c2_pts, c1_pts) if hold_c2 else (c1_pts, c2_pts)
    order = []
    for o in range(outer):
        steps = range(inner - 1, -1, -1) if serpentine and o % 2 == 1 else range(inner)
        order.extend((k, o) if hold_c2 else (o, k) for k in steps)
    return order


class GateSweepPlanTests(unittest.TestCase):
    def test_a_grid_within_the_limits_is_measured_in_the_same_order_as_before(self):
        for mode in (HOLD_C2, 'Hold C1, sweep C2'):
            for serpentine in (False, True):
                with self.subTest(mode=mode, serpentine=serpentine):
                    plan = plan_sweep(sweep(c1=(-1, 1, 4), c2=(-0.5, 0.5, 3), sweep_mode=mode, serpentine=serpentine))
                    self.assertEqual(list(plan.order), old_order(4, 3, mode, serpentine))
                    self.assertTrue(plan.in_limits.all())
                    self.assertEqual(plan.summary(), 'All 12 points are within the channel limits.')

    def test_n0_fast_axis_runs_from_the_lowest_to_the_highest_allowed_n0_of_each_p0(self):
        # The example of 26 Nov 2026: n0 fast, p0 slow; only the diamond |V1|, |V2| <= 1 V is measured.
        plan = plan_sweep(sweep(c1=(-2, 2, 5), c2=(-2, 2, 5), matrix=N0_P0))
        rows = {}
        for i, j in plan.order:
            rows.setdefault(j, []).append(i)
        self.assertEqual(rows, {0: [2], 1: [1, 2, 3], 2: [0, 1, 2, 3, 4], 3: [1, 2, 3], 4: [2]})
        self.assertEqual(list(rows), [0, 1, 2, 3, 4])  # p0 rows from the lowest up
        self.assertEqual(plan.summary(), '13 of 25 points are within the channel limits; the other 12 are skipped.')
        for i, j in plan.order:
            self.assertLessEqual(abs(plan.v1[j, i]), 1 + 1e-12)
            self.assertLessEqual(abs(plan.v2[j, i]), 1 + 1e-12)
        outside = ~plan.in_limits
        self.assertTrue(np.all((np.abs(plan.v1[outside]) > 1) | (np.abs(plan.v2[outside]) > 1)))

    def test_ramps_between_measured_points_stay_within_the_limits(self):
        # The sweep ramps V1, then V2: the corner (new V1, old V2) must be allowed too.
        for serpentine in (False, True):
            plan = plan_sweep(sweep(c1=(-2, 2, 9), c2=(-2, 2, 9), matrix=N0_P0, serpentine=serpentine))
            for (i0, j0), (i1, j1) in zip(plan.order, plan.order[1:]):
                for v1, v2 in ((plan.v1[j1, i1], plan.v2[j0, i0]), (plan.v1[j1, i1], plan.v2[j1, i1])):
                    self.assertLessEqual(abs(v1), 1 + 1e-12)
                    self.assertLessEqual(abs(v2), 1 + 1e-12)

    def test_rows_without_an_allowed_point_are_skipped_and_serpentine_alternates_measured_rows(self):
        plan = plan_sweep(sweep(c1=(-1, 1, 3), c2=(-2, 2, 5), serpentine=True))
        self.assertEqual(list(plan.order), [(0, 1), (1, 1), (2, 1), (2, 2), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)])
        self.assertFalse(plan.in_limits[0].any() or plan.in_limits[4].any())

    def test_a_gate_gets_the_limits_of_the_output_driving_it(self):
        # Without a Measurement setup only the instrument ranges apply: the DAC's +/-10 V.
        params = sweep(c1=(-12, 12, 7), c2=(0, 0, 1), channel_limits=cl.ChannelLimits.instrument_ranges(),
                       gate_outputs={1: 'dac:0', 2: 'smu:2'})
        self.assertEqual(channel_window(1, params), (-10.0, 10.0))
        plan = plan_sweep(params)
        self.assertEqual([plan.c1[i] for i, _ in plan.order], [-8.0, -4.0, 0.0, 4.0, 8.0])
        # The window belongs to the output: DAC0's, whichever gate it drives.
        limits = cl.ChannelLimits({'dac:0': (-4.0, 8.0)})
        params.update(channel_limits=limits)
        self.assertEqual([plan_sweep(params).c1[i] for i, _ in plan_sweep(params).order], [-4.0, 0.0, 4.0, 8.0])
        params.update(gate_outputs={1: 'smu:1', 2: 'dac:0'})
        self.assertEqual(channel_window(1, params), (-1.0, 1.0))
        self.assertEqual(channel_window(2, params), (-4.0, 8.0))

    def test_a_difference_limit_between_the_gates_bounds_the_measured_region(self):
        # |V1 - V2| <= 1 V cuts the corners of the square grid off: 7 of 9 points remain.
        limits = cl.ChannelLimits(differences=[('smu:1', 'smu:2', 1.0)])
        plan = plan_sweep(sweep(channel_limits=limits))
        self.assertEqual(np.argwhere(~plan.in_limits).tolist(), [[0, 2], [2, 0]])  # (V1, V2) = (+1, -1), (-1, +1)
        self.assertEqual(plan.points, 7)
        with self.assertRaisesRegex(ValueError, r'channel 2 -1 to \+1 V; \|CH1 − CH2\| ≤ 1 V\)'):
            plan_sweep(sweep(c1=(1, 1, 1), c2=(-1, -1, 1), channel_limits=limits))

    def test_an_output_the_sweep_does_not_drive_counts_where_it_is(self):
        # |CH1 - DAC0| <= 0.5 V with DAC0 at +0.5 V: V1 only from 0 V to +1 V.
        limits = cl.ChannelLimits(differences=[('smu:1', 'dac:0', 0.5)])
        plan = plan_sweep(sweep(c2=(0, 0, 1), channel_limits=limits, fixed_setpoints={'dac:0': 0.5}))
        self.assertEqual([plan.c1[i] for i, _ in plan.order], [0.0, 1.0])
        # Unknown, it is not limited here; the drivers check it with its actual voltage.
        self.assertEqual(plan_sweep(sweep(c2=(0, 0, 1), channel_limits=limits)).points, 3)

    def test_a_voltage_at_a_limit_up_to_rounding_is_allowed(self):
        self.assertEqual(plan_sweep(sweep(c1=(1 + 5e-10, 0, 1), c2=(0, 0, 1))).points, 1)
        with self.assertRaises(ValueError):
            plan_sweep(sweep(c1=(1 + 2e-9, 0, 1), c2=(0, 0, 1)))

    def test_only_a_grid_entirely_beyond_the_limits_blocks_the_sweep(self):
        with self.assertRaisesRegex(ValueError, r'^No point of this sweep is within the channel limits '
                                                r'\(channel 1 -1 to \+1 V, channel 2 -1 to \+1 V\)\.'):
            plan_sweep(sweep(c1=(2, 3, 2)))
        with self.assertRaisesRegex(ValueError, 'singular'):
            plan_sweep(sweep(matrix=dict(a=1.0, b=1.0, c=1.0, d=1.0)))


if __name__ == '__main__':
    unittest.main()
