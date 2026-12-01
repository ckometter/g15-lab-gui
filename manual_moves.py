"""Moves by hand from the Gates panel: sweep variables or outputs set to values.

Setting a variable keeps the other variables that share its outputs where they are now (the
best of them that fix the outputs: sweep_variables.suggest_holds), so "n0 = 2" moves the gates
with p0 held at its present value. Setting an output moves only that output. An output that
no set variable uses stays where it is.

A move goes along the straight line from where the outputs are to their targets, in steps of
at most 0.05 V on any output, each step in the order (or the finer steps) that keeps every
difference limit (channel_limits.plan_moves). On a straight line every held variable keeps its
value the whole way: moving n0 at a held p0 never swings p0, as ramping one gate after the
other would. Everything is checked against the Measurement setup's limits before anything
moves; the drivers check every step again.
"""
import math

import channel_limits as cl
import sweep_variables as sv
from electrode_sweep import interpolate_path
from gate_safety import GATE_MAX_RAMP_STEP_V


def plan(variables, present, requests, allowed=cl.OUTPUTS):
    """(targets, held): the output voltages ({output: V}) that set ``requests`` ({name: value},
    sweep variables or outputs), and the variables held at their present value [(name, V)].

    ``present``: {output: V} where the outputs are now. Raises ValueError (VariableError) when a
    name is unknown, a held variable's outputs are not known, the outputs are not ``allowed`` or
    the variables cannot fix them.
    """
    names = [variables.require(name).name for name in requests]
    values = {variables.require(name).name: float(value) for name, value in requests.items()}
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be set to a finite value.")
    held = []
    for name in sv.suggest_holds(variables, names, [], allowed):
        variable = variables.get(name)
        unknown = [output for output in variable.outputs if output not in present]
        if unknown:
            raise ValueError(f"{variable.name} would stay where it is, but the voltage of "
                             f"{sv.output_list(unknown)} is not known. Read the outputs first.")
        held.append((variable.name, float(variable.value(present))))
    volts = sv.solve(variables, list(values.items()) + held)
    stray = [output for output in volts if output not in allowed]
    if stray:
        raise ValueError(f"{', '.join(names)} use{'s' if len(names) == 1 else ''} {sv.output_list(stray)}, "
                         "which is not connected.")
    return {output: float(value) for output, value in volts.items()}, held


def check(limits, present, targets):
    """Raise ValueError naming the first limit the targets would cross; the other outputs stay
    at their ``present`` voltages."""
    fixed = {output: value for output, value in present.items() if output not in targets}
    limits.check(targets, fixed=fixed, context="Move refused")


def writes(limits, present, targets, max_step=GATE_MAX_RAMP_STEP_V):
    """[(output, V), ...]: the ramps from ``present`` to ``targets`` along the straight line, at
    most ``max_step`` volts on any output per step, each step ordered (or split) so that every
    channel limit holds on the way. Outputs already at their target are left out."""
    order = [output for output in cl.OUTPUTS if output in targets]
    start = {output: float(present[output]) for output in order}
    end = {output: float(targets[output]) for output in order}
    fixed = {output: value for output, value in present.items() if output not in end}
    moves, previous = [], dict(start)
    if all(math.isclose(start[output], end[output], rel_tol=0.0, abs_tol=1e-12) for output in order):
        return moves
    for point in interpolate_path(start, end, max_step):
        moves.extend(cl.plan_moves(limits, previous, point, fixed=fixed, order=order))
        previous = point
    return moves


def describe(variables, requests, targets, held):
    """'n0 = 2 with p0 held at 0: DAC0 +1.406 V, DAC1 +0.776 V' for the panel's preview."""
    asked = ", ".join(f"{name} = {float(value):g}" for name, value in requests.items())
    holding = f" with {', '.join(f'{name} held at {value:.4g}' for name, value in held)}" if held else ""
    moves = ", ".join(f"{cl.SHORT_NAMES[output]} {value:+.4f} V" for output, value in
                      sorted(targets.items(), key=lambda item: cl.OUTPUTS.index(item[0])))
    return f"{asked}{holding}: {moves}"
