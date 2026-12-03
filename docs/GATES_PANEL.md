# Gates panel: set voltages and variables by hand

The **Gates** button in the status bar opens a panel to the right of the tabs. It
sets every output and every sweep variable by hand, in one place, for quick
exploration. **Set by hand…** in Dual-Gate, Position DGS, Capacitance and Transport
opens it too. Since December 2026 it replaces their own manual controls: the
channel setpoints, ramp rates, current limits, output switches and source modes of
Dual-Gate and Position DGS, and **Ramp to x, y**, **Ramp to 0 V** and the **DAC
ramp rate** of Capacitance and Transport. Like any dock, it can be moved or undocked.

## Moving

Each row is a sweep variable of the [Measurement setup](MEASUREMENT_SETUP.md), such
as n0, or an output (CH1, CH2, DAC0–DAC3), with its value **now**.

| Do this | What happens |
|---|---|
| type a value, press **Enter** or **Go** | that row moves there |
| **−** / **+** | it moves by the section's step, from where it is now |
| type in several rows, **Go to all** | the edited rows (yellow) move together |
| **All to 0 V** | every output whose voltage is known moves to 0 V together; a Keysight channel that sources a current stays |
| **Stop** | the move stops; the outputs stay at their last values |
| **Read** | reads every output from the instruments, and the Keysight's current |
| **Clear** | forgets the typed values |

**Setting a variable keeps the others that share its outputs.** With n0 and p0 on
DAC0 and DAC1, n0 = 2 keeps p0 at its present value. The line above the rows
always shows what a move would do, for example *n0 = 2 with p0 held at 0: DAC0
+1.4063 V, DAC1 +0.7759 V (about 2 s)*, or in red why it is refused. Setting an
output moves only that output; a variable that uses it then changes.

**The held variable also stays on the way.** The outputs follow the straight line
between the two points, in steps of at most 0.05 V. One full ramp after the other
would not: from 0, n0 = 2 would swing p0 to 1 V and back.

Type numbers as in the other fields (`0.5`, `5e-3`, `20 mV`). Text it cannot read,
or a number outside the range, moves nothing and the panel says why; it never falls
back to another number. After a move the box is ready for the next value.

A row shows its value until you type in it; an edited row keeps its text until the
move is done, or **Clear**. A value is "—" while an output's voltage is not known:
press **Read**. Opening the panel the first time reads everything.

## The Keysight's current

Next to each Keysight channel that is on, the panel shows its measured voltage and
current. Since 2 Dec 2026 they are live:

- **While the panel is open and idle**, they are read about every second.
- **During a move**, about once a second, between the steps of the ramp. You see
  the leakage while the gates move, not only at the end.
- **They pause** while a sweep, the queue or a tab's ramp uses the Keysight, and
  while instruments connect, as the tabs' status readouts do. They go on by
  themselves afterwards. A value older than the last change of instruments is
  not shown.
- **A channel that is off is not measured**: the Keysight can switch an output on
  to measure it. Its measured values stay empty.

**Read** still reads every output and the current at once, for example after a
change at the front panel.

## What protects the sample

- Every move is checked before anything moves, against every channel and difference
  limit of the Measurement setup, with the other outputs where they are now. A
  difference limit is kept on the way, too. The drivers check each step again.
- Before the first step, each output that moves (and each held variable's outputs)
  is read. If one is more than 1 mV from what the panel showed, for example after a
  change at the front panel, nothing moves; the panel shows the new value.
- Outputs ramp at their rates in the Measurement setup. The Keysight's current
  limits also come from there and are confirmed before every ramp.
- Until an instrument's limits are confirmed, its outputs only move toward 0 V.
- **Keysight outputs**: **On** first checks the set voltage against the limits, then
  ramps from 0 V to it. **Off** is immediate, also during a move, which it stops.
  The source mode changes only while the output is off. In current mode the row
  sets a current (at most ±100 nA); the channel's voltage is then not set here, so
  its row and the variables that use it cannot move.

## With measurements

- The panel is locked while a sweep (also an interrupted one), the measurement
  queue or a Capacitance balance runs, and says why.
- **Single Spectra may run**, also live, so you can watch a spectrum while the gates
  move. From any other tab you can open Single Spectra during a move; the remaining
  tabs wait for the end of the move.
- While the panel reads or moves, no sweep begins, the queue does not start, devices
  and the Measurement setup cannot change, and the status pollers pause
  (`LabMainWindow.gates_moving()`, part of `measurement_active()`).
- Closing the dashboard stops a move first.
- Each action and its result is also in the application log.

## Code

- [`manual_moves.py`](../manual_moves.py): what moves, the checks and the steps (no Qt).
- [`measurements/gates_panel.py`](../measurements/gates_panel.py): the panel. Moves
  and reads run in a `GateWorker` thread; its `step_done` reads the current between
  the steps of a move. The idle reads run in a `LiveWorker` thread (`read_live`,
  every `LIVE_S`), which holds the Keysight's own lock from reading the output
  switch to the measurement. A sweep tab's Begin asks
  `manual_moves.panel_moving(self)`; a new tab needs that check and its
  `dashboard` set in `lab_gui.py`, and belongs in `LabMainWindow.gates_locked()`.
- In the dashboard, Dual-Gate and Position DGS hide their old channel controls
  (`show_manual_controls`); a Dual-Gate window running on its own still shows them.
- Tests: `tests/test_manual_moves.py`, `tests/test_gates_panel.py`, which types with
  real key presses. They found that an earlier version read "0.5" as 5 V, because the
  live preview reformatted the text while it was typed.

## Potentially dangerous

- A move takes effect as soon as you press Enter. Read the preview first: a
  variable can move two outputs at once.
- The limits are only as safe as what the Measurement setup says.
- Text in a box is in volts (nA for a sourced current), unless it has another
  prefix, such as `20 mV`.
