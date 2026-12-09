# Handover, 2 December 2026

Where the project stands and what is open. How each part works is in its own
document, linked below. Update or delete this page when its points are done.

The state handed over is the tag `v2026.12.02` on `main`. The full test suite passed
on it (552 tests). A GUI that was started before 2 Dec 2026 still runs the old code
until it is restarted.

## New since v2026.11.26

| What | Document |
|---|---|
| **Measurement setup**: sample, data folder, channel and difference limits, sweep variables, ramp rates and Keysight current limits in one place | [MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md) |
| **Sweep variables**: any linear combination of outputs, such as n0 and p0, defined once; every tab sweeps and holds them on any outputs, DACs included | [MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#sweep-variables) |
| **Gates panel**: voltages and variables set by hand in one place; it replaces the manual controls of the tabs | [GATES_PANEL.md](GATES_PANEL.md) |
| **Queue** for every measurement tab; sweeps skip points beyond the limits (Dual-Gate, Position DGS) | [MEASUREMENT_QUEUE.md](MEASUREMENT_QUEUE.md) |
| **Dark theme** switch in the top bar | [DASHBOARD_STRUCTURE.md](DASHBOARD_STRUCTURE.md#light-and-dark-theme-top-bar) |
| **Bronkhorst pressure controller**: background recording and live chart | [BRONKHORST.md](BRONKHORST.md) |

## New after the handover

| What | Document |
|---|---|
| **B as an axis** of Capacitance and Transport: the magnet ramps to each field and waits, then the gates move. The Measurement setup holds the field window and ramp rate. Every file records the field | [FIELD_AXIS.md](FIELD_AXIS.md) |
| **Live Keysight current** in the Gates panel: about every second while it is open, also during a move | [GATES_PANEL.md](GATES_PANEL.md#the-keysights-current) |
| **Scanner increment up to 10 V** (was 1 V); a large increment moves the scanner in jumps | [position_motion.md](position_motion.md) |
| **Scanner at any angle, in µm**: the Measurement setup holds the scanner's µm per V, and Calibrate in the Dashboard measures it. The Dashboard's arrows turn, and a Move row goes any distance in any direction. Vector Map, Scalar Map and Position DGS scan at an angle, every position checked before anything moves | [position_motion.md](position_motion.md#microns-and-angles), [POSITION_DGS.md](POSITION_DGS.md#scans-at-an-angle) |
| **Gate currents in the Vector and Scalar Maps**: IV channel 1 and 2 pages, as in the Dual-Gate sweep, in the tabs and the Data plotter. A current that cannot be read is NaN, no longer 0 A. A map scanned from high to low is no longer drawn mirrored, and the Scalar Map no longer swaps X and Y | [GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md#gate-currents-in-the-vector-and-scalar-maps) |

## Check before the next measurement

- **Current limits.** Until 30 Nov 2026, 15:37, CH2 could run at 5 mA instead of
  100 nA; see the note in
  [GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md). Check both limits in the
  Measurement setup; one above 100 nA is shown in amber.
- **B/V Sweep's field ramp** changed on 3 Dec 2026 and was tried with the simulated magnet
  only. Resume after an Interrupt during a ramp now ramps on to the target; before, the next
  point was measured where Interrupt had held the field. Each ramp to a new field takes at
  least 1 s, and a magnet that stops more than 2 mT short ends the sweep with an error.
- **The Gates panel has only been used with simulated instruments.** Start with small
  steps on real ones, and check the preview line before you press Enter.
- **B as an axis has only been used with the simulated magnet.** After the update the
  Measurement setup opens with a note: set the field window and rate there (±1 T at
  0.5 T/min to start with). Watch the first ramps on the magnet's own display.
- **The scanner at an angle and in µm has only been used with the simulated ANC300**
  (6 Dec 2026). Until a µm per V is set, positions stay in volts, and at 0° scans
  and arrows move as before. Try a short turned move and a small turned scan first,
  and watch both outputs: they ramp together.

## Running on the lab PC

- **Bronkhorst recording** ([BRONKHORST.md](BRONKHORST.md)): runs since 2 Dec 2026,
  14:51, without FlowSuite. The Windows task "Bronkhorst recording watchdog" restarts
  it at log-on and within 5 minutes after it stops; a simulated crash was restarted
  within a second. FlowSuite is only needed to change the controller's settings: stop
  the recording with `bronkhorst/Bronkhorst-Stop.bat` first, and start it again after.
  The task runs `bronkhorst_logger.py` from the GUI's code folder, so keep that folder
  on a branch that has the file.
- **Level meter**: unchanged ([LEVELMETER.md](LEVELMETER.md)).

## Open

1. **Compare the recorded pressure with the controller's own readout** once. The values
   are plausible, but nobody has compared them with the instrument or FlowSuite yet.
2. **Position DGS: slow return at each new line.** After each line, X ramps back to its
   start at the **Slow X return** rate (0.2 V/s by default), before Y steps. Since
   2 Dec 2026 the tab remembers its two rates and the settling time between starts, so
   a faster return (up to the forward rate) has to be set only once
   ([POSITION_DGS.md](POSITION_DGS.md)). Scanning every second line backwards would
   avoid the return, but piezo hysteresis can shift those lines, so it needs a decision
   and a test.
3. **Old code to remove.** `measurements/Dual_gate_sweep_gui.py` defines many methods of
   its window twice; only the second copies run. The channel controls that the Gates
   panel replaces are hidden in the dashboard and only used by a Dual-Gate window
   running on its own. Decide whether that window is still needed.
4. **A crash of the test suite, not explained for certain.** On 1 Dec 2026 a full run
   crashed (exit code 139) while other test runs shared the PC. The same tests passed
   when run alone. Closed test windows then stayed in memory, up to 25 GB; they are
   deleted now (`tests/window_helpers.py`), and the next four full runs did not crash.
   The command below records where a crash happens, should one return.

## Tests

They use simulated instruments only. **Do not run them in the folder the GUI runs
from**, but in a separate checkout, with nothing heavy running next to it. Until
1 Dec 2026, a full run wrote the GUI's saved settings (`value_storage`) in the folder
it ran in. The three writes found are redirected now, but a new test could write there
again. In Git Bash (about 12 minutes; 552 tests passed on 1 and 2 Dec 2026):

```bash
git worktree add --detach ../g15-tests main   # once; later: git -C ../g15-tests checkout --detach main
cd ../g15-tests
QT_QPA_PLATFORM=offscreen PYTHONPATH=tests PYTHONIOENCODING=utf-8 \
  python -X faulthandler -u -m unittest discover -v -s tests > suite.log 2>&1
echo "python exit code: $?"
```

A run passed only if the log ends with `Ran N tests` and `OK` **and** Python's exit
code is 0.

## Rules that matter here

- The repository is public: no passwords, webhook URLs or measurement data. The Slack
  webhook stays only in the level meter's folder.
- `value_storage` is tracked, but holds this PC's settings: leave its changes out of
  commits. `measurement_setup.json` and `gui_preferences.json` are ignored by git.
- Never carry a protection limit over from old settings: start at the safe default.
- Tests never open a serial port: opening the uVoltDAQ's can reset its Arduino.
