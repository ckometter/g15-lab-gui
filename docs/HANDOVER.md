# Handover, 1 December 2026

Where the project stands and what is open. How each part works is in its own
document, linked below. Update or delete this page when its points are done.

## New since v2026.11.26

| What | Document |
|---|---|
| **Measurement setup**: sample, data folder, channel and difference limits, sweep variables, ramp rates and Keysight current limits in one place | [MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md) |
| **Sweep variables**: any linear combination of outputs, such as n0 and p0, defined once; every tab sweeps and holds them on any outputs, DACs included | [MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#sweep-variables) |
| **Gates panel**: voltages and variables set by hand in one place; it replaces the manual controls of the tabs | [GATES_PANEL.md](GATES_PANEL.md) |
| **Queue** for every measurement tab; sweeps skip points beyond the limits (Dual-Gate, Position DGS) | [MEASUREMENT_QUEUE.md](MEASUREMENT_QUEUE.md) |
| **Dark theme** switch in the top bar | [DASHBOARD_STRUCTURE.md](DASHBOARD_STRUCTURE.md#light-and-dark-theme-top-bar) |
| **Bronkhorst pressure controller**: background recording and live chart | [BRONKHORST.md](BRONKHORST.md) |

## Check before the next measurement

- **Current limits.** Until 30 Nov 2026, 15:37, CH2 could run at 5 mA instead of
  100 nA; see the note in
  [GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md). Check both limits in the
  Measurement setup; one above 100 nA is shown in amber.
- **The Gates panel has only been used with simulated instruments.** Start with small
  steps on real ones, and check the preview line before you press Enter.

## Open

1. **Start the Bronkhorst recording** ([BRONKHORST.md](BRONKHORST.md)): close FlowSuite,
   double-click `bronkhorst/Bronkhorst-Start.bat`, and check the values against the
   controller. The finished recorder has not read the real controller yet: COM4 was in
   use. To restart it automatically, install the Windows task (optional).
2. **Position DGS: slow return at each new line.** After each line, X ramps back to its
   start at the **Slow X return** rate (0.2 V/s by default), before Y steps. Discussed,
   not changed. Raising that rate, up to the forward rate, is possible today. Scanning
   every second line backwards would avoid the return, but piezo hysteresis can shift
   those lines, so it needs a decision and a test.
3. **Old code to remove.** `measurements/Dual_gate_sweep_gui.py` defines many methods of
   its window twice; only the second copies run. The channel controls that the Gates
   panel replaces are hidden in the dashboard and only used by a Dual-Gate window
   running on its own. Decide whether that window is still needed.
4. **A crash of the test suite, not explained for certain.** On 1 Dec 2026 a full run
   crashed (exit code 139) while other test runs shared the PC. The same tests passed
   when run alone. Closed test windows then stayed in memory, up to 25 GB; they are
   deleted now (`tests/window_helpers.py`), and the next two full runs did not crash.
   The command below records where a crash happens, should one return.
5. **The tests change `value_storage`** in the folder they run in. The tests with
   windows redirect it to a temporary folder, yet a full run still writes the real
   file; the queue tests on their own do not. Find the write and redirect it, too.

## Tests

They use simulated instruments only. **Never run them in the folder the GUI runs
from**: a full run changes `value_storage` there, the GUI's saved settings (found on
1 Dec 2026). Use a separate checkout, with nothing heavy running next to it. In Git
Bash (about 12 minutes; 551 tests passed on 1 Dec 2026):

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
