# Bronkhorst pressure controller: recording and live chart

The Dashboard tab shows the pressure, its setpoint and the valve output of the
Bronkhorst controller, next to the helium level: the last 10 minutes to 24 hours,
updated every 2 s.

The instrument on COM4 is a **pressure controller** (type DEPC, model PID-AGD, range
0–100 mbar(g)), not a flow meter: it reports no flow. What is recorded, once per
second:

| Column | Meaning |
|---|---|
| `time_unix_s`, `time_local` | when, as Unix time and as local time |
| `pressure_mbar(g)` | the measured pressure (parameter 205) |
| `setpoint_mbar(g)` | the set pressure (206) |
| `valve_output_percent` | the valve output in % of its full scale (55; 0–16777215) |

The unit comes from the controller. If it is changed, a second file for that day
starts, with the new unit in its column names.

## A separate program records

[`bronkhorst_logger.py`](../bronkhorst_logger.py) runs in the background, without a
window, whether the dashboard is open or not. Use the files in `bronkhorst/`:

| Double-click | Does |
|---|---|
| `Bronkhorst-Start.bat` | switches recording on (never a second copy) |
| `Bronkhorst-Stop.bat` | switches it off on purpose; it stays off |
| `Bronkhorst-Status.bat` | shows whether it runs, the last reading and the end of the log when there is a problem |

**Only one program can use COM4.** To use FlowSuite (or another program) on the
controller, stop the recording first. Start it again afterwards.

**It restarts by itself only with the Windows task.** To install the task, run this
once, in the folder with the code that the dashboard runs from:

```powershell
python bronkhorst_logger.py install-task
```

The task starts the recording at log-on, and within 5 minutes after it ended for any
reason but `Bronkhorst-Stop.bat`. `python bronkhorst_logger.py remove-task` deletes
it. The task runs `bronkhorst_logger.py` from that folder, so a branch without that
file cannot restart the recording (a running one goes on).

It needs the package `bronkhorst-propar` in the Python that runs the dashboard:
`python -m pip install bronkhorst-propar`.

## Files

`Desktop\Python_Script\Bronkhorst`, outside the code folder, so that no git command
touches the data (set `G15_BRONKHORST_DIR` for another folder, for the recording
**and** the dashboard):

- `data\Bronkhorst_YYYY-MM-DD.csv`, one file per day, about 5 MB. Nothing deletes
  old ones. The first line, starting with `#`, describes the controller; the
  second has the column names:

  ```python
  import pandas as pd
  data = pd.read_csv("Bronkhorst_2026-12-01.csv", comment="#")
  ```
- `log\bronkhorst.log` and `log\watchdog.log`.
- `BRONKHORST_STOPPED.txt` while recording is switched off on purpose.

If a day's file cannot be written, for example while it is open in Excel, the
readings are kept in memory (up to about a day) and written once it can be.

## It cannot slow down a measurement

- The recording is a process of its own, at below-normal priority. It is the only
  one that uses the serial port, and it only reads: it never writes a parameter.
  One message (about 15 ms) asks for all three values. Reading once per second
  showed no measurable CPU use.
- The dashboard only reads the files: a thread at low priority reads the lines
  added since its last look, every 2 s, and the first read of the last 24 hours
  in pieces. The chart is drawn only while it is visible, at most two points
  per pixel (the lowest and the highest, so spikes stay visible).
- While COM4 is in use or the controller does not answer, the recording says so
  once in its log and tries again every 10 s.

## Colours

| Shown | Meaning |
|---|---|
| green | recording |
| **red** | no new reading for 30 s: the recording stopped, the controller is off, or COM4 is in use |
| grey | switched off on purpose, or no readings in the last 24 hours |

Gaps of more than 10 s are breaks in the curves.

## Code

[`bronkhorst_log.py`](../bronkhorst_log.py): the files, reading them and the states
(no Qt, no instrument). [`bronkhorst_logger.py`](../bronkhorst_logger.py): the
recording. [`measurements/bronkhorst_panel.py`](../measurements/bronkhorst_panel.py):
the thread and the chart. `tests/test_bronkhorst.py` uses a fake controller and
temporary files; no test opens a serial port. The dashboard tests set
`G15_BRONKHORST_DIR`, so they never read the real files.
