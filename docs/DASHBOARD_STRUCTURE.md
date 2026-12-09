# Dashboard tabs: structure and shared code

| Index | Tab | Module (`measurements/`) | Measures |
|---|---|---|---|
| 0 | Single Spectra | `single_spectra_gui.py` | spectra, live view |
| 1 | Dual-Gate Sweep | `Dual_gate_sweep_gui.py` | spectra vs two gates, or a gate and the field B ([FIELD_AXIS.md](FIELD_AXIS.md#the-dual-gate-sweep)), Keysight or uVoltDAQ outputs; time per point and estimate ([SWEEP_TIMING.md](SWEEP_TIMING.md)) |
| 2 | (hidden) | – | the B/V Sweep until 9 Dec 2026, now the Dual-Gate Sweep with B as an axis; its files open in the Data plotter |
| 3 | Vector Map | `photoluminescence_map_gui.py` | spectra vs scanner position; gate currents on IV channel pages (`map_currents.py`) |
| 4 | Scalar Map | `scalar_map_gui.py` | power meter vs scanner position; gate currents as in tab 3 |
| 5 | Dashboard | `position_tab.py` | positioners and magnet; helium-level plot ([LEVELMETER.md](LEVELMETER.md)); pressure controller ([BRONKHORST.md](BRONKHORST.md)) |
| 6 | Polarization control | `polarization_control_gui.py` | rotators |
| 7 | Position DGS | `position_dgs_gui.py`, a subclass of tab 1 | a dual-gate sweep at each scanner position |
| 8 | Capacitance | `capacitance_gui.py`, a gate-map tab | bridge C and D vs gates |
| 9 | Transport | `transport_gui.py`, a gate-map tab | four-probe R vs gates |

Indices are positional; new tabs are appended so earlier indices stay valid, and a
removed tab leaves a hidden one in its place (`lab_gui.RETIRED_BV_TAB`).

## Measurement setup (top bar)

The sample name, the data folder and the channel limits are set once for every
tab, in the window the top bar's **Measurement setup…** button opens
([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md)); the bar shows them. Each tab that
drives outputs shows their limits read-only (`setup_window.LimitsLine`) and
takes them from `measurement_setup.limits()`; none keeps limits of its own. A
new tab that drives outputs plans and checks its targets with
`ChannelLimits.check()` or `allowed()`, orders its ramps with
`channel_limits.plan_moves()` when a difference limit couples them, saves
`measurement_setup.snapshot().file_attributes()` in its files and saves under
`measurement_data_dir()`. The drivers refuse a step beyond the limits anyway.

## Gates panel

A dock right of the tabs sets any sweep variable or output by hand, and switches the
Keysight's outputs and source modes ([GATES_PANEL.md](GATES_PANEL.md)). It is the
only place for this, so the tabs have no manual controls of their own. While it
works, `measurement_active()` is True and no tab's Begin starts
(`manual_moves.panel_moving`); while a sweep or the queue runs, it is locked
(`gates_locked()`). A new tab that drives outputs needs both.

## Light and dark theme (top bar)

The **Dark theme** switch at the right of the top bar, after **Measurement
setup…** and **Open Data plotter…**, turns the dark theme on or off. Off, the
default, is the light theme as it always was. The switch acts at once (about a
second, with a busy cursor) on every tab, the measurement queue, the Measurement
setup window and the other dialogs, menus and tooltips, and on the plots:
background, axes and their grid, tick labels, titles and text. Crosshairs and
data lines keep their colours unless they would be hard to see; black ones turn
light grey. Red errors, amber warnings, green OK, the purple "simulated" label
and the amber note box keep their meaning in both themes.

The choice is saved in `gui_preferences.json` next to the code (not in git), so
the next start uses it; a missing or unreadable file means the light theme. The
Data plotter starts with the saved choice and follows the switch while it is
open. The Device Manager keeps its own dark look in both themes, and file
dialogs keep the Windows colours.

The colours are named once, in `TOKENS` in [`theme.py`](../theme.py), with a light
and a dark value each. The tabs keep writing their own light colours in their
stylesheets and pyqtgraph pens. While the dark theme is on, `theme.py` shows each
one's dark counterpart: the token with that light value, or else the same hue made
as readable on the dark background as it was on the light one.
`widget.styleSheet()` and `label.text()` still return what the code set. A tab
that colours outside stylesheets (a `QPainter`, a table item's colour) passes the
light colour through `theme.adapt(colour, role)` and repaints on
`theme.notifier().changed`; plots made after a window is built get the theme with
`theme.restyle_plots(widget)`.

## Data plotter (a separate program)

Saved files open in the Data plotter, [`data_plotter.py`](../data_plotter.py),
which runs as its own process ([DATA_PLOTTER_AND_LIVE.md](DATA_PLOTTER_AND_LIVE.md)).
It hosts the analysis windows of every measurement tab (0–4 and 7–9; not the
Dashboard or Polarization control tabs) on simulated devices, with their
acquisition controls hidden and their pollers stopped. The dashboard's **Open
Data plotter…** button only starts that program; the dashboard has no plotter
mode of its own. A new measurement tab needs a reader and a display function in
`data_plotter.py` to appear there.

## Gate-map tabs (8, 9)

These tabs sweep the same three electrodes (top gate, bottom gate, sample)
and differ only in what they read. They share:

- [`electrode_sweep.py`](../electrode_sweep.py): the n0/p0 and direct
  coordinates, sweep plans, voltage limits and duration estimate (no Qt);
- [`electrode_outputs.py`](../electrode_outputs.py): Keysight, DAC and
  external outputs, coordinated moves, and stop/pause;
- [`measurements/gate_map_gui.py`](../measurements/gate_map_gui.py):
  - `GateMapWindow`, with the measurement, sweep, run, electrode and live
    panels, the preview, maps with cuts and a crosshair, and save, autosave
    and open;
  - the sweep engine `run_plan` and the task and live-polling threads.

A subclass adds its instrument panel, its worker-side point read and its file
format. The dashboard handles every gate-map tab through
`LabMainWindow.gate_map_tabs` (busy state, settings, live poller, device
changes and shutdown), so adding another one, such as a DC IV map, needs no
changes to the dashboard's tab handling.

## Measurement queue

A dock below the tabs runs measurements of any measurement tab one after another,
each through its tab's own Begin ([MEASUREMENT_QUEUE.md](MEASUREMENT_QUEUE.md)).
The runner (`measurements/queue_panel.py`) talks to a tab only through an adapter,
`QueueAdapter`: the Dual-Gate adapter is in `measurements/dgs_queue.py`, the
others in `measurements/tab_queues.py`, and each tab provides the hooks of
`measurements/queue_hooks.py`. While a queue runs,
`LabMainWindow.measurement_active()` is True, also between its runs. So the tab
lock, the Device Manager and the pollers treat the whole queue as one
measurement; only the queue itself opens the next entry's tab. A new measurement
tab joins the queue with an adapter and those hooks.

## Evaluated and left separate

- **Spectroscopy tabs (0–4, 7).** Each has its own view popup, live poller and
  sweep worker. The copies have diverged (45–70 % similar line by line). Each
  one carries tab-specific safety behaviour: current compliance checks, pausing,
  live alignment and the plotter mode the Data plotter uses. Merging them, or
  Vector Map with Scalar Map (57 % similar), would mean rewriting working,
  safety-tuned code for little gain in use. If they are reworked later, a good
  first step is one shared view popup in `measurements/utils.py`.
- **Capacitance and Transport** stay separate tabs, although they share all
  of the code above. They need different instruments and wiring, and two tabs
  keep each one's settings and last run on screen.
- **`lab_gui.py`** still handles tabs 0–7 with per-index code; only the
  gate-map tabs go through the shared table.
