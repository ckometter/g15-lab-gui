# Measurement setup: sample, data folder and channel limits

The sample name, the data folder and the channel limits belong to the sample and
the cooldown, not to a tab, so they are set in one place for every tab: the
**Measurement setup** window. Until 26 Nov 2026 each tab kept its own: Dual-Gate
and Position DGS had separate gate windows, Capacitance and Transport each had a
Max |V| and dielectric limits, and B/V Sweep and the maps had no limit but the
SMU's ±210 V. Only Capacitance and Transport asked for a sample name.

The code is in [`measurement_setup.py`](../measurement_setup.py) (the setup and its
file), [`channel_limits.py`](../channel_limits.py) (the limits, the ramp order and
the drivers' check) and [`measurements/setup_window.py`](../measurements/setup_window.py)
(the window and each tab's limits line).

## When it asks

- **Opening the dashboard.** The first **Open Measurement Dashboard** after each
  start of the program shows the window, filled in with the last values; when
  nothing changed, **Use these settings** is one click. **Cancel** keeps the
  dashboard closed. Going back to the dashboard from the Device Manager later does
  not ask again.
- **After a physical Keysight or uVoltDAQ connects** (Connect / Check in the Device
  Manager, once the device check ends), the window opens again with that
  instrument's outputs marked blue. Checking an instrument that is already
  connected, or a fallback to simulation, does not ask.
- **At any time** from the dashboard's top bar (**Measurement setup…**) or the
  **Measurement setup…** button on a tab's limits line, except while a
  measurement, the queue or a ramp runs: the limits never change under a run.

Until the limits are confirmed after the program starts, and again after an
instrument connects, that instrument's outputs may only move toward 0 V; a sweep
on them is refused with the reason. The top bar and the tabs' limits lines say
so in amber.

## What it holds

- **Sample**: saved in every data file, in every format (see
  [In the files](#in-the-files)), and shown in the Data plotter's info line.
  Filenames are unchanged.
- **Data folder**: every tab saves under it, in the same dated folders as before
  (`<folder>/YYYY-MM-DD/`, recovery files in `autosave/` there), and so do the
  queue's copies, its records and its saved queues (`<folder>/queues/`). The Data
  plotter opens there. Empty or the code folder's `data` folder means `data`
  inside the code folder, as before. On a network drive the recovery files stay on
  this computer (`data/YYYY-MM-DD/autosave` in the code folder), so a network drop
  cannot interrupt a run. A folder that does not exist is created on OK.
- **Channel limits**, below.

The setup is saved in `measurement_setup.json` next to the code (ignored by git),
not in `value_storage`, so a tab saving its own settings cannot overwrite it. A
missing or unreadable file gives -1 V to +1 V for every output, never an
instrument's full range, and the window says why.

## Channel limits

The limits belong to the physical outputs every tab drives: **Keysight CH1** and
**CH2**, and the uVoltDAQ's **DAC0** to **DAC3**. Each has

- a **lowest** and a **highest** voltage. Both include 0 V (switching an output on
  and the end ramps pass through it), within the instrument's range: ±210 V for
  the Keysight, ±10 V for the uVoltDAQ;
- an optional label (**Connected to**), for example "top gate", which the window,
  the tabs and the error messages show.

**Difference limits** (optional) bound |A − B| for two outputs: for example between
two gates that overlap, or across a gate dielectric when the sample is driven by
another output. A pair has at most one.

The **Now** column shows each output's setpoint when the window opens, red when it
is outside the limits being entered: such an output may only move back toward
them.

Because the limits belong to the outputs, rewiring an electrode to another output
means moving its limits there too. An electrode held externally (Capacitance and
Transport: "Not driven") has no output, so no limit here; with the sample held at
0 V, the gates' own windows bound the voltage across their dielectrics.

### Where they apply

- **Dual-Gate Sweep, Position DGS and the queue** measure only the grid points
  within the limits of the outputs driving V1 and V2, including any difference
  limit between them, or with an output the sweep does not drive (at its voltage
  when Begin is pressed). Points beyond them are skipped, as described in
  [GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md#channel-limits-in-gate-sweeps);
  only a sweep with no point within the limits is refused.
- **B/V Sweep and the Vector and Scalar maps** refuse a sweep with any point beyond
  the limits of Keysight CH1 and CH2, before any device changes.
- **Capacitance and Transport** refuse a sweep, a Go to or a ramp to 0 V with any
  target beyond the limits of the outputs their electrodes are wired to.
- **Manual setpoints** and switching an output on are refused beyond the limits,
  also a difference limit with the other output's voltage now.

### Difference limits on the way

A difference limit can break in the middle of a move whose two ends both keep it:
when V1 ramps first while V2 waits, V1 − V2 changes by the whole of V1's step. So
the tabs that ramp one output after the other (Dual-Gate, Position DGS, B/V Sweep,
the maps and Dual-Gate's end ramp) pick the order that keeps every difference limit;
when no order of whole ramps does, they split the move along the straight line
into 2, 4, 8, … equal steps, each in its own order (`channel_limits.plan_moves`).
Without a difference limit between the moving outputs they ramp V1 and then V2, as
before. Capacitance and Transport already move all electrodes together in small
steps; each step now orders its ramps the same way, and so does the uVoltDAQ's ramp
to 0 V before INITIALIZE.

### In the drivers

The Keysight and uVoltDAQ drivers check every voltage step against the limits in
use (`channel_limits.check_write`). A step must keep every limit; an output that is
already outside one, after the limits were narrowed, may only move back toward it.
The check uses the other outputs' last written or read setpoints, so it covers
difference limits across instruments too. So no tab, manual setpoint, queue entry
or script running in the dashboard can get past the limits. The check is installed
when the dashboard program starts; without it (tests, scripts that create the
drivers themselves) only the instrument ranges apply. While a Keysight channel
sources current, its voltage compliance is lowered so that the output stays within
its window and its difference limits.

### In the files

Every data file records the setup it ran with, taken when the run (or the
spectrum's acquisition) started. HDF5 files have the attributes `sample_name` and
`channel_limits_json`, the limits as JSON (`ChannelLimits.from_dict` reads it
back). Single Spectra's other formats have them too: JSON files in
`metadata.sample_name` and `metadata.channel_limits`, CSV and TXT files in the
header lines `# Sample: …` and `# Channel limits: {…}`. A character the
default Windows encoding lacks, such as ₂, is written there as `₂`. Those two
header lines were added on 26 Nov 2026, so a script that skips a fixed number of
header lines needs two more (`numpy.loadtxt(..., comments="#")` is unaffected).
Dual-Gate files also keep `gate_limit_ch1_min_V` … `gate_limit_ch2_max_V`, the
windows of the outputs driving the gates. The queue's record lists the limits in
its envelope.

```python
import json
import h5py
import channel_limits as cl

with h5py.File("my_DGS.h5", "r") as f:
    limits = cl.ChannelLimits.from_dict(json.loads(f.attrs["channel_limits_json"]))
    print(f.attrs["sample_name"], limits.summary())
```

## The first start after the update

Without `measurement_setup.json`, the window starts from the limits the tabs kept
in `value_storage`. Each output gets the narrowest window any tab gave it:
Dual-Gate's window for the output driving each gate, and the Max |V| of
Capacitance and Transport for every output they wire to an electrode. Their
dielectric limits become difference limits between the outputs wired to the gate
and to the sample. An output gets the electrode's name as its label where the tabs
agree on it. Outputs that no tab limited start at -1 V to +1 V. The note at the top
of the window lists where each value came from; check them all before you measure.
