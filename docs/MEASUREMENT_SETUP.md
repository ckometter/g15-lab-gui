# Measurement setup: sample, data folder, channel limits and sweep variables

The sample name, the data folder, the channel limits and the sweep variables belong
to the sample and the cooldown, not to a tab, so they are set in one place for every
tab: the **Measurement setup** window. Until 26 Nov 2026 each tab kept its own: Dual-Gate
and Position DGS had separate gate windows, Capacitance and Transport each had a
Max |V| and dielectric limits, and B/V Sweep and the maps had no limit but the
SMU's ±210 V. Only Capacitance and Transport asked for a sample name.

The code is in [`measurement_setup.py`](../measurement_setup.py) (the setup and its
file), [`channel_limits.py`](../channel_limits.py) (the limits, the ramp order and
the drivers' check), [`sweep_variables.py`](../sweep_variables.py) (the variables and
what a sweep must hold), [`measurements/setup_window.py`](../measurements/setup_window.py)
(the window and each tab's limits line) and
[`measurements/variable_widgets.py`](../measurements/variable_widgets.py) (the tabs'
axis choosers and **Hold … at …** rows).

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
  inside the code folder, as before. On a network drive a run writes its recovery
  file on this computer (`data/YYYY-MM-DD/autosave` in the code folder), so a network
  drop cannot interrupt it, and the file moves to `<folder>/YYYY-MM-DD/autosave` when
  the run ends; a file already there keeps its name and the new one gets `_2`. If the
  folder cannot be reached then, the file stays on this computer and the Device
  Manager's log says where. (Until 9 Dec 2026 the recovery files stayed on this
  computer.) A folder that does not exist is created on OK.
- **Channel limits**, below.
- **Ramp rates and current limits** of the outputs, [below](#ramp-rates-and-current-limits).
- **Magnet**: how far and how fast Capacitance and Transport may take the field
  when B is one of their axes, [below](#magnet).
- **Scanner**: the ANC300 scanner's µm per V, [below](#scanner).
- **Sweep variables**: what every tab sweeps and holds, [below](#sweep-variables).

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
- **The Vector and Scalar maps** refuse a sweep with any point beyond
  the limits of the outputs their variables drive, before any device changes.
- **Capacitance and Transport** refuse a sweep, a Go to or a ramp to 0 V with any
  target beyond the limits of the outputs their electrodes are wired to.
- **Manual setpoints** and switching an output on are refused beyond the limits,
  also a difference limit with the other output's voltage now.

### Difference limits on the way

A difference limit can break in the middle of a move whose two ends both keep it:
when V1 ramps first while V2 waits, V1 − V2 changes by the whole of V1's step. So
the tabs that ramp one output after the other (Dual-Gate, Position DGS,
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
difference limits across instruments too. So no tab, move by hand, queue entry
or script running in the dashboard can get past the limits. The check is installed
when the dashboard program starts; without it (tests, scripts that create the
drivers themselves) only the instrument ranges apply. While a Keysight channel
sources current, its voltage compliance is lowered so that the output stays within
its window and its difference limits.

## Ramp rates and current limits

Each output has one ramp rate (0.0001 to 10 V/s, 0.1 V/s by default), used by every
tab's sweeps, their time estimates and the [Gates panel](GATES_PANEL.md). Keysight
CH1 and CH2 also have a current limit (1 nA to 3 A, 100 nA by default); the Keysight
sets and confirms it before every ramp and before switching on
([GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md)). A limit above 100 nA is
shown in amber. The uVoltDAQ has no current limit. Files record the values that
differ from the defaults in `output_settings_json`.

Until 27 Nov 2026, Dual-Gate kept the ramp rate of each gate, and Capacitance and
Transport a DAC ramp rate. The first start takes these over (Dual-Gate's first) and
the note says which. It never takes over a stored current limit: those start at
100 nA.

## Magnet

Since 2 Dec 2026, B, the magnet's field, can be an axis of Capacitance and Transport,
and since 9 Dec 2026 of the Dual-Gate Sweep ([FIELD_AXIS.md](FIELD_AXIS.md)). The **Magnet** group sets how far and how fast
those sweeps may take it:

- **|B| at most**: 0 to 15 T, 1 T by default. A sweep with a field beyond ±this,
  or a Capacitance balance point beyond it, is refused before anything moves.
- **ramped at**: 0.001 to 1.05 T/min (the magnet's own limit), 0.5 T/min by default.
  The note next to it gives the rate in mT/s and the time per tesla.

Files record both in `magnet_settings_json`. The Dashboard tab's magnet controls
do not use them; they keep their own settings. A setup saved
before 2 Dec 2026 (version 3) starts at the defaults, and the window says so when it
opens.

## Scanner

Since 6 Dec 2026 the **Scanner** group holds how far the ANC300 scanner's X and Y
move per volt of their offsets: 0.00001 to 100 µm/V each, or none for both (0
shows none). **Y the same as X** uses one factor for both; untick it when they
differ. One axis with a factor and the other without is refused. With a factor,
scanner positions, ranges and steps are in µm in the Dashboard, the Vector and
Scalar Maps and Position DGS; without one they stay in volts. The scanner's
limits, ramp rate and increment stay in volts
([position_motion.md](position_motion.md#microns-and-angles)). A new factor
changes the µm the tabs show, not where their scans go: their boxes keep their
volts. **Calibrate µm per V…** in the Dashboard measures it and opens this window
with it filled in, the X and Y labels marked blue; only **Use these settings**
keeps it.

Files record it in `scanner_calibration_json` (`{}` for none). The setup is
version 5 since then. One saved before (version 4 or older) has no calibration,
so positions stay in volts, and the window says so when it opens.

## Sweep variables

What the tabs sweep is defined here too, once for every tab. A sweep variable is a
named sum of output voltages, for example the lab sample's

```
n0 = 0.7111·CH1 + 1.2889·CH2
p0 = 0.7111·CH1 − 1.2889·CH2
```

Each coefficient has up to 4 decimals, within ±100; 0 leaves an output out. Every
output is a variable of its own as well: CH1, CH2, DAC0 … DAC3. A name cannot be an
output's, B, position X or position Y.

Every sweep tab picks its axes from these and holds others at a value:

| Tab | Axes | Held |
|---|---|---|
| Dual-Gate Sweep, Position DGS | Axis 1 and Axis 2: two variables that together use two outputs, which then drive V1 and V2. In the Dual-Gate Sweep one axis may be B | none; with B as an axis, one variable in B's place, e.g. p0 for n0 |
| Vector Map, Scalar Map | X and Y: position X, position Y, B or a variable | what the gate axes need; also gates during a scanner map |
| Capacitance, Transport | X and Y: variables over the outputs wired to the electrodes | until every wired output is fixed |

The outputs the variables use drive the sweep: Keysight channels or uVoltDAQ DACs,
whichever the variables are defined over. Dual-Gate, Position DGS and the
maps drive at most two, as the gates V1 and V2 (Keysight CH1 is always V1 and CH2
always V2; a DAC takes a free one). Capacitance and Transport drive the outputs
wired to their electrodes. Until 27 Nov 2026 B/V Sweep, the maps and Position DGS
drove only Keysight CH1 and CH2.

The variables a sweep sets, its axes and the held ones, must be independent and
exactly as many as the outputs they use. They need not be orthogonal; n0 and p0
above are not. "Sweep n0" alone does not say where two gates go. "Sweep n0, hold p0
at 0.3" moves both gates so that p0 stays 0.3, and "sweep n0, hold CH2 at 0 V" moves
only CH1. An output that no set variable uses stays where it is. When the axes
change, the tab adds the held variables they need, best first: another variable
over the same outputs, then those outputs. A row can be changed or removed, and
**Hold another variable** adds one. The tab says what is wrong when the set cannot
fix its outputs, and Begin refuses it:

- `n0 uses CH1 and CH2, so one more variable over them must be held at a value.`
- `n0, p0 and CH1 are 3 variables for 2 outputs (CH1 and CH2); set at most 2 of them.`
- `n0 and n0x2 depend on each other, so they do not fix CH1 and CH2. Hold another variable instead.`

The definitions are only here. The Dual-Gate matrix fields show the axis variables'
coefficients, read-only, and its output selectors show the outputs they use.
Changing a variable here changes every tab at once (never during a run). A queue
entry keeps the names it was made with; an entry whose variables now mean something
else, or use other outputs, is refused before the queue starts.

### Before 27 Nov 2026

Each tab had coordinates of its own, and they disagreed:

- Dual-Gate: n0 = a·V1 + b·V2, p0 = c·V1 + d·V2, its matrix.
- B/V Sweep: "Control = a·CH1 + b·CH2" with the perpendicular combination at 0, so
  p0 could not be held at a value, and the control was not n0.
- Vector and Scalar Map: the Dual-Gate matrix applied the wrong way round,
  V1 = a·n0 + b·p0. A map's "n0 = 1, p0 = 0" was n0 = 1.42, p0 = −0.41 by the
  Dual-Gate definition: a map along n0 also moved p0, and the other way round.
- Capacitance and Transport: n0 and p0 with an asymmetry δ, or the electrode
  voltages, with one electrode fixed at V_fixed.

On the first start with them, the Dual-Gate matrix becomes the first variables, with
its names, over the outputs that drove V1 and V2. B/V's "Control = 1·CH1 + 0·CH2"
becomes "sweep CH1, hold CH2 at 0 V"; any other control becomes the setup's first
variable over CH1 and CH2, with what it needs held. The maps' axes V1 and V2 become
CH1 and CH2. In Capacitance and Transport, direct mode becomes the swept
electrodes' outputs and n0/p0 mode the setup's variables of those names; the fixed
electrode becomes a held output, or stays held externally when it is wired to no
output. Their δ form is not carried over: add those variables here if you sweep
them, for example n0 = DAC0 + DAC3 − 2·DAC1 and p0 = DAC0 − DAC3 for δ = 0 with the
top gate on DAC0, the bottom gate on DAC3 and the sample on DAC1.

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

Since 27 Nov 2026 every HDF5 file also has `sweep_variables_json`, the variables'
definitions, and records which of them it swept and held:

| Tab | Swept | Held |
|---|---|---|
| Dual-Gate, Position DGS | `c1_name`, `c2_name` with `coeff_a` … `coeff_d` as before; `c1_definition`, `c2_definition` | none; with B as an axis `hold_name`, `hold_value_V`, `hold_definition` |
| B/V Sweep (until 9 Dec 2026) | `control_variable` (`v_coords` holds its values), `control_variable_definition` | `held_variables_json`, `held_variables_definition` |
| Vector, Scalar Map | `x_param`, `y_param` in the embedded settings | `held` there |
| Capacitance, Transport | `x_name`, `y_name`, `coordinate_mode` "variables"; datasets `x_values` and `y_values` (before: `n0`, `p0`) | `held_variables` |

B/V files no longer have `control_coeff_ch1`/`ch2`; Capacitance and Transport files
no longer have `fixed_electrode` and `delta`. Their run settings include the
definitions, so the Data plotter reopens them without the setup.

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
in `value_storage`, and the sweep variables from the Dual-Gate matrix
([Before 27 Nov 2026](#before-27-nov-2026)); a `measurement_setup.json` saved before
the sweep variables gets them the same way. Each output gets the narrowest window any tab gave it:
Dual-Gate's window for the output driving each gate, and the Max |V| of
Capacitance and Transport for every output they wire to an electrode. Their
dielectric limits become difference limits between the outputs wired to the gate
and to the sample. An output gets the electrode's name as its label where the tabs
agree on it. Outputs that no tab limited start at -1 V to +1 V. The note at the top
of the window lists where each value came from; check them all before you measure.
