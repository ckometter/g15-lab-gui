# The magnetic field as an axis of Capacitance and Transport

Since 2 Dec 2026, one axis of the **Capacitance** or **Transport** tab can be **B**,
the field of the Oxford magnet. At each field value the magnet ramps there, the tab
waits until it holds and then for the **Field settle** time, and only then moves the
gates and measures. This gives a Landau fan (n0 × B), or C or R4 against B at fixed
gates. Every run also records the field, with or without B as an axis.

## Setting up a sweep

- **Ramp the field**, in the tab's **Magnetic field** group: *Yes, as the X axis* or
  *Yes, as the Y axis* makes B that axis. Choosing B, the last entry of the X or Y
  axis list, does the same. *No* gives the axis back the gate axis it had.
- **The other axis** is a sweep variable or an output, as usual
  ([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#sweep-variables)). The tab adds the
  **Hold … at …** rows that fix the remaining outputs. The gates follow the other
  axis and the held values only, so they are the same at every field.
- **Start and end are in tesla**, under Sweep. Type `0.02` or `20 mT`. Fields are
  rounded to 0.1 mT, the resolution the magnet takes. An axis that becomes B starts
  at 0 to 0 T, or at the fields it had last. Its range in volts comes back when it is
  a gate axis again, so a range in volts is never taken as one in tesla.
- **Field settle** (Magnetic field group, usable while the field is ramped): seconds
  to wait after each field ramp, before the gates move. Default 5 s.
- **Ramp the field to 0 T when complete** (also there): after a complete run, and after
  its ramp to 0 V. Off by default. Stop and errors leave the field where it is.
- **Fast axis**:
  - With B as the slow axis, the field steps once per line. This is the usual
    choice: a field ramp takes far longer than a gate ramp.
  - With B as the fast axis, the magnet ramps between every two points.
    **Serpentine** then saves the ramp back to the first field at the end of
    each line.
- **Requirements**: the magnet (`magnet`) must be connected in the Device Manager.
  The Dashboard tab must not be ramping it at that moment. Begin says which one is
  missing.

The preview shows the field's span, the window, the number of field ramps and what
happens at the end. The time estimate includes every ramp between points, at the
setup's rate. Each ramp adds about 2 s plus the field settle. The ramp to the first
field is not in the estimate: where the magnet starts is only known at Begin.

## Field window and ramp rate

Both are in the Measurement setup's **Magnet** group
([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#magnet)):

| Setting | Default | Range |
|---|---|---|
| \|B\| at most | 1 T | 0 to 15 T |
| ramped at | 0.5 T/min | 0.001 to 1.05 T/min, the magnet's own limit |

- **Before anything moves**, every field of the sweep is checked against the
  window, and for Capacitance also the balance point's field. A sweep beyond it is
  refused, and the preview says why.
- **Nothing is clipped.** A field outside the window is never changed into a
  field inside it.
- **Each run keeps the values of its Begin.** A queue entry therefore runs with the
  setup as it is when the entry starts.

## During a run

1. **Before each line** the field ramps to the line's first field. Then Capacitance
   rebalances, if it is set to, and the gates ramp to the line's start.
   - Capacitance's first balance happens at the balance point's field. The field
     ramps there before the gates move to the balance point.
2. **Each field ramp**:
   - sets the setup's rate and the target, then starts the ramp;
   - waits until the magnet no longer sweeps and its field is within 2 mT of the
     target;
   - holds the magnet there, then waits the field settle.

   A field the sweep has already ramped to (within 0.05 mT) is not ramped again.
   A ramp that did not move the field, such as the first one when the magnet is
   already there, has no settle.
3. **Every point records** the field the magnet reports there.
4. **Interrupt** holds the field where it is. **Resume** ramps on to the same field
   and waits the settle again.
5. **Stop** holds the field where it is, and the gates where they are.
6. **Errors** hold the field too and end the run with a message. They are:
   - a magnet that stops short of the field: it no longer sweeps, and is not
     within 2 mT of the target for 3 s;
   - a ramp that takes far longer than the rate allows: 1.5 times the time at the
     rate, plus a minute.

While the run lasts, the other tabs are locked, the Dashboard tab included, so
nothing else ramps the magnet. When the tab is idle, its live readout shows the
field (read every 2 s).

## Files

| Dataset or attribute | Meaning |
|---|---|
| `field` | per point, the field the magnet reported (T). With B as an axis it is read at the point; otherwise at the start of each line. NaN without a magnet. |
| `target_field` | with B as an axis: the requested field of every point (T) |
| `x_coords`, `y_coords`, `x_values`, `y_values` | in T for B (their `units` attribute) |
| `field_axis` | "x", "y" or "" |
| `field_readout` | how `field` was read |
| `field_settle_s`, `field_to_zero`, `field_ramp_rate_T_per_min`, `field_window_T` | with B as an axis: the run's settings |
| `magnet_settings_json` | every file: the setup's window and rate |

- **File names** have the field's range like the other axes, for example
  `..._transport_4pt_B_0-0p02T_DAC0_m4p5-0V_3x2_...h5`.
- **Older files.** Files saved before 2 Dec 2026 have no `field` dataset. The tabs
  and the Data plotter open them with NaN there.

## Code

- [`magnet_field.py`](../magnet_field.py): `FieldRamp`, which takes the magnet to
  each field, holds it on Stop, Interrupt and errors, and checks where it stopped
  (no Qt).
- [`electrode_sweep.py`](../electrode_sweep.py) defines:
  - `FIELD_AXIS` and the plan's `field`, `field_axis` and `field_at`;
  - the field terms of `plan_summary` and `estimate_duration`.
- [`measurement_setup.py`](../measurement_setup.py): `MagnetSettings`, the window and
  the rate (setup file version 4).
- [`measurements/gate_map_gui.py`](../measurements/gate_map_gui.py):
  - `run_plan` ramps the field before each line and point;
  - `field_ramp_for` makes the sweep's `FieldRamp`;
  - the window's checks, preview and files.
- [`measurements/capacitance_gui.py`](../measurements/capacitance_gui.py): `run_sweep`
  ramps to the balance point's field before the first balance.
- Tests: [`tests/test_field_axis.py`](../tests/test_field_axis.py), with the simulated
  magnet:
  - ramps, Stop, Interrupt and a stalled magnet;
  - Transport and Capacitance runs, the window check and the queue.

## Potentially dangerous

- **Only tested with the simulated magnet.** The real magnet has not ramped under
  this code yet. Start with a small window and a slow rate, and watch the first
  ramps on the magnet's own display.
- **Stop and errors leave the field where it is.** After a stop at high field the
  magnet stays there until you ramp it down: in the Dashboard tab, or with a run
  that has **Ramp the field to 0 T when complete**.
- **Other magnet controls do not use this window or rate.** These are the Dashboard
  tab's magnet controls and the B/V Sweep tab, which have their own settings.
- **The ramp never switches a switch heater**: the driver records that this magnet
  has none (`SWITCH_HEATER_FITTED`).
