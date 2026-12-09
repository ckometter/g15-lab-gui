# The magnetic field as an axis of Capacitance, Transport and the Dual-Gate Sweep

Since 2 Dec 2026, one axis of the **Capacitance** or **Transport** tab can be **B**,
the field of the Oxford magnet. At each field value the magnet ramps there, the tab
waits until it holds and then for the **Field settle** time, and only then moves the
gates and measures. This gives a Landau fan (n0 × B), or C or R4 against B at fixed
gates. Every run also records the field, with or without B as an axis.

Since 9 Dec 2026 the **Dual-Gate Sweep** can do the same, and it replaced the B/V
Sweep tab ([below](#the-dual-gate-sweep)).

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

## The Dual-Gate Sweep

A B/V sweep is a Dual-Gate Sweep with B as one axis: spectra against B and one gate
variable, the others held. The B/V Sweep tab was removed on 9 Dec 2026. Everything
above holds for the Dual-Gate Sweep, with these differences:

- **Choosing B**: in the tab's **Magnetic field** group, *Ramp the field* *Yes, as
  axis 1* or *Yes, as axis 2*. Choosing B in an axis list does the same.
- **The held variable** (*Hold … at …*, same group): the gate matrix needs two rows.
  With B as an axis, the held variable at its value takes B's row, so V1 and V2 are
  the same at every field. The tab first offers the setup's usual partner, for example
  CH2 for CH1 or p0 for n0. Begin needs one.
- **Sweep Mode**: choosing B sets the mode that keeps B in the outer loop (*Hold C2,
  sweep C1* for B as axis 2), so the field steps once per line. The other mode ramps the
  field at every point, and the preview says so.
- **Faraday compensation** (same group, B/V Sweep's settings carried over): after each
  field ramp, rotators 1 and 2 turn by *rotation* × the change of B since Begin
  (deg/T). Their angles at Begin count as right for the field at Begin. The angles are
  wrapped to ±180°.
- **The end of a complete run**: *Ramp gates to 0 V when complete* ramps the gates and
  leaves the outputs on. Then *Ramp the field to 0 T when complete* follows, if it is on.
- **Readouts**: with B as an axis, the axis's readout line shows the held variable
  (from V1 and V2); the field is on the **B** line.
- **Position DGS** keeps two gate axes. When its settings say B (taken from the
  Dual-Gate Sweep), it holds the held variable instead.
- **Files** have, besides the table below: `c1_name` or `c2_name` "B", `field_axis`
  ("c1", "c2" or ""), `c1_unit` and `c2_unit` ("V" or "T"), and `hold_name`,
  `hold_value_V`, `hold_definition`. `v1_grid` and `v2_grid` are the gate voltages,
  with the held value in B's row. Files are named like
  `DGS_RC_0T_0p01s_1a_1090nm_CH1_0-0p01V_B_0-0p02T_2x3_.h5`.

### Compared with the B/V Sweep tab

| | B/V Sweep (until 9 Dec 2026) | Dual-Gate Sweep with B |
|---|---|---|
| Ramp rate | the Dashboard tab's | the Measurement setup's Magnet group (0.5 T/min by default) |
| Field window | none | the setup's (±1 T by default); a sweep beyond it is refused |
| After a complete run | *End ramp to ground*: gates to 0 V, outputs off; *End ramp to zero field* | gates to 0 V, outputs on; field to 0 T only if set (off by default) |
| Stop | gates held; field to 0 T if *End ramp to zero field* was on | gates and field held |
| Faraday angles | taken as right for 0 T | right for the field at Begin; wrapped to ±180° |
| Queue | `bv_sweep` entries | `dual_gate` entries; a `bv_sweep` entry of an older queue file is refused with a note |
| Files | `v_coords` (swept variable), `b_coords` | `c1_coords`, `c2_coords`, in V or T |

The Data plotter opens B/V Sweep files in its Dual-Gate Sweep view: the swept variable
on axis 1, B (T) on axis 2.

## Files

| Dataset or attribute | Meaning |
|---|---|
| `field` | per point, the field the magnet reported (T). With B as an axis it is read at the point; otherwise at the start of each line. NaN without a magnet. The Dual-Gate Sweep: `measured_b`. |
| `target_field` | with B as an axis: the requested field of every point (T) |
| `x_coords`, `y_coords`, `x_values`, `y_values` | in T for B (their `units` attribute) |
| `field_axis` | "x", "y" or "" (the Dual-Gate Sweep: "c1", "c2" or "") |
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
- The Dual-Gate Sweep:
  - [`gate_sweep_plan.py`](../gate_sweep_plan.py): `plan_sweep` puts the held variable in
    B's row and gives the plan's `field`, `field_axis`, `fields()` and `field_ramps()`;
  - [`measurements/Dual_gate_sweep_gui.py`](../measurements/Dual_gate_sweep_gui.py): the
    Magnetic field group, `SweepWorker.field_ramp_for`, `WorkerRunControl` (Interrupt and
    Stop for `FieldRamp`) and Faraday compensation;
  - [`measurements/dgs_queue.py`](../measurements/dgs_queue.py): the field settings of a
    queue entry (`FIELD_SETTINGS`).
- Tests, with the simulated magnet:
  - [`tests/test_field_axis.py`](../tests/test_field_axis.py): ramps, Stop, Interrupt and a
    stalled magnet; Transport and Capacitance runs, the window check and the queue;
  - [`tests/test_dgs_field_axis.py`](../tests/test_dgs_field_axis.py): the Dual-Gate
    Sweep's plan, runs, Interrupt, Resume and Stop, Faraday compensation, Position DGS
    and the queue.

## Potentially dangerous

- **Only tested with the simulated magnet.** The real magnet has not ramped under
  this code yet. Start with a small window and a slow rate, and watch the first
  ramps on the magnet's own display.
- **Stop and errors leave the field where it is.** After a stop at high field the
  magnet stays there until you ramp it down: in the Dashboard tab, or with a run
  that has **Ramp the field to 0 T when complete**.
- **Other magnet controls do not use this window or rate.** The Dashboard tab's magnet
  controls have their own settings.
- **The ramp never switches a switch heater**: the driver records that this magnet
  has none (`SWITCH_HEATER_FITTED`).
