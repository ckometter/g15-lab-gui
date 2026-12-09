# Gate protection and current compliance

The central settings are in `gate_safety.py`:

```python
GATE_CURRENT_COMPLIANCE_A = 100e-9
GATE_MIN_CURRENT_COMPLIANCE_A = 1e-9
GATE_MAX_CURRENT_COMPLIANCE_A = 3.0
GATE_MAX_ABS_VOLTAGE_V = 210
GATE_MAX_RAMP_STEP_V = 0.05
DEFAULT_GATE_RAMP_RATE_V_PER_S = 0.1
```

The default is 100 nA per channel. The current limits of Keysight CH1 and CH2 are
set in the Measurement setup ([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#ramp-rates-and-current-limits)),
which marks a limit above 100 nA in amber: it protects a gate less, so use it only
for something that needs the current. A Dual-Gate window running on its own,
without a setup, keeps its **Current limit** fields. Type `10 nA`, `10n` or `1e-8`
there; text a field cannot read is never applied, and the field keeps it as typed
rather than dropping characters, which would make `1 nA` read as 1 A. The accepted
range is 1 nA through 3 A; the instrument must confirm the setting for its
operating range. See the [Keysight compliance guide](https://www.keysight.com/us/en/assets/9018-01860/user-manuals/9018-01860.pdf)
and [B2902B specifications](https://www.keysight.com/zz/en/product/B2902B/precision-smu-2ch-100fa-resolution-210v-3a-dc-10-5a-pulse.html).

Each channel sets and verifies its limit before every ramp and output enable, in
every tab and the Gates panel, also after the Keysight reconnects. The dashboard
shows the limits in the setup window once each time the program starts, and again
after the Keysight connects; until they are confirmed, its outputs only move toward
0 V. A limit the instrument does not confirm stops the operation. The values stored
in `value_storage` (`dual_gate.v1_compliance`, `v2_compliance`) or in measurement
files are never applied. Files record the limits (`output_settings_json`; Dual-Gate
also those it confirmed, `current_compliance_chN_A`).

> **29–30 Nov 2026: CH2 ran at 5 mA.** The first version with limits in the setup
> took over the stored values of the Dual-Gate tab, which the program had never
> applied (each start began at 100 nA). The stored 5 mA of CH2 became its limit,
> from the first start on 29 Nov until the limits were set to 10 nA on 30 Nov,
> 15:37. Files saved then say `"smu:2": 0.005` in `output_settings_json`. The setup
> no longer takes over a stored current limit (`tests/test_output_settings.py`).

The voltage range and ramp bounds remain configured in code. Both gate channels use the SMU range of -210 through +210 V **after**
any coordinate calculation. A complete sweep is checked before motion starts;
the driver also checks every requested voltage and its initial source readback.
A rejected sweep is not silently clipped. Every output also has the lowest and
highest voltage of the Measurement setup, for every tab (see
[Channel limits in gate sweeps](#channel-limits-in-gate-sweeps) and
[MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md)).

Source current compliance is verified at connection, before gate ramps and before
enabling outputs. If the limit cannot be verified, the operation stops. Display
refresh, reloading a tab's settings and saved-data plotting never set compliance,
and the setup cannot change during an acquisition. Voltage compliance in current
source mode follows the channel limits. DGS exports record the per-channel current
limits confirmed for the measurement.

What the gate tabs sweep, their coordinates, is defined once for every tab: the
**sweep variables** of the Measurement setup
([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#sweep-variables)), such as
n0 = 0.7111·CH1 + 1.2889·CH2. Dual Gate's two axes are variables (or outputs);
its matrix fields show their coefficients, read-only, and V1/V2 are driven by the
outputs they use. Its value_storage keeps only the axes' names (`dual_gate.c1_name`,
`c2_name`). Two axes that depend on each other, or that do not use exactly two
outputs, block the sweep with the reason; the application does not substitute a
different calibration. Until 27 Nov 2026 Dual Gate stored its own matrix
(`coeff_a` … `coeff_d`), B/V its own control weights and the maps applied the
shared matrix the wrong way round.

All direct `channel.volt(...)` and `channel.set_r.volt(...)` writes share one
ramp. It queries the actual source setpoint, checks protection, advances in
steps no larger than 0.05 V using the positive configured rate, and verifies
the final setpoint. Invalid rates/steps cannot fall back to an immediate jump.
Simulations use the same intermediate values without real-time ramp delays.
At each measurement point: ramp channel 1, ramp channel 2, wait the full GUI
settling time, then acquire. Stop or a failed ramp prevents acquisition;
resuming a paused DGS repeats the point's ramps and settling before acquiring.
Stop holds the last gate voltages; B/V ground-on-completion remains a ramp
applied only after successful completion. Dual Gate's **Ramp gates to 0 V when
complete** (off by default, saved as `dual_gate.ramp_to_zero`) likewise runs only
after a complete sweep: both channels move together along a straight line to
0 V in alternating steps of at most 0.05 V at their ramp rates, so the
gate-to-gate voltage never rises on the way. Ramping one channel first could:
(5 V, 5 V) passes (0 V, 5 V). Outputs stay on. The GUI stays locked until 0 V
is reached; Stop holds the voltages reached and Interrupt repeats the step after
Resume. If the end ramp fails, the error states that the sweep data is complete.
Position DGS hides this option and keeps the gates after every pixel.

Enabling a previously disabled voltage output first ramps the dormant setpoint
to zero, enables the output, and ramps back to its original requested voltage.
The [Gates panel](GATES_PANEL.md) switches outputs in a background thread, so the
GUI can respond. OFF remains immediate.
Changing source mode while an output is enabled is blocked. Gate measurements
require actual voltage-source mode. Manual current-source controls retain a
100 nA source-current bound and <=210 V voltage compliance, but current mode
cannot guarantee a voltage slew rate: sample impedance determines voltage.
Voltage compliance is read-only in the GUI too; code can configure it through
the driver, within the voltage cap.

## Potentially dangerous

- An application already running still has its old code. Relaunch when existing
  measurements have finished; this edit does not modify another running process.
- +210 V on one gate and -210 V on the other gives a 420 V gate-to-gate difference.
  These limits are not a sample-specific safe operating envelope.
- Software ramps are finite voltage increments, not hardware waveform slew
  guarantees. Current compliance cannot guarantee protection against all
  charging transients or dielectric breakdown.
- Front-panel changes and other control programs remain outside this GUI's
  control. The driver checks protection before its next ramp/output operation.
- Every gate tab solves the same equations for its targets
  (`sweep_variables.solve`): its swept and held variables, which must be
  independent and as many as the outputs they use. Dual Gate inverts its axes'
  matrix (a·d − b·c ≠ 0); B/V sweeps one variable with others held,
  for example n0 with p0 held at 0.3; the maps do the same for their gate axes. A
  set that does not fix its outputs, or any physical target outside the instrument
  range, blocks acquisition. A spectrum is acquired at each variable/field pair,
  and exports record the variables' definitions, the held values and the physical
  target grids. Until 27 Nov 2026 B/V swept `C = a*CH1 + b*CH2` with the other
  combination at zero (`CH1 = a*C/(a*a+b*b)`, `CH2 = b*C/(a*a+b*b)`).
- No physical instrument was used for validation. Recheck instrument readbacks
  after relaunch before using a sample.

## Channel limits in gate sweeps

Every output has a lowest and a highest voltage, and pairs of outputs may have a
difference limit, all set in the **Measurement setup** for every tab at once
([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md)). Until 26 Nov 2026 Dual Gate Sweep
had its own window per gate (**ch1/ch2 allowed from … to …**, saved as
`dual_gate.v1_min` … `v2_max`), and Position DGS a separate copy of it. A gate
gets the limits of the output driving it: Keysight CH1 or CH2, or a uVoltDAQ
DAC, within the instrument's range (±210 V, ±10 V): the outputs the axis
variables use. The tab shows them below the matrix, read-only, with a
**Measurement setup…** button.

- A sweep measures only the grid points where both gates stay within their
  limits, including a difference limit between their outputs and one with an
  output the sweep does not drive (at its voltage when Begin is pressed). In
  each row the fast axis runs from the first allowed point to the last, and rows
  without one are skipped, so with a matrix the measured region need not be a
  rectangle. Between two measured points V1 ramps and then V2, so each channel
  only passes between two allowed values of its own window. With a difference
  limit between the gates the sweep picks the order, or small steps, that keep it
  on the way too. (Until 26 Nov 2026 a single point outside a window disabled the
  whole sweep.) The logic is in [`gate_sweep_plan.py`](../gate_sweep_plan.py) and
  `channel_limits.plan_moves`.
- Below the matrix the tab shows the voltage range each channel covers over the
  measured points, for example `ch1: -3.300 to +3.600 V`. When points are
  skipped, the line turns amber and ends with, for example,
  `13 of 25 points within the limits; 12 skipped`; the application log repeats
  it when the sweep starts. Only when no point is within the limits does the
  line read `Sweep disabled: No point of this sweep is within the channel limits
  (channel 1 -1 to +1 V, channel 2 -1 to +1 V). ...`, and **Begin** is disabled.
- The sweep is checked again before it starts and at every point before its
  ramp; a point beyond a limit stops the sweep. Points are never clipped. The
  Keysight and uVoltDAQ drivers check every voltage step as well.
- In the saved file, skipped points are NaN in every per-point array.
  `in_limits_mask` (`[c2, c1]`) is true for the points within the limits and
  `measured_mask` for those measured, so a sweep that ended early can be told
  apart from one that skipped points. A point that was not reached is NaN too
  (until 26 Nov 2026 it was 0). `v1_grid` and `v2_grid` keep the voltages every
  grid point would need, the skipped ones included.
- A move by hand beyond the limits (Gates panel) is refused, and so is switching
  an output on whose programmed setpoint is beyond them. Ramping toward 0 V,
  including the optional end ramp, stays inside the limits.
- The limits cannot change during a sweep. Files record the windows of the two
  gates' outputs as `gate_limit_ch1_min_V`, `gate_limit_ch1_max_V` and the same
  for ch2, and all limits as `channel_limits_json`.
- Position DGS uses the same limits for every pixel.
- In current-source mode the Keysight's voltage compliance is lowered to keep the
  output within its window and its difference limits.

## uVoltDAQ gate outputs

V1 is driven by Keysight CH1 or one uVoltDAQ DAC output (DAC0 to DAC3); V2 by
Keysight CH2 or another DAC output. Since 27 Nov 2026 the outputs follow the sweep
variables (Measurement setup): the outputs the axis variables use drive the gates,
in Dual Gate, Position DGS, B/V Sweep and both maps, and each channel box's
**Output** shows which one. Choosing variables never writes to an instrument: wire
the gate to its output first. Until then Dual Gate had an **Output** selector of
its own and B/V Sweep, the maps and Position DGS drove only the Keysight. Every
output ramps at its rate in the Measurement setup.

The uVoltDAQ is a lower-noise voltage source with no current readback, current
compliance or output switch. For a gate on a DAC output:

- Output switch, source mode and current limit do not apply and are shown as
  such; the setpoint is limited to +/-10 V.
- The complete sweep is checked against +/-10 V before any output changes, in
  addition to the +/-210 V gate limit.
- Ramps use the DAC driver's protected ramp (steps of at most 0.05 V at that
  gate's ramp rate, final setpoint confirmed). Stop, pause/resume and the
  optional end ramp to 0 V behave as for the Keysight.
- Currents are saved as NaN and the current maps say "no current readback".
  `measured_volt_chN` holds the DAC setpoint readback, not a measured voltage.
  Files record `gate_output_chN`, its label and notes; the current limit is NaN.
- Only a Keysight channel that drives a gate is checked and gets its compliance
  confirmed; an unused Keysight channel is left untouched.

Position DGS drives the same outputs as Dual Gate; B/V Sweep and the maps drive the
outputs of their swept and held variables, at most two, in the same way.

### Initializing the uVoltDAQ after power-on

After the uVoltDAQ is powered on, its outputs are tri-state until it receives
`INITIALIZE`, which switches them to normal mode and sets all four to 0 V at
once, without a ramp. Connecting never sends it, so a DAC that is already in
use keeps its voltages. Use **Initialize** in the uVoltDAQ row of the Device
Manager once the DAC is connected:

- It is refused while a measurement runs. Dashboard polling pauses while it
  works, as for **Connect / Retry**.
- It reads the four setpoints and asks first. If any output is not at 0 V, it
  offers **Ramp to 0 V first, then initialize**: the outputs ramp to 0 V
  together, along a straight line in steps of at most 0.05 V at 1 V/s
  (`INITIALIZE_RAMP_RATE_V_PER_S` in `drivers/qpg_uvoltdaq.py`), so the voltage
  between outputs only shrinks. 10 V takes about 10 s however many outputs move:
  each step only sets the outputs, and their setpoints are read before and after
  the ramp. (Until 17 Nov 2026 it used each output's ramp rate, 0.1 V/s by
  default, and read every output back at each step: 10 V took 100 s or more.)
  **Initialize now** drops them to 0 V at once.
- A one-line reply and no reply are both accepted (the reply is not documented).
  Afterwards every output must read 0 V; otherwise the row turns red and names
  the output and voltage. The result is in the Application log and the device
  details.
- The GUI cannot tell whether the DAC is in tri-state, so initialize it whenever
  it has been powered off. A simulated DAC simply sets its outputs to 0 V.

## Queued Dual-Gate runs

The measurement queue ([MEASUREMENT_QUEUE.md](MEASUREMENT_QUEUE.md)) starts each
run through Begin, so every run gets the checks above:

- the whole sweep against ±210 V, the DAC range and the channel limits;
- voltage-source mode;
- current limits confirmed on the instrument.

Every entry is checked before the first run. The queue never changes outputs,
channel limits, current limits, source modes or ramp rates, and it sends no
instrument command of its own.

- **Between runs**, the next Begin ramps the gates from where the last run left
  them: V1, then V2, in steps of at most 0.05 V.
- **After the last complete sweep**, the gates ramp to 0 V together if the
  queue's **Ramp gates to 0 V after the last entry** (on by default) or the
  entry's own box is on.
- **On an error**, the queue stops and holds the gates.

## Gate currents in the Vector and Scalar Maps

Since 8 Dec 2026 the Vector and Scalar Maps show the gate currents, as the Dual-Gate
sweep does. Next to the map's own page (**Optical signal** or **Power**), the
**IV channel 1** and **IV channel 2** pages show the current of the gates V1 and V2 at
each measured point. Each page has:

- a map over the scan's X and Y, with a crosshair;
- the current against Y at the crosshair's X (top right);
- the current against X at its Y (bottom left).

Click the map to move the crosshair, or drag its lines. **View Control**'s
**Autoscale Now** acts on the page shown. Its squares sit where the plots are: top
left for the map, top right and bottom left for the slices. The Data plotter shows
the same pages for a saved map.

At every point the map reads each gate's output. The file saves the readings in
`current_ch1`, `current_ch2`, `measured_v1` and `measured_v2` (`[y, x]`):

| Gate output | Current | Voltage |
|---|---|---|
| Keysight channel, output on | measured | measured |
| Keysight channel, output off | 0 A, as the Dual-Gate sweep records it | 0 V |
| uVoltDAQ DAC | NaN: it has no current readback | the DAC's setpoint |
| none: no Keysight, and the gate drives nothing | NaN | 0 V |
| a reading that fails | NaN; the Application log names the gate and the error | 0 V |

Until 8 Dec 2026 the last two cases were recorded as 0 A, which looked like a
measured zero. If no measured point of a page has a current, its title says "no
current readback" and its tab reads **IV channel N (no current)**. The pages leave
out the points not measured yet. The file holds 0 for those points, as for every map
quantity, and `measured_mask` tells them apart.

The same change fixed two drawing errors. An axis scanned from high to low (Start
above End) was drawn mirrored in both maps, including the Vector Map's wavelength
slices. The Scalar Map also drew its power map with X and Y swapped. The saved data
was right in both cases. In the Vector Map's View Control, the squares for the plots
other than the map also sat in the wrong places: the top-right square autoscaled the
bottom-left plot.
