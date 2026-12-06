# Scanner and stepper motion

The Dashboard's **Scanner safety settings** apply to every ANC300 axis, manual
move, vector/scalar map, and position dual-gate scan. Press **Apply and save safety
settings** to persist changes in `value_storage`. Applying settings does not move
the scanner. Typed values change nothing until applied: meanwhile the button reads
**(not applied yet)** in red, and its tooltip gives the settings ramps still use.
These settings are always in volts, also when scanner positions are in µm (see
[Microns and angles](#microns-and-angles)).

Defaults are 0–60 V, a maximum ramp rate of **0.2 V/s**, and a maximum increment of
**0.01 V**. The settings permit voltage bounds within 0–150 V, rates from
0.001–5 V/s, and increments from 0.001–10 V (`MAX_RAMP_RATE` and `MAX_INCREMENT`
in [`scanner_safety.py`](../scanner_safety.py); until 18 Nov 2026 they were 1 V/s
and 0.05 V, and increments stopped at 1 V until 6 Dec 2026). Choose limits
appropriate to the connected scanner. Position
dual-gate scans also retain their existing 60 V ceiling; their forward/return
rates are capped by the Dashboard rate.

Every ramp, including maps, position scans and their slow X return, moves in equal
steps no larger than the maximum increment and waits step ÷ rate before each one.
Each step also exchanges 4 commands with the ANC300: offset and mode check
(`geta`, `getm`), the write (`seta`) and the readback (`geta`). A small increment
therefore makes long moves much slower than the set rate. While a ramp runs, the
Dashboard stops polling the scanner; the ramp shows each verified step instead.
Until 18 Nov 2026 a step also sent 5 more commands, the Dashboard's once-per-second
poll added 6 between steps, and a step was limited to 0.05 s of travel at the
rate, so at 1 V/s it never exceeded 0.05 V. An arrow click moves by the
**Step size** beside the arrows (default 0.1, in V, or in µm with a calibration);
the increment only sets how that move is divided.

Each step is a single jump of the scanner's output voltage: the rate sets only the
wait before it. A large increment therefore moves the scanner in jumps. With a 10 V
increment and 0.2 V/s, a 20 V move waits 50 s, jumps 10 V, waits 50 s and jumps
again. The limits still apply to every step, and each step is still read back.

A position scan's time per line is mostly these ramps. For example, X positions
2 V apart at 1 V/s take at least 2 s per move, and a 40 V return at 0.2 V/s takes
over 3 minutes. Raise the Dashboard rate and the scan's forward and return rates to
shorten them.

Entering an individual position and pressing Enter, clicking a scanner arrow,
using either XY motion button or the **Move** row starts a background ramp. Every
target is validated before either axis moves. Setscan, Goto relative and the
command line move X first, then Y; the Move row and turned arrows move both
together (see [Microns and angles](#microns-and-angles)).

- **Setscan X, Y** uses absolute targets (V, or µm with a calibration). Command
  example: `setscan 10, 20` ramps X to 10, then Y to 20.
- **Goto relative X, Y** adds deltas to fresh controller readbacks.
  `goto -0.1, 0.2` reduces X by 0.1 and increases Y by 0.2.
- **Stop scanner ramp** stops further increments and holds the reached voltage.
  It does not jump back or return to zero.

Every increment waits before writing and verifies the offset afterward. Errors,
changed controller state, and readback mismatches halt motion without retries.
An offset or mode reading that does not match within 1 mV is read once more after
0.05 s, without writing anything: one stray reading only adds a line to the Device
Manager's application log, and a second mismatch stops motion. The error then gives
both readings, e.g. `Scanner axis 1 readback mismatch: requested 9.0500 V, read back
9.0470 V, then 9.0470 V; ramp stopped.` (Until 18 Nov 2026 a single reading stopped
it and the message gave no values; a position scan stopped that way once in about
170 steps.)
An existing offset outside newly tightened limits can ramp slowly back into the
allowed range. Loading settings or opening the Dashboard never restores saved
voltage targets. Invalid saved safety settings block motion until valid settings
are explicitly applied.

## Microns and angles

Since 6 Dec 2026 the scanner can have a calibration, and the Dashboard moves it in
any direction. The ANC150 stepper stays plain X/Y/Z.

**µm per V.** The Measurement setup's **Scanner** group holds how far X and Y move
per volt of their offsets (**Y the same as X** uses one factor for both; 0 shows
none). With it, every scanner position, target, step and distance in the
Dashboard, the maps and Position DGS is typed and shown in µm, 0 µm being 0 V, and
readbacks show both, e.g. `X: 5.0000 µm (10.000 V)`. Without it they are in volts,
as before. The factor is a straight line: piezo creep and hysteresis are not in
it, and a piezo's µm per V changes with temperature, so calibrate at the
temperature you scan at. The safety settings stay in volts. A new factor changes
the µm the tabs show, not where anything goes: every box keeps its volts and shows
them in the new unit.

**Calibrate µm per V…** (below **Stop scanner ramp**) measures it on a feature of
known length. Move the scanner onto one end and press **Mark A**, onto the other
end and press **Mark B**, and type the length. **It calibrates** X (marks along
X), Y (marks along Y) or **X and Y (one factor)** (marks in any direction). The
window warns when marks for one axis are also apart along the other, and gives no
factor for marks less than 0.01 V apart or one outside 0.00001–100 µm/V. An axis
it does not measure keeps its factor, or takes the same one when it has none yet.
**Use in the Measurement setup…** opens the setup with it filled in; only **Use
these settings** keeps it. Nothing in the window moves the scanner: a mark is the
offsets read back when it is pressed, and is refused while the scanner moves.

**Arrows along** turns the four scanner arrows. At 0° each arrow moves its own
axis by the step size, as before. At another angle, → moves along that angle and
↑ at 90° to it (← and ↓ the opposite ways), and X and Y ramp together along the
line. The angle is saved in `value_storage` (`scanner_arrow_angle`).

**Move** *distance* **towards** *direction* moves any distance in any direction:
0° is +X, 90° is +Y, 180° is −X. With a calibration the direction is the real one
on the sample, also when X and Y have different factors.

A move at an angle ramps X and Y together along the straight line. Each step moves
every axis by its share, at most the increment on either, after waiting for the
larger share ÷ rate, so neither axis moves faster than the rate. Each axis's step
is still checked and read back, every target is validated before anything moves,
and **Stop scanner ramp** holds both where they are on the line. For example, from
(10, 10) V to (13, 11.5) V with a 1 V increment at 0.5 V/s, each of 3 steps waits
2 s and moves X by 1 V and Y by 0.5 V. Scans at an angle (the maps and Position
DGS, [POSITION_DGS.md](POSITION_DGS.md#scans-at-an-angle)) move the same way.

**Vector and Scalar Maps.** Their position axes (`position X`, `position Y`) are
in the scanner's unit, and an **Angle** in the Scan area turns them about the
Start point, from scanner +X towards +Y: the map's X runs along the angle and its
Y at 90° to it; the line below the Angle says so. At 0° only the swept axes move,
X before Y, as before. A turned map moves both outputs together; with one
position axis, its Start point takes the other scanner axis from where it is when
the map begins. Every point's X and Y outputs are checked against the scanner
limits before anything moves, and the first point outside them is named
(`Map blocked: scanner X would be … V at …`). The plots keep the map's own axes, e.g.
`position X along 30° (µm)`. Files of a map over the scanner record
`scan_angle_deg`, `scanner_unit`, `scan_pivot`, `scan_frame`, the Measurement
setup's `scanner_calibration_json`, and every point's scanner outputs in
`scanner_x_V` and `scanner_y_V` (`[y, x]`, in V; at 0° only of the swept axes).
The tabs save the Angle in `value_storage`, with the µm per V their
position boxes were saved in, so a new factor converts them through volts.

## Stepper (ANC150)

Stepper frequency is limited to **100 Hz** and amplitude to **120 V** in the UI
and driver setters. Motion also checks current controller settings, so a higher
frequency or amplitude set from the front panel blocks movement until corrected.
The Dashboard shows such a setting in red, for example `Fx: 102 Hz (max 100)`,
and a refused move says which axis and value, e.g. `X: ANC150 axis 1 is set to
102 Hz, outside the stepping limit of 1 to 100 Hz`. These messages also go to the
Device Manager's application log. If the ANC150 is simulated (not connected in the
Device Manager), the stepper box title says `SIMULATED, nothing moves`.

Stepper X/Y/Z pseudo-coordinates count acknowledged commanded steps relative to
the current session's origin. **Set zero (no motion)** declares the current
location `(0, 0, 0)` without sending motion commands. **Goto X, Y, Z** moves to an
absolute pseudo-coordinate; the relative checkbox instead adds step counts.
An arrow click makes one step. Holding an arrow (longer than 0.5 s) keeps stepping
until released, at about three quarters of the controller's frequency. Moves are
sent as counted bursts: one `stepu`/`stepd <axis> <n>` command per at most 0.25 s
of steps, each after fresh frequency/amplitude readbacks (~25 ms per command), and
the next only once the controller has made them. Releasing the arrow or Stop ends
after the current burst. (One command per single step, as before, managed only ~6
steps/s instead of the set 43-100 Hz.)

These are open-loop step counts, not measured distance: slip and front-panel
movement cannot be detected. Reconnecting starts a new origin. An uncertain
motion write invalidates that axis's coordinate; arrows and relative moves still
work, but set a new zero before an absolute Goto.
The Dashboard blocks device replacement and competing measurements during motion,
and requests motion cancellation before closing.

Safety tests use simulated devices and fake I/O. No physical motion is required:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_position_motion.py
.venv/Scripts/python.exe -m unittest discover -s tests -p test_dashboard_workflow.py
.venv/Scripts/python.exe -m unittest discover -s tests -p test_scanner_angle.py
```
