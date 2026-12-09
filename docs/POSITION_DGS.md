# Position dual-gate scans

Open **Position DGS** in the dashboard's left tab bar. This panel uses the same
gate transformation, sweeps, spectra, IV plots, and reference/background options
as Dual-Gate Sweep. Click **Use current scanner offsets** to read the ANC300
without moving it, then choose X/Y start, size and step. A zero size
holds that scanner axis fixed. Sizes must be exact multiples of their steps;
the endpoints are included. Start, Size and Step are in **µm** when the
Measurement setup has the scanner's µm per V, and in scanner **volts** without
one (see [position_motion.md](position_motion.md#microns-and-angles)). A new
factor converts them through volts, so the scan stays where it was on the
scanner. An **Angle** turns the scan ([below](#scans-at-an-angle)).

**Size / span** is the total distance from the start to the end.
**Step** is the spacing between measured positions. For example, start 9 V,
size 0.2 V and step 0.1 V measures 9.0, 9.1 and 9.2 V: three positions.
The preview below the controls shows both endpoints and the total position count.

The offset button copies fresh controller X/Y offsets into **Start** (in µm with a
calibration, the volts alongside) without
changing Size, Step or any hardware setting. It only reads offsets; it does not
require the controller to be ready for movement. Readable offsets above 60 V
are displayed, but scanning from them remains blocked by the safety check.
Read failures keep your previous Start values and display an error. A SIMULATED
message means these values belong to the simulated ANC300; reconnect the physical
ANC300 through the separate **Device Manager** to read its real offsets.

Set the gate ranges in this panel. The number of camera acquisitions and
sum/average settings come from **Single Spectra**, as in the ordinary DGS.
**Begin position scan** performs a complete DGS at each scanner pixel.
The loop order is **Y line → X pixel → full standalone DGS**: hold one gate
fixed while sweeping the other, repeat for every value of the held gate, and
only then move to the next X pixel. The sweep-mode selector and serpentine
checkbox affect the gates within that pixel; they do not change the scanner
raster. Scanner X/Y voltages are separate from the gate voltages and never enter
the gate transformation. The gates are the outputs the axis variables use, Keysight
or uVoltDAQ, as in Dual-Gate (until 27 Nov 2026 the Keysight only). Both axes are gate
axes: the field B is an axis of the Dual-Gate Sweep only, and where the settings name B,
Position DGS holds the held variable instead, over its range in volts. At the next pixel, the same complete gate
sequence starts again. The status shows the acquiring scanner pixel and gate
point count, while the selected-pixel label identifies the DGS being displayed.
An unexpectedly incomplete DGS stops the scan before another scanner move.
The small Viridis map shows acquisition completion. Clicking a pixel displays
its DGS without moving the scanner; checking **Follow current scan pixel**
resumes following acquisition. **Open saved position scan** also works offline
with simulated devices and restores the file's reference/background spectra.

## Scans at an angle

**Angle** (since 6 Dec 2026) turns the scan about its Start point, from scanner +X
towards +Y: the scan's X runs along the angle and its Y at 90° to it. At 0° the
scan runs along the scanner's X and Y, as before. The scan keeps its own axes:
Start is the first position, and the preview, the position plot, the status and
the file give positions along the scan's axes, e.g. `X along 30° = 1.5 µm`. With a
calibration the turn is made in µm, so the angle is the real one on the sample
also when X and Y have different factors; without one it is made in volts.

Every position's X and Y outputs are computed and checked before anything moves
(the preview gives their ranges), against 0–60 V and the Dashboard's scanner
limits. The first position outside them is named, for example (0.5 µm/V, Start
X 5 µm and Y 10 µm, Angle 90°, Dashboard maximum 21.5 V):

```
Scan blocked: scanner Y would be 22.0000 V at the position X along 90° = 6 µm, Y along 180° = 10 µm (scanner 10.0000 V, 22.0000 V), outside its 0 to 21.5 V limits. Nothing was moved.
```

A turned scan moves X and Y together along straight lines
([position_motion.md](position_motion.md#microns-and-angles)): to the first
position at the return rate, along each line at the forward rate, back along it at
the return rate, then a step to the next line at the forward rate. Neither output
moves faster than the rate. A scan at 0° in µm moves as one in volts.

## Motion and limit

The PSDGS safety constant is **`SCANNER_MAX_VOLTAGE = 60.0` in
[`position_dgs.py`](../position_dgs.py)**. The minimum is 0 V. This is the limit
for the new position scan, independent of the gate voltage ranges and the
existing manual scanner controls. Change this one constant and restart the
application if a different PSDGS limit is required.

Both scanner axes and the complete requested grid are checked before movement.
The worker checks again before starting and validates every ramp target and
readback. An out-of-range request produces an error; it is never silently clipped.
An unavailable readback or a controller outside DC offset mode blocks the scan.
The software does not change the controller mode to force movement.

Each line scans X from low to high. X then ramps back to the line start **before**
Y advances. The last line also returns X to its start; Y stays at the final line.
(A turned scan does the same along its own axes, both outputs together.)
The default forward/Y ramp rate is 0.5 V/s and return rate is 0.2 V/s, in steps
no larger than the Dashboard's maximum increment (see
[position_motion.md](position_motion.md)). Both rates (up to 5 V/s, and never
faster than the Dashboard's maximum ramp rate) and the position settling time
are editable.
The tab remembers these three values for the next start (since 2 Dec 2026;
before, every start began at the defaults), and the Angle (since 6 Dec 2026). It
saves them in `value_storage`,
in a section of its own (`position_dgs`), when a scan starts, when you leave the
tab and when the dashboard closes; the Dual-Gate settings are never saved from
here. A saved value outside its box's range is ignored, and that box starts at
its default. Start, size and step are not remembered: Start is read from the
scanner each time.
The return rate cannot exceed the forward rate. Initial positioning also ramps
from freshly read offsets, rather than assuming the scanner is at zero.

**Interrupt** pauses; **Resume** continues. **Stop scan** stops after the current
operation, keeps acquired data, and does not command a return to the origin.
An acquisition or motion error likewise retains partial data and stops motion.
Device replacement and other measurement/movement tabs are locked during a scan,
including while paused. The device manager remains available for its safe checks.

## Files and filenames

Each PSDGS streams to one recovery HDF5 file in the measurement's dated
`YYYY-MM-DD/autosave` folder of the Measurement setup's data folder (`data/` in the
code folder by default). With the data folder on a network drive, the scan streams into a file on this computer
and the file moves to the data folder when the scan ends, so a network drop cannot stop a scan (if the GUI
closes during a scan, the file stays in the code folder's `data`). **Save Dataset** copies the *entire position
scan*, including incomplete positions, to the chosen filename. It does not save
just the displayed pixel. Data is written one spectrum at a time; the full
position cube is not held in memory.

Ordinary DGS manual saves now propose names such as:

```
DGS_RC_0T_0p2s_1a_1090nm_Vg_m10-10V_101x1_.h5
DGS_RC_0T_0p2s_1a_1090nm_Vmu_m10-10V_VE_m2-2V_101x21_.h5
PSDGS_RC_0T_0p2s_1a_1090nm_Vg_m10-10V_101x1_X9-9p2V_Y32-32p1V_3x2_.h5
PSDGS_RC_0T_0p2s_1a_1090nm_Vg_m10-10V_101x1_X5-6um_Y10-10p5um_3x2_a30deg_.h5
```

`m` means minus, `p` means decimal point. `RC` is the requested default filename
label; raw spectra remain available regardless of the selected display
processing. Gate names and voltage ranges are included only for axes containing
more than one point; both gate point counts remain in the name. PSDGS appends X/Y
bounds (`V`, or `um` with a calibration, along the scan's own axes) and spatial
grid dimensions, and a turned scan its angle (`a30deg`; `am30deg` for −30°).
Exposure, acquisition count, field
and gate axes are captured from the run, so editing the next scan does not rename
previous data using the new scan's settings.

**Filename wavelength** defaults to 1090 nm and is manually editable. It changes
filename metadata only: it never moves the monochromator or replaces the actual
camera wavelength calibration in the file. The save dialog also lets you edit
the complete suggested filename. Ordinary DGS recovery filenames are unchanged.

## HDF5 axes and plotting

| Dataset | Dimensions / meaning |
| --- | --- |
| `spectra` | `[y, x, gate2, gate1, energy]`, sum/average of raw acquisitions |
| `raw_intensities` | `[y, x, gate2, gate1, acquisition, energy]` |
| `measured_mask` | `[y, x, gate2, gate1]`; true only after a point was saved |
| `in_limits_mask` | `[gate2, gate1]`; true for the gate points within the channel limits. The others are skipped at every position and stay NaN (see [GATE_CURRENT_PROTECTION.md](GATE_CURRENT_PROTECTION.md#channel-limits-in-gate-sweeps)) |
| `current_ch1`, `current_ch2`, `measured_volt_ch1`, `measured_volt_ch2`, `measured_b` | `[y, x, gate2, gate1]` |
| `x_voltages`, `y_voltages` | Requested scanner coordinates in volts (a scan at 0° in V) |
| `x_coords`, `y_coords` | Instead of those for a turned or calibrated scan: its own coordinates, in `scanner_unit`; each one's `axis` attribute names it, e.g. `scanner X along 30°` |
| `scanner_x_V`, `scanner_y_V` | `[y, x]`; every position's scanner X and Y output in volts (since 6 Dec 2026, every scan) |
| `position_readback_V` | `[y, x, axis]`; X/Y offsets read before each DGS |
| `c1_coords`, `c2_coords`, `v1_grid`, `v2_grid` | Virtual gates and corresponding physical gate voltages |
| `energy_axis`, `wavelength_axis` | Matching calibrated pixel coordinates, sorted by increasing energy |
| `position_complete` | `[y, x]`; every gate point within the limits acquired at that position |
| `position_signal` | `[y, x]`; mean integrated raw signal across measured gates |

Datasets have labelled HDF5 dimensions and units. Unmeasured floating-point
values are NaN. Metadata includes simulation/physical device modes, acquisition
settings, gate transform, scanner rates, limit, run start, completion/error status,
and available reference/background spectra. Since 6 Dec 2026 it also gives
`scan_angle_deg`, `scanner_unit` (`V` or `µm`), `scan_pivot` (the Start point of a
turned scan, empty at 0°), `scan_frame` (the turn and the calibration in words) and
the Measurement setup's `scanner_calibration_json`. A file from before has none of
them: its positions are volts along the scanner's X and Y, and the Data plotter
reads both kinds. An interrupted/error file is usable;
apply `measured_mask` when analysing it. The pixel selector supports up to
1,000,000 positions (and at most 100001 coordinates per scanner axis).

Example: plot integrated intensity in an energy window versus scanner position,
at a chosen gate point, reading one position at a time:

```python
import h5py
import numpy as np
import matplotlib.pyplot as plt

gate1, gate2 = 0, 0
energy_min, energy_max = 1.10, 1.20  # eV; choose for the recorded spectrum
with h5py.File("my_PSDGS.h5", "r") as f:
    x, y = f["x_voltages"][:], f["y_voltages"][:]
    energy = f["energy_axis"][:]
    band = (energy >= energy_min) & (energy <= energy_max)
    if not band.any():
        raise ValueError("The requested band is outside this spectrum.")
    feature = np.full((len(y), len(x)), np.nan)
    for iy in range(len(y)):
        for ix in range(len(x)):
            if f["measured_mask"][iy, ix, gate2, gate1]:
                spectrum = f["spectra"][iy, ix, gate2, gate1]
                feature[iy, ix] = spectrum[band].sum()

plt.pcolormesh(x, y, feature, shading="nearest", cmap="viridis")
plt.xlabel("Scanner X offset (V)")
plt.ylabel("Scanner Y offset (V)")
plt.colorbar(label="Integrated intensity (counts)")
plt.show()
```

For a turned or calibrated scan, read `x_coords` and `y_coords` instead (the
scan's own axes, in the file's `scanner_unit`), or plot against `scanner_x_V` and
`scanner_y_V` for the scanner's own axes.
