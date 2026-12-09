# Measurement queue

The measurement queue runs measurements one after another, for example
overnight with different ranges. Since 26 Nov 2026 any measurement tab can be
queued: Single Spectra (Acquire), Dual-Gate Sweep, Vector Map, Scalar
Map, Position DGS, Capacitance and Transport, also mixed in one queue. A B/V Sweep
entry (that tab until 9 Dec 2026) no longer runs: make it a Dual-Gate entry with B
as an axis. Every run
goes through its tab's own Begin. So it gets the same checks, current limits,
protected ramps, autosave, filenames and metadata as when you press Begin. Each
run gets its own files, and a record lists what ran.

## Building a queue

- Set up a measurement on its tab as usual, then press **+ Add to queue** next
  to **Begin** (Single Spectra: next to **Acquire**). **Add current tab** in the
  panel does the same for the open tab.
  - The **Measurement queue** panel opens below the tabs, and the
    **Measurement queue** button in the status bar shows or hides it.
  - The panel can be dragged out as its own window.
- Each entry is one line: its tab, and its ranges and point counts with what
  else distinguishes it (for a Dual-Gate entry the matrix, the variable order,
  exposure, settling time and the end ramp; held variables, for example
  `hold p0 at 0.3 V`).
- **Time** is the estimate. For Dual-Gate and Position DGS it is the model of
  Expected End ([SWEEP_TIMING.md](SWEEP_TIMING.md)), starting where the previous
  run of the tab leaves the gates; for Capacitance and Transport their tab's own
  estimate; for Single Spectra exposure × acquisitions. The maps
  give none, so the queue's total is then left out.
- An entry Begin would refuse is not added; the message gives Begin's reason.
- To edit an entry:
  - **Show on tab** opens the entry's tab and puts its settings in the fields,
    without any instrument command. Edit them there, then press **Replace with tab**.
  - **Up**, **Down** and **Remove** reorder or delete entries.
  - **Note** is free text. It is saved in the files and the record.
- **Save…** writes the queue as a JSON file (default folder `queues/` in the
  Measurement setup's data folder).
  **Open…** reads a queue or a record. Every opened entry is checked, and one
  that needs a change says why under **State**.
- While the queue runs, the list cannot be changed.

### What an entry holds

An entry holds what to measure and how to acquire. How the instruments are wired
and protected stays as set, for every entry of the queue:

| Tab | In the entry | Stays as set |
|---|---|---|
| Dual-Gate Sweep | the axes' sweep variables (names), with the matrix a–d and V1/V2 outputs they had when the entry was made; C1/C2 start, end and points (B's in tesla); with B as an axis (since 9 Dec 2026) the held variable and its value, the field settle, **Ramp the field to 0 T when complete**, Faraday compensation and rotation (an entry made before has none and runs as before); variable order, serpentine; **Ramp gates to 0 V when complete**; exposure, settling time; filename wavelength | the sweep variables' definitions (Measurement setup); the magnet's field window and ramp rate ([FIELD_AXIS.md](FIELD_AXIS.md)); current limits, source modes, **Output on**; ramp rates; Single Spectra settings: frames per point, grating, centre wavelength, background and reference |
| Position DGS | the Dual-Gate entry, plus the scanner raster: X/Y start, size and step, the Angle, forward and return rates, position settling. The entry's start is the scan origin: the scanner ramps there from where it is. Start, size and step keep the scanner's µm per V they were typed with (`scanner_calibration`, `{}` for volts), so a new factor in the Measurement setup leaves the scan where it was on the scanner. An entry made before 6 Dec 2026 is at 0° in volts | as Dual-Gate |
| Vector Map, Scalar Map | X and Y parameter; start, end and points of each; the Angle; the held variables and their values. Position values keep their µm per V as Position DGS's do | the sweep variables' definitions, exposure and settling (shared settings), scanner and magnet settings |
| Capacitance, Transport | the tab's settings as its Save records them: X and Y axes (B included), ranges and points, the held variables, the voltage of an electrode held externally, settling, the field settle, **Ramp to 0 V when complete**, **Ramp the field to 0 T when complete**, the lock-in and AWG settings, comment. An entry made before B could be an axis (2 Dec 2026) has no field settings and runs as before | the electrode wiring (Electrodes and limits), the sweep variables' definitions, the magnet's field window and ramp rate ([FIELD_AXIS.md](FIELD_AXIS.md)) |
| Single Spectra | exposure, acquisitions, accumulation: one **Acquire** of the signal | grating, centre wavelength, background and reference. After the run the tab's own exposure and acquisitions come back, so the sweeps after it keep their frames per point |

For every tab the channel limits are the Measurement setup's
([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md)). The queue never changes the
right-hand column, and it checks every entry against it. Ramp rates and frames
per point are therefore the same for every run of a queue. An entry made with
other gate outputs (Dual-Gate, Position DGS) or other electrode wiring
(Capacitance, Transport) is refused, because the wiring cannot change overnight;
so is a Dual-Gate entry whose axis variables now have another matrix or outputs
in the Measurement setup ([MEASUREMENT_SETUP.md](MEASUREMENT_SETUP.md#sweep-variables)).
Every entry uses the variables' definitions of the setup in use when it runs.

## Running

Press **Run queue**:

1. It is refused while another measurement or movement is active.
2. Every entry not yet done is checked with its tab's own Begin checks, without
   any instrument command:
   - Dual-Gate and Position DGS: the axis variables, which must still give the
     entry's matrix and outputs; the sweep, through `validate_dgs_parameters`: a
     singular matrix, and at least one point within the channel limits (±210 V,
     the uVoltDAQ's ±10 V, the channel limits of the Measurement setup). As with
     Begin, points beyond those limits are skipped, and the queue's time
     estimate leaves them out too. Voltage-source mode, a connected uVoltDAQ for
     DAC gates and the V1/V2 outputs the entry was made with. With B as an axis, the
     held variable, every field within the setup's window and a connected magnet
     that the Dashboard tab is not ramping. Position DGS also
     its raster: every position's X and Y outputs within the scanner limit (after
     the Angle), the number of positions, the return rate;
   - the maps: the swept and held variables, which must fix their
     outputs (at most two, Keysight or uVoltDAQ, with a connected uVoltDAQ for DAC
     gates); every gate target within the channel limits (refused, not skipped,
     as on the tab), the scanner targets of the maps: every point's X and Y
     outputs after the Angle. A turned map with one position axis takes the other
     scanner axis's start from where it is when the run begins, so its own Begin
     checks those points;
   - Capacitance and Transport: the tab's own preview checks (every electrode
     target, the lock-ins and the AWG) with the tab's wiring; with B as an axis,
     every field within the magnet's window, and a connected magnet;
   - for every tab: that the limits of the instruments it drives are confirmed,
     and that every value fits its field exactly. A spin box would silently turn
     a 20 s exposure into 10 s, or 0.00125 V into 0.0013 V.

   If any entry fails, nothing starts or moves, and a message lists the problems.
3. A confirmation gives the entries, the estimated time and the expected end.
4. For each entry, the queue opens its tab, puts its settings in the tab's
   fields and saves them as an edit would. Then it calls the method Begin calls
   (`begin_sweep()`; Single Spectra: `start_acquisition("single")`).
   - Begin then confirms the current limits again, which only the instrument
     can do. If that fails, the queue stops there.
   - The run's messages (blocked, finished, error) go to the status line and the
     Application log instead of dialogs. Nothing waits for a click.
5. After each run the queue waits until the run's thread has ended. Then it
   starts the next entry.

While it runs:

- The dashboard treats the queue as an active measurement, also between runs.
  These stay locked:
  - the other tabs (the queue itself opens each entry's tab between runs);
  - the Device Manager's Connect and Initialize, and the Measurement setup;
  - gate outputs and current limits;
  - the inputs of every tab in the queue.
- **Interrupt** and **Resume** on the tab pause and resume the run as usual; the
  queue waits.
- **Stop after this run**: the run finishes, including its end ramp, then the
  queue stops.
- **Stop now**, or the tab's own Reset / Stop, stops the run as that does: its
  data is autosaved with `_interrupted` and the gates are held. The queue stops.
- **State** shows each entry's progress (`running 37 %`, `done · <file>`,
  `failed: <reason>`), and the status line shows the queue's expected end.
- **Run queue** after a stop or an error runs the entries not yet done.

### Gates between runs and at the end

- **Between runs.** The queue sends no instrument command of its own. The gates
  stay where the previous run left them: at its last point, or at 0 V if its end
  ramp is ticked. The next run's Begin ramps them to its first point with the
  usual protected ramp: V1 first, then V2 (unless a difference limit needs
  another order), in steps of at most 0.05 V at the set rates. Outputs that the
  next run does not drive, such as the DACs of a Capacitance entry before a
  Dual-Gate entry on the Keysight, stay where they are.
  - This is the same as pressing Begin twice by hand, and each gate stays inside
    its window.
  - Because V1 moves before V2, the voltage between the gates on this move can
    exceed both runs'.
  - Tick the end ramp on the entries if the gates should meet at 0 V between runs.
- **After the last entry.** With **Ramp gates to 0 V after the last entry** (on by
  default), the last entry's complete run ends with its tab's own end ramp:
  **Ramp gates to 0 V when complete** (Dual-Gate, Position DGS), **Ramp to 0 V when
  complete** (Capacitance, Transport). The maps and Single Spectra have none, and
  the confirmation says so when one of them is last.
  - The record notes when the queue added this ramp.
  - Afterwards the tab keeps the last entry's settings, including the ticked box.
- **After an error or a stop.** The gates are held where they are, the rule in
  every tab. Later entries do not run. The record and the panel give the
  voltages last commanded.

### Errors

An error in a run stops the queue:

- that run's data is autosaved with `_interrupted`;
- the gates are held where they are;
- the remaining entries are marked **not run**;
- a message says what failed.

The queue does not go on with the next entry. An error can be a failed ramp or
lost communication, and the next entry would then move the gates unattended
right after it.

## Files and the record

- **Autosave.** Each run autosaves as its tab does, in `<date>/autosave/` of the
  data folder, for example `<date>_autosave_gate_sweep_HHMMSS.h5`, with
  `_interrupted` after a stop or error (Position DGS: its recovery file). A
  Dual-Gate run that ends in the same second as an earlier one gets `_2` instead
  of overwriting it.
- **Named copy.** Each run is also saved under the name its tab's Save proposes,
  in `<date>/`, for example
  `2026_11_25_DGS_RC_0T_0p1s_2a_1090nm_Vc1_m0p5-0p5V_Vc2_m1-1V_21x41_221930.h5`
  (Dual-Gate and Position DGS plus the start time),
  `<date>_vector_map_HHMMSS.h5`, `<date>_scalar_map_HHMMSS.h5`, the Capacitance
  and Transport names, and `<date>_spectra_HHMMSS.h5`; HHMMSS is the run's start.
  - A run that did not complete gets `_interrupted`.
  - The names describe the files, but this doubles the disk space per run.
  - `<date>` is each run's start date, so runs started after midnight go to the
    next day's folder.
- **File attributes.** The files of a queued run, of every tab, record (Single
  Spectra's JSON files in `metadata.queue`, its CSV and TXT files in a `# Queue:`
  line):
  - `queue_record`, the record's path;
  - `queue_entry` and `queue_entries`, for example 2 and 5;
  - `queue_note`;
  - `queue_started_at`, the queue's start.
- **The record** is `data/<date>/queue/<date>_queue_HHMMSS.json`, dated by the
  queue's start. It is rewritten after every change and holds:
  - the options;
  - for each tab in the queue, the settings its entries were checked against:
    the channel limits and the sample name, and for Dual-Gate its outputs, ramp
    rates, current limits, source modes and frames per point; device modes;
  - for each entry, its settings and note, and its `result`: status, start and
    end, message, `file` (the autosave), `copy`, and for Dual-Gate the timing
    summary and `gates_after_V`.
- **Reopening.** A record opens again as a queue; the results are not loaded.
- **Write failures.** If the record cannot be written, for example because
  another program holds it open, the Application log says so. It is written
  again at the next change, and the runs go on.
- **Application log.** It gets a line when the queue starts, when each entry
  starts and ends, and when the queue ends.

```python
import json
record = json.load(open("data/2026-11-25/queue/2026_11_25_queue_221500.json"))
for entry in record["entries"]:
    result, settings = entry["result"], entry["settings"]
    print(result["status"], settings["c1_start"], settings["c1_end"], result.get("copy"))
```

## Writing a queue file by hand or by script

A queue file has this form:

```json
{"format": "g15-measurement-queue", "version": 1,
 "options": {"ramp_to_zero_after_last": true},
 "entries": [{"tab": "dual_gate", "note": "", "settings": {...}}]}
```

The settings are those of an entry made with **Add to queue**, so save one to
start from; `tab` is `single_spectra`, `dual_gate`, `vector_map`,
`scalar_map`, `position_dgs`, `capacitance` or `transport` (a `bv_sweep` entry, from
before 9 Dec 2026, is refused with a note). Every key must be present and every value must fit its field. A
misspelled key is refused, not replaced by a default. This makes five entries
with growing ranges from a saved one:

```python
import json
queue = json.load(open("data/queues/template.json"))
template, queue["entries"] = queue["entries"][0], []
for end in (0.5, 1.0, 1.5, 2.0, 2.5):
    entry = json.loads(json.dumps(template))
    entry["settings"].update(c1_start=-end, c1_end=end)
    entry["note"] = f"Vc1 +/-{end} V"
    queue["entries"].append(entry)
json.dump(queue, open("data/queues/growing_ranges.json", "w"), indent=2)
```

## Tabs and adapters

- A tab joins the queue through an adapter, a `QueueAdapter`
  (`measurements/queue_panel.py`): capture, problems, summary, estimate, show,
  start, idle, stop_now and hold, and the `run_ended` signal.
- The tab itself provides `run_ended`, `queued_run` and `tell_user`, and
  `begin_blocked_reason` and the queue attributes in its files
  (`measurements/queue_hooks.py`; Dual-Gate and Position DGS have their own).
- `FieldQueueAdapter` (`measurements/tab_queues.py`) makes an entry of a list of
  the tab's fields and checks every value against its field. The Capacitance and
  Transport adapters use their tab's settings dict and check after showing an
  entry that the fields hold it.

## Code

- `measurement_queue.py`: entries, queue files and the record (no Qt).
- `measurements/dgs_queue.py`: the Dual-Gate entry fields, checks, summary,
  estimate and adapter.
- `measurements/tab_queues.py`: the adapters of the other tabs.
- `measurements/queue_hooks.py`: what a tab does for a queued run.
- `measurements/queue_panel.py`: the runner and the panel.
- `measurements/Dual_gate_sweep_gui.py`:
  - `run_ended`, `queued_run` and `tell_user`;
  - `begin_blocked_reason` and the files' queue attributes;
  - an autosave name that never replaces an earlier file.
- `lab_gui.py`: the dock and its buttons, `measurement_active()`, the queue's
  own tab changes, and closing.
- Tests: `tests/test_measurement_queue.py`, `tests/test_queue_tabs.py`.

## Potentially dangerous

- A queue runs unattended for hours with the same channel limits, current limits
  and ramp rates, so check them before starting. The limits and the 100 nA limit
  are only as safe as what is set.
- In a queue with several tabs, each run moves only its own outputs; the others
  stay where the previous runs left them, within the channel limits.
- A Position DGS entry moves the scanner to its own X/Y start, from wherever the
  previous runs left it. A turned map with one position axis starts the other
  scanner axis where the previous runs left it.
- Between runs, Begin's ramp moves V1 before V2, so the voltage between the gates
  can briefly exceed both runs'.
- The queue stops at the first error and holds the gates there, possibly for the
  rest of the night.
- Closing the dashboard ends the queue. The run in progress stops, its data is
  autosaved, and later entries do not run.
- The queue does not change the spectrometer or camera between runs, beyond each
  run's exposure (and a Single Spectra entry's acquisitions, during its run).
- Validation used simulated instruments only; no physical instrument was operated.
