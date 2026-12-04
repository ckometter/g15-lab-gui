# Helium level on the dashboard

The dashboard shows the cryostat's liquid-helium level in two places:

- **Status bar, on every tab:** for example `LHe 550 mm · -2.4 mm/h · 5 min ago`.
  Hovering shows the details; clicking opens the plot.
- **Dashboard tab, right-hand panel:** the last 14 days with the 230 mm
  low-level line, and the last 24 hours with a linear fit and its slope.

## Where the data comes from

The level meter is a **separate program** in
`C:\Users\QPG-User\Desktop\Python_Script\Levelmeter`. It reads the NI-DAQ every
10 minutes into `LevelData.nc`, keeps running when the dashboard is closed, and
is controlled there:

| Double-click | Does |
|---|---|
| `Levelmeter.bat` | switches it on (never a second copy) |
| `Levelmeter-Stop.bat` | switches it off on purpose; it stays off |
| `Levelmeter-Status.bat` | shows what runs, how many copies, the last reading |

A Windows task, "Level meter watchdog", restarts it at log-on and every 30
minutes unless it was switched off on purpose. The folder's `README_LAB.txt`
explains this.

The dashboard never talks to the instrument. A background thread, at low
priority, checks the folder every 30 s. When `LevelData.nc` has changed, it
copies the file and reads the copy with h5py, so it never locks the file the
level meter writes to. Measurements never wait for it. To read another folder,
set the environment variable `G15_LEVELMETER_DIR`.

## Forecast

The dewar is not a straight tube. For the same boil-off, the level falls faster
where the dewar is narrower. Measured as the change in fall rate across each
section edge within one refill cycle, on every refill from 21 Sep to
4 Dec 2026:

| Level | Falls this many times faster than at 435-650 mm |
|---|---|
| above 700 mm (neck) | 5.3× |
| 650-700 mm (neck) | 4.4× |
| 435-650 mm | 1× |
| 320-435 mm | 3.1× |
| **295-320 mm (narrow band)** | **~15×** |
| 200-295 mm | 4.0× |
| below 200 mm | 4.5× (from the one run to empty) |

A straight line through the last 24 hours of millimetres is therefore wrong in
both directions: too pessimistic just after a refill, then too optimistic further
down. A day ahead it was off by 37 h on average. The forecast instead converts
the level into a helium amount in middle-section millimetres (`SECTIONS` in
`levelmeter_monitor.py`) and divides what is left above 230 mm by the boil-off.

**The boil-off** is the median fall of that amount per hour between readings
1 hour apart, over the last 6 hours since the last refill. A sudden drop (a
transfer line going in) barely moves the median, where a straight-line fit would
jump. Neck readings count once the sensor is below its top (~752 mm).

**Just after a refill** the sensor reads full scale for 2-3 hours. The forecast
starts from the rate at the end of the cycle before the refill, but **at least
4.5 mm/h** (middle-section millimetres), and blends in the measured rate as
readings come in: half each after 3 hours, 90 % measured after a day. It errs
early on purpose, because a late forecast is the costly mistake:

- **Use can rise after a refill.** After the 12 Nov 2026 refill the level fell
  about twice as fast as before it. The refill message said 230 mm in about
  5 days, but the level fell from 751 to 555 mm in 23 h.
- **The rate from before a refill only uses readings since the refill before
  that one**, and leaves out its last 2 hours, when setting up the transfer
  disturbs the level. On 13 Nov 2026 two refills came a day apart, and a fit
  across the first refill's jump came out far too low.

The status bar shows the present mm/h. The 24-hour plot still shows a plain
straight-line fit of what was measured. The Slack alerts use the same model
(`levelmeter_slack.py` in the level-meter folder; keep the two in step).

**Backtest**, on every reading from 21 Sep to 4 Dec 2026 (the study is in
`Desktop\Python_Script\Levelmeter_forecast_study_2026-12` on the lab PC): a day
ahead, the forecast was off by 3.2 h on average, and 90 % of its forecasts were
at most 2.7 h late. The model used until 4 Dec 2026 (three sections, a 24-hour
fit) was off by 5.0 h, and 6.8 h late at the 90th percentile. Below ~320 mm it
was several hours late, because it did not know the narrow band. With the Slack
alerts' margin (6 h, or 15 % of the time until the next check), 230-450 mm was
reached before the warning 3.2 % of the time, against 7.8 % before.

**Where it is weak:** the boil-off switches between about 2.4 and 4-5 mm/h
(middle section) without warning, mostly at refills. The level meter has no
signal for what the cryostat is doing (magnet ramps, pumping). The 6-hour window
follows a switch within 3-4 hours. For a week ahead, the average boil-off of the
past 7 days is the better number.

## Colours

| Shown | Meaning |
|---|---|
| green | normal |
| orange | below 230 mm, or the 24-hour trend reaches 230 mm within a day |
| **red** | no new reading for 30 minutes (the level meter stopped), or about 0 mm |
| grey | switched off on purpose (`LEVELMETER_STOPPED.txt`), or no data found |

About 0 mm (−1 mm, 0 V) means the level meter is switched off, or the dewar is
empty; the reading alone cannot tell which. Outages longer than an hour are
drawn as breaks in the 14-day plot.

The code is in [`levelmeter_monitor.py`](../levelmeter_monitor.py) (reading and
states, no Qt) and
[`measurements/levelmeter_panel.py`](../measurements/levelmeter_panel.py)
(thread, status label and panel). The tests use synthetic files only:
`tests/test_levelmeter.py`.
