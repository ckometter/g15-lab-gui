"""Read-only view of the cryostat's helium level meter for the dashboard.

The level meter is a separate program (Desktop\\Python_Script\\Levelmeter,
started with Levelmeter.bat). It reads the NI-DAQ every 10 minutes into
LevelData.nc and keeps running when the dashboard is closed. The dashboard
never talks to the instrument: it copies that file and reads the copy, so it
never locks the file the level meter appends to, and summarizes the newest
reading, the 24-hour trend and whether the level meter is still working.
LEVELMETER_STOPPED.txt in that folder means it was switched off on purpose
(Levelmeter-Stop.bat). No Qt here, so it is tested offline.
"""
from dataclasses import dataclass, field
from datetime import datetime
import math
import os
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np

DEFAULT_LEVELMETER_DIR = Path(r"C:\Users\QPG-User\Desktop\Python_Script\Levelmeter")
LEVELMETER_DIR_ENV = "G15_LEVELMETER_DIR"
DATA_NAME = "LevelData.nc"
STOP_NAME = "LEVELMETER_STOPPED.txt"
LOW_LEVEL_MM = 230.0       # the level-meter script's low-level threshold
STALE_AFTER_S = 30 * 60    # readings come every 10 min; none for 30 min means it is not working
SLOPE_WINDOW_H = 24.0      # trend window, as in the level-meter script
HISTORY_DAYS = 14.0        # plotted history, as in the level-meter script
OFF_BELOW_MM = 5.0         # about 0 V (-1 mm): the level meter is off, or the dewar is empty
WARN_WITHIN_H = 24.0       # attention when the trend reaches the threshold within a day
FILL_LIMIT = 1e30          # NetCDF fill values (9.97e36) mark unwritten entries

# Dewar shape, measured from every refill between 21 Sep and 4 Dec 2026 (keep in step with
# levelmeter_slack.py in the level-meter folder; the study is in
# Desktop\Python_Script\Levelmeter_forecast_study_2026-12). For the same boil-off the level falls
# SPEED times faster than in the middle section (435-650 mm); each entry is (upper edge in mm,
# speed), measured as the change of fall rate across each edge within one refill cycle. The
# forecast counts the helium "amount" in middle-section millimetres. The narrow band at 295-320 mm
# passes about 15x faster: the earlier three-section shape (3x everywhere below 430 mm) made
# forecasts below ~320 mm several hours late.
SECTIONS = ((200.0, 4.5), (295.0, 4.0), (320.0, 15.0), (435.0, 3.1), (650.0, 1.0), (700.0, 4.4),
            (math.inf, 5.3))
NECK_MM = 650.0            # the neck starts here (for the text)
NARROW_BAND_MM = (295.0, 320.0)  # the narrow band (for the text)
SATURATED_MM = 748.0       # the sensor tops out at ~752 mm: higher readings are not used for rates
RATE_WINDOW_H = 6.0        # the boil-off is measured over the last 6 h of readings since the refill,
RATE_LAG_H = 1.0           # as the median fall per hour between readings 1 h apart
PRIOR_HOURS = 3.0          # blended with the rate before the refill: weight = hours measured / (hours + 3)
PRE_REFILL_SKIP_H = 2.0    # the rate before a refill leaves out its last 2 h (transfer set-up disturbs it)
TYPICAL_RATE = 4.5         # middle-section mm/h when none can be measured, and the least assumed after a
                           # refill: the first day after a refill in the high-use regime averages ~4.8
REFILL_STEP_MM = 20.0      # a rise between two readings larger than this is a refill

# Severity of a summary: shown grey, normal, orange or red.
INACTIVE, NORMAL, ATTENTION, PROBLEM = -1, 0, 1, 2


def levelmeter_dir():
    """The level-meter folder; the G15_LEVELMETER_DIR environment variable overrides the default."""
    return Path(os.environ.get(LEVELMETER_DIR_ENV) or DEFAULT_LEVELMETER_DIR)


def read_history(data_file):
    """(unix times, levels in mm) sorted by time, from a copy of the level meter's NetCDF file.

    NetCDF4 files are HDF5 files, so h5py reads them (the netCDF4 package is not needed).
    """
    with tempfile.TemporaryDirectory(prefix="g15_levelmeter_") as folder:
        copy = Path(folder) / DATA_NAME
        shutil.copyfile(data_file, copy)
        with h5py.File(copy, "r") as f:
            group = f["main_data"]
            times = np.asarray(group["timestamps"][()], dtype=float)
            levels = np.asarray(group["level"][()], dtype=float)
    count = min(times.size, levels.size)
    times, levels = times[:count], levels[:count]
    valid = (np.isfinite(times) & np.isfinite(levels) & (times > 0)
             & (np.abs(times) < FILL_LIMIT) & (np.abs(levels) < FILL_LIMIT))
    order = np.argsort(times[valid])
    return times[valid][order], levels[valid][order]


def trend(times, levels, latest=None):
    """Linear slope (mm/h) over the SLOPE_WINDOW_H hours before ``latest``; NaN without two points."""
    times, levels = np.asarray(times, dtype=float), np.asarray(levels, dtype=float)
    if not times.size:
        return math.nan
    latest = float(times[-1]) if latest is None else float(latest)
    recent = times >= latest - SLOPE_WINDOW_H * 3600
    if np.count_nonzero(recent) < 2 or np.ptp(times[recent]) <= 0:
        return math.nan
    slope, _intercept = np.polyfit((times[recent] - latest) / 3600.0, levels[recent], 1)
    return float(slope)


def speed(level):
    """How many times faster than in the middle section the level falls at ``level``."""
    for upper, factor in SECTIONS:
        if level < upper:
            return factor
    return SECTIONS[-1][1]


def amount(level):
    """Helium amount at ``level`` (mm), in middle-section millimetres."""
    level = np.asarray(level, dtype=float)
    total, lower = np.zeros_like(level), 0.0
    for upper, factor in SECTIONS:
        total = total + np.clip(level - lower, 0, upper - lower) / factor
        lower = upper
    return total


def level_from_amount(value):
    """The level (mm) that holds ``value`` middle-section millimetres of helium: the inverse of ``amount``."""
    value, lower = max(0.0, float(value)), 0.0
    for upper, factor in SECTIONS:
        if value <= (upper - lower) / factor:
            return lower + value * factor
        value -= (upper - lower) / factor
        lower = upper
    return lower


def _measured_rate(times, levels):
    """(middle-section mm/h or None, hours of usable readings) for the readings of one refill cycle.

    The median fall per hour between readings RATE_LAG_H apart, over the last RATE_WINDOW_H: a
    sudden drop (a transfer line going in, a burst of boil-off) moves it far less than a
    straight-line fit would. Neck readings count once below the sensor's top; ~0 mm never counts.
    None without an hour of readings in the window.
    """
    use = (levels > OFF_BELOW_MM) & (levels < SATURATED_MM)
    times, levels = times[use], levels[use]
    if times.size < 3:
        return None, 0.0
    hours = (times[-1] - times[0]) / 3600.0
    recent = times >= times[-1] - RATE_WINDOW_H * 3600
    t, a = times[recent], amount(levels[recent])
    if t.size < 3 or np.ptp(t) < 3600:
        return None, hours
    partner = np.searchsorted(t, t + RATE_LAG_H * 3600 - 60)
    first = np.flatnonzero(partner < t.size)
    second = partner[first]
    dt = (t[second] - t[first]) / 3600.0
    good = (dt > 0.5 * RATE_LAG_H) & (dt < 2.0 * RATE_LAG_H)
    if np.count_nonzero(good) < 3:
        return None, hours
    rate = float(np.median((a[first[good]] - a[second[good]]) / dt[good]))
    return (rate if rate > 0.05 else None), hours


def _last_refill_start(levels):
    """Index of the first reading after the last refill step in ``levels``; 0 without one."""
    steps = np.flatnonzero(np.diff(levels) > REFILL_STEP_MM)
    return int(steps[-1]) + 1 if steps.size else 0


def _rate_before_refill(times, levels, start):
    """(rate, where it comes from) at the end of the cycle before the refill at ``start``.

    At least TYPICAL_RATE. Only readings after the refill before that one count (fitted across that
    jump it came out far too low, 13 Nov 2026), and not the last PRE_REFILL_SKIP_H before the refill.
    """
    before = start - 1
    while before > 0 and levels[before] - levels[before - 1] > REFILL_STEP_MM:
        before -= 1
    earlier = _last_refill_start(levels[:before + 1])
    t, l = times[earlier:before + 1], levels[earlier:before + 1]
    keep = t < times[before] - PRE_REFILL_SKIP_H * 3600
    rate, _hours = _measured_rate(t[keep], l[keep])
    if rate is not None and rate >= TYPICAL_RATE:
        return rate, "the rate from before the last refill"
    return TYPICAL_RATE, "the typical rate"


def helium_rate(times, levels):
    """(middle-section mm/h, where it comes from).

    Measured since the last refill (see _measured_rate) and blended with the rate from before the
    refill (at least TYPICAL_RATE), weight hours / (hours + PRIOR_HOURS): half each after 3 h of
    readings, 90 % measured after a day. Use can rise after a refill (after the 12 Nov 2026 refill
    the level fell about twice as fast as before it), and a forecast that is too late is the costly
    mistake. Backtested on every reading from 21 Sep to 4 Dec 2026 with the dewar shape above: a day
    ahead it was off by 3.2 h on average, and 90 % of its forecasts were at most 2.7 h late. The
    24-hour fit with the three-section shape was off by 5.0 h, and 6.8 h late at the 90th percentile.
    Keep in step with levelmeter_slack.py in the level-meter folder.
    """
    times, levels = np.asarray(times, dtype=float), np.asarray(levels, dtype=float)
    start = _last_refill_start(levels)
    measured, hours = _measured_rate(times[start:], levels[start:])
    if not start:
        if measured is not None:
            return measured, f"measured over the last {RATE_WINDOW_H:g} h"
        return TYPICAL_RATE, "typical rate, too few recent readings"
    prior, prior_source = _rate_before_refill(times, levels, start)
    if measured is None:
        return prior, f"{prior_source} until the new one is measured"
    weight = hours / (hours + PRIOR_HOURS)
    rate = weight * measured + (1 - weight) * prior
    if weight >= 0.9:
        return rate, f"measured over the last {RATE_WINDOW_H:g} h"
    return rate, f"measured over {hours:.0f} h since the refill, with {prior_source}"


def hours_until(level, target, rate):
    """Hours for the level to fall from ``level`` to ``target`` at ``rate`` (middle-section mm/h)."""
    return max(0.0, float(amount(level) - amount(target))) / rate


def falling_note(level):
    """' in the neck, slower below 650 mm' where the level falls fast for a while; '' elsewhere."""
    if level >= NECK_MM:
        return f" in the neck, slower below {NECK_MM:.0f} mm"
    if NARROW_BAND_MM[0] <= level < NARROW_BAND_MM[1]:
        return f" in the narrow band, slower below {NARROW_BAND_MM[0]:.0f} mm"
    return ""


def describe_age(seconds):
    minutes = max(0.0, seconds) / 60
    if minutes < 90:
        return f"{minutes:.0f} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} days"


def describe_hours(hours):
    return f"{hours:.0f} h" if hours < 48 else f"{hours / 24:.1f} days"


@dataclass
class LevelSummary:
    severity: int
    text: str                       # one line for the status bar
    detail: str                     # tooltip and panel text
    folder: str = ""
    latest_time: float = math.nan   # unix time of the newest reading
    latest_level: float = math.nan  # mm
    slope: float = math.nan         # straight-line mm/h over the last 24 h (the 24-hour plot)
    hours_to_low: float = math.nan  # until LOW_LEVEL_MM, from the dewar-shape forecast
    falling: float = math.nan       # mm/h at the present level, from the dewar-shape forecast
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    levels: np.ndarray = field(default_factory=lambda: np.zeros(0))


def summarize(times, levels, *, now, stopped_since=None, error=None, folder=""):
    """What the dashboard shows for this history at time ``now`` (unix seconds)."""
    times, levels = np.asarray(times, dtype=float), np.asarray(levels, dtype=float)
    controls = f"Start or stop it with Levelmeter.bat or Levelmeter-Stop.bat in {folder}." if folder else ""
    if not times.size:
        detail = "No level-meter data could be read" + (f": {error}" if error else ".")
        return LevelSummary(INACTIVE, "LHe: no level-meter data", f"{detail}\n{controls}".strip(), str(folder))
    latest, level = float(times[-1]), float(levels[-1])
    slope = trend(times, levels, latest)
    amount_rate, source = helium_rate(times, levels)
    falling = amount_rate * speed(level)
    hours_to_low = hours_until(level, LOW_LEVEL_MM, amount_rate) if level > LOW_LEVEL_MM else math.nan
    keep = times >= latest - HISTORY_DAYS * 86400
    summary = LevelSummary(NORMAL, "", "", str(folder), latest, level, slope, hours_to_low, falling,
                           times[keep], levels[keep])
    age = now - latest
    when = datetime.fromtimestamp(latest).strftime("%d %b %H:%M")
    rate = f"{-falling:+.1f} mm/h"
    eta = (f"{LOW_LEVEL_MM:.0f} mm in ~{describe_hours(hours_to_low)}" if math.isfinite(hours_to_low) else "")
    reading = (f"Last reading {level:.0f} mm at {when} ({describe_age(age)} ago); falling {falling:.1f} mm/h"
               f"{falling_note(level)} ({source})")
    reading += f"; {eta} at this pace, which allows for the dewar's shape." if eta else "."
    if error:
        reading += f"\nThe newest file could not be read ({error}); showing the previous copy."
    if stopped_since is not None:
        since = datetime.fromtimestamp(stopped_since).strftime("%d %b %H:%M")
        summary.severity = INACTIVE
        summary.text = f"LHe level meter OFF since {since} · last {level:.0f} mm"
        summary.detail = f"The level meter was switched off on purpose (Levelmeter-Stop.bat).\n{reading}\n{controls}"
    elif age > STALE_AFTER_S:
        summary.severity = PROBLEM
        summary.text = f"LHe {level:.0f} mm · NO NEW READING for {describe_age(age)}"
        summary.detail = (f"The level meter has not recorded for {describe_age(age)}; it may have stopped. "
                          f"Check Levelmeter-Status.bat.\n{reading}\n{controls}")
    elif level < OFF_BELOW_MM:
        summary.severity = PROBLEM
        summary.text = "LHe ~0 mm · meter off or dewar empty?"
        summary.detail = (f"About 0 mm (0 V): the level meter is switched off, or the dewar is empty.\n"
                          f"{reading}\n{controls}")
    elif level < LOW_LEVEL_MM:
        summary.severity = ATTENTION
        summary.text = f"LHe {level:.0f} mm LOW · {rate}"
        summary.detail = f"Below the {LOW_LEVEL_MM:.0f} mm low-level threshold.\n{reading}\n{controls}"
    elif math.isfinite(hours_to_low) and hours_to_low < WARN_WITHIN_H:
        summary.severity = ATTENTION
        summary.text = f"LHe {level:.0f} mm · {rate} · {eta}"
        summary.detail = f"{reading}\n{controls}"
    else:
        summary.text = f"LHe {level:.0f} mm · {rate} · {describe_age(age)} ago"
        summary.detail = f"{reading}\n{controls}"
    return summary
