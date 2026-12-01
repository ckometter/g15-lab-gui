"""The Bronkhorst controller's recorded readings: where they are, their file format and what the
dashboard shows of them (docs/BRONKHORST.md). No Qt and no instrument here.

bronkhorst_logger.py, a separate background program, reads the pressure controller once per
second and appends each reading to one CSV file per day. The dashboard only reads those files,
so it never waits for the instrument and recording goes on while it is closed.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import itertools
import math
import os
from pathlib import Path
import re

import numpy as np

FOLDER_ENV = "G15_BRONKHORST_DIR"
DATA_NAME = "data"
STOP_NAME = "BRONKHORST_STOPPED.txt"
FILE_PREFIX = "Bronkhorst_"
COLUMNS = ("time_unix_s", "time_local", "pressure", "setpoint", "valve_output_percent")
SAMPLE_INTERVAL_S = 1.0
STALE_AFTER_S = 30.0   # readings come every second: none for 30 s means it is not recording
HISTORY_HOURS = 24.0
CHUNK_BYTES = 256 * 1024

# Severity of a summary: shown grey, normal or red.
INACTIVE, NORMAL, PROBLEM = -1, 0, 2


def folder():
    """Where the readings are, outside the code so that no git command touches them; the
    G15_BRONKHORST_DIR environment variable overrides it."""
    return Path(os.environ.get(FOLDER_ENV) or Path.home() / "Desktop" / "Python_Script" / "Bronkhorst")


# -- the files -------------------------------------------------------------------------
def day_paths(data_dir, day):
    """The names a day's readings may have: one file, and another after its unit changed."""
    base = f"{FILE_PREFIX}{day:%Y-%m-%d}"
    yield Path(data_dir) / f"{base}.csv"
    for number in itertools.count(2):
        yield Path(data_dir) / f"{base}_{number}.csv"


def header_text(about, unit):
    """The two lines a file starts with: what it is, and the columns with the pressure's unit."""
    about = " ".join(str(about).split())
    return (f"# {about}\n"
            + ",".join(f"{name}_{unit}" if name in ("pressure", "setpoint") else name for name in COLUMNS) + "\n")


def row_text(stamp, pressure, setpoint, valve):
    local = datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M:%S")
    return f"{stamp:.3f},{local},{pressure:.4f},{setpoint:.4f},{valve:.3f}\n"


def unit_from_header(line):
    """The pressure's unit in a column line, e.g. 'mbar(g)', or None for any other line."""
    names = line.strip().split(",")
    if len(names) != len(COLUMNS) or not names[2].startswith("pressure_"):
        return None
    return names[2].removeprefix("pressure_")


def parse_row(line):
    """(time, pressure, setpoint, valve output in %), or None for a line that is not a reading."""
    parts = line.split(",")
    if len(parts) != len(COLUMNS):
        return None
    try:
        values = float(parts[0]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None
    return values if all(map(math.isfinite, values)) else None


def file_unit(path):
    """The unit a day's file was written with, or None when it has none or cannot be read."""
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in itertools.islice(handle, 5):
                unit = unit_from_header(line)
                if unit is not None:
                    return unit
    except OSError:
        pass
    return None


def recent_files(data_dir, since, until):
    """The files with readings between two times (Unix seconds), oldest first."""
    day, last = datetime.fromtimestamp(since).date(), datetime.fromtimestamp(until).date()
    found = []
    while day <= last:
        pattern = re.compile(rf"{re.escape(f'{FILE_PREFIX}{day:%Y-%m-%d}')}(?:_(\d+))?\.csv$")
        matches = []
        for path in Path(data_dir).glob(f"{FILE_PREFIX}{day:%Y-%m-%d}*.csv"):
            match = pattern.match(path.name)
            if match:
                matches.append((int(match.group(1) or 1), path))
        found += [path for _number, path in sorted(matches)]
        day += timedelta(days=1)
    return found


def last_reading(data_dir, now=None):
    """(time, pressure, setpoint, valve output, unit) of the newest reading of the last two days,
    from the end of the files, or None."""
    now = datetime.now().timestamp() if now is None else now
    for path in reversed(recent_files(data_dir, now - 86400, now)):
        try:
            with path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - 4096))
                lines = handle.read().decode("utf-8", "replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            row = parse_row(line)
            if row is not None:
                return (*row, file_unit(path) or "")
    return None


class History:
    """The readings of the last ``hours``. update() reads only what was added since the last call,
    and calls ``pause()`` between chunks, so that the first read of a day never holds the
    program up."""

    def __init__(self, hours=HISTORY_HOURS, pause=lambda: None):
        self.hours, self.pause = float(hours), pause
        self.clear()

    def clear(self):
        self.folder = None
        self.unit = ""
        self.rows = np.zeros((0, 4))  # time, pressure, setpoint, valve output
        self._positions = {}  # path -> bytes read

    def update(self, data_dir, now):
        """Read what is new in ``data_dir``; True when the readings changed."""
        data_dir = Path(data_dir)
        if data_dir != self.folder:
            self.clear()
            self.folder = data_dir
        files = recent_files(data_dir, now - self.hours * 3600, now)
        sizes = {}
        for path in files:
            try:
                sizes[path] = path.stat().st_size
            except OSError:
                continue
        if any(sizes.get(path, position) < position for path, position in self._positions.items()):
            # A file was replaced by a shorter one: start again.
            self.clear()
            self.folder = data_dir
        self._positions = {path: position for path, position in self._positions.items() if path in sizes}
        changed = False
        for path in files:
            if path in sizes and sizes[path] > self._positions.get(path, 0):
                changed |= self._read(path)
        keep = self.rows[:, 0] >= now - self.hours * 3600
        if not keep.all():
            self.rows = self.rows[keep]
            changed = True
        return changed

    def _read(self, path):
        unit = file_unit(path)
        if unit is None:
            return False  # its header is still being written
        changed = unit != self.unit
        if changed:
            # Never mix units: show the readings since the change.
            self.unit, self.rows = unit, np.zeros((0, 4))
        rows = []
        try:
            with path.open("rb") as handle:
                handle.seek(self._positions.get(path, 0))
                while chunk := handle.read(CHUNK_BYTES):
                    end = chunk.rfind(b"\n") + 1
                    if not end:
                        break  # a line that is still being written
                    for line in chunk[:end].decode("utf-8", "replace").splitlines():
                        row = parse_row(line)
                        if row is not None:
                            rows.append(row)
                    self._positions[path] = self._positions.get(path, 0) + end
                    handle.seek(self._positions[path])
                    self.pause()
        except OSError:
            pass  # read on at the next update
        if rows:
            # A new array each time: one that the panel shows never changes under it.
            self.rows = np.concatenate((self.rows, np.array(rows)))
            times = self.rows[:, 0]
            if np.any(np.diff(times) < 0):  # the PC's clock was set back
                self.rows = self.rows[np.argsort(times, kind="stable")]
        return changed or bool(rows)


# -- what the dashboard shows ------------------------------------------------------------
@dataclass
class Summary:
    severity: int
    text: str                     # one line
    detail: str                   # tooltip
    unit: str = ""
    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))


def describe_age(seconds):
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h" if seconds < 48 * 3600 else f"{seconds / 86400:.1f} days"


def summarize(rows, unit, *, now, folder_path="", stopped_since=None):
    """What the dashboard shows for the recent readings at time ``now`` (Unix seconds)."""
    controls = (f"Recording is a separate program. Bronkhorst-Start.bat, Bronkhorst-Stop.bat and "
                f"Bronkhorst-Status.bat control it (docs/BRONKHORST.md).\nFiles: {folder_path}")
    if stopped_since is not None:
        since = datetime.fromtimestamp(stopped_since).strftime("%d %b %H:%M")
        return Summary(INACTIVE, f"Recording is switched off since {since}", controls, unit, rows)
    if not len(rows):
        return Summary(INACTIVE, "No readings in the last 24 hours", controls, unit, rows)
    stamp, pressure, setpoint, valve = (float(value) for value in rows[-1])
    values = f"{pressure:.2f} {unit} · set {setpoint:.2f} {unit} · valve {valve:.1f} %"
    age = now - stamp
    when = datetime.fromtimestamp(stamp).strftime("%d %b %H:%M:%S")
    if age > STALE_AFTER_S:
        return Summary(PROBLEM, f"NO NEW READING for {describe_age(age)} · last {values}",
                       f"The last reading was at {when}. The controller may be off, or COM4 in use by another "
                       f"program such as FlowSuite; Bronkhorst-Status.bat says more.\n{controls}", unit, rows)
    return Summary(NORMAL, values, f"Last reading at {when}.\n{controls}", unit, rows)
