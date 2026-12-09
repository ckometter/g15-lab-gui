"""Shared locations for measurement files saved by the lab GUI.

Every tab saves under one data folder, chosen in the Measurement setup (measurement_setup.py);
until one is set (tests, scripts) it is the ``data`` folder inside the code folder, as before
26 Nov 2026. Each run goes into a dated folder below it, its recovery files into ``autosave``
there. When the data folder is on a network drive, a run writes its recovery file on the local
disk (the code folder's ``data``), so that a network drop cannot interrupt it, and the file
moves into the data folder when the run ends (move_recovery_file; until 9 Dec 2026 it stayed).
"""

import os
import shutil
from datetime import datetime
from pathlib import Path

_data_folder = None


def set_data_folder(folder):
    """Where every tab's files go from now on; None or '' for the code folder's data folder."""
    global _data_folder
    _data_folder = str(folder) if folder else None


def data_folder(project_dir):
    """The folder the dated measurement folders go in."""
    return Path(_data_folder) if _data_folder else Path(project_dir) / "data"


def is_network_path(path):
    """True for a UNC path (\\\\server\\share) or a mapped network drive (Windows)."""
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return True
    if os.name != "nt":
        return False
    drive = os.path.splitdrive(os.path.abspath(text))[0]
    if not drive:
        return False
    try:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4  # DRIVE_REMOTE
    except Exception:
        return False


def measurement_device_modes(station):
    """Record which data sources were simulated, without querying hardware."""
    return {name: "simulated" if getattr(device, "simulated", False) else "physical"
            for name, device in station.components.items()}


def new_measurement_start(timestamp=None):
    """Capture the local start time, including its UTC offset."""
    if timestamp is None:
        return datetime.now().astimezone()
    return datetime.fromtimestamp(timestamp).astimezone()


def measurement_data_dir(project_dir, started_at=None, *, autosave=False):
    """Return the dated directory for a run, creating it when first saved.

    The date stays tied to the measurement start even if the save happens
    after midnight. It lies in the Measurement setup's data folder (see above).
    """
    if started_at is None:
        started_at = new_measurement_start()
    root = data_folder(project_dir)
    if autosave and is_network_path(root):
        root = Path(project_dir) / "data"
    directory = root / started_at.date().isoformat()
    if autosave:
        directory /= "autosave"
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory)


def move_recovery_file(path, project_dir):
    """Once a run has ended, move its recovery file from the local disk, where it was written
    because the data folder is on a network drive (measurement_data_dir), into the same
    ``YYYY-MM-DD/autosave`` folder of the data folder. A file there is never replaced: the name
    gets ``_2`` instead. Returns where the file is now. It stays on the local disk, and that is
    printed, when the data folder cannot be reached; any other file is left where it is."""
    if not path:
        return path
    source, root = Path(path), data_folder(project_dir)
    if not is_network_path(root) or not source.is_file():
        return str(path)
    try:
        relative = source.resolve().relative_to((Path(project_dir) / "data").resolve())
    except ValueError:
        return str(path)
    if len(relative.parts) != 3 or relative.parts[1] != "autosave":
        return str(path)
    partial = None
    try:
        target, number = root / relative, 2
        while target.exists():
            target, number = (root / relative).with_name(f"{source.stem}_{number}{source.suffix}"), number + 1
        target.parent.mkdir(parents=True, exist_ok=True)
        # A copy cut short by a network drop never carries the file's real name.
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(source, partial)
        if partial.stat().st_size != source.stat().st_size:
            raise OSError("the copy is incomplete")
        partial.rename(target)  # never over an existing file
    except OSError as exc:
        if partial is not None:
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass
        print(f"The recovery file stays on this computer, {source}: it could not be moved to the "
              f"data folder {root} ({exc}).")
        return str(path)
    try:
        source.unlink()
    except OSError as exc:
        print(f"The recovery file was copied to {target}, but its local copy {source} could not be "
              f"deleted ({exc}).")
        return str(target)
    print(f"Recovery file moved to the data folder: {target}")
    return str(target)


def measurement_start_text(started_at):
    """Format the run start for metadata without changing the save timestamp."""
    if started_at is None:
        started_at = new_measurement_start()
    return started_at.isoformat(timespec="seconds")


def dated_measurement_filename(filename, started_at=None):
    """Prefix a suggested name with the run's start date, exactly once."""
    import re
    started_at = started_at or new_measurement_start()
    filename = re.sub(r'^\d{4}_\d{2}_\d{2}_', '', str(filename))
    return started_at.strftime('%Y_%m_%d_') + filename


def dated_measurement_path(filename, started_at=None):
    path = Path(filename)
    return str(path.with_name(dated_measurement_filename(path.name, started_at)))
