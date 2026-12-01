"""Record the Bronkhorst controller on COM4 every second: pressure, setpoint and valve output.

A background program without a window (docs/BRONKHORST.md). It runs apart from the dashboard,
so recording goes on while the dashboard is closed, and no measurement ever waits for it. It
only reads the controller; nothing here writes a parameter. Only one program can use a COM
port: switch recording off to use Bronkhorst's own software (FlowSuite).

    pythonw bronkhorst_logger.py          record; a second copy ends at once
    python bronkhorst_logger.py start     switch recording on (Bronkhorst-Start.bat)
    python bronkhorst_logger.py stop      switch it off on purpose; it stays off (Bronkhorst-Stop.bat)
    python bronkhorst_logger.py status    what runs, and the last reading (Bronkhorst-Status.bat)
    pythonw bronkhorst_logger.py watchdog start it if it does not run, unless it was switched off
    python bronkhorst_logger.py install-task | remove-task
                                          the Windows task that runs the watchdog at log-on and
                                          every 5 minutes
"""
import argparse
from collections import deque
from datetime import datetime
import logging
import logging.handlers
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import bronkhorst_log as bl

PORT = os.environ.get("G15_BRONKHORST_PORT", "COM4")
BAUDRATE = 38400
RETRY_S = 10.0          # between attempts while the port is in use or the controller is silent
MAX_PENDING = 100_000   # readings kept (about a day) while the file cannot be written
STOP_WAIT_S = 20
TASK_NAME = "Bronkhorst recording watchdog"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Bronkhorst's parameter (DDE) numbers. They are only ever read.
FMEASURE, FSETPOINT, VALVE_OUTPUT = 205, 206, 55
IDENTITY = {"type": 90, "model": 91, "serial": 92, "firmware": 105, "tag": 115, "fluid": 25,
            "unit": 129, "low": 183, "high": 21}
VALVE_FULL_SCALE = 0xFFFFFF  # the valve output runs from 0 to 16777215


class NoAnswer(RuntimeError):
    pass


class Controller:
    """The instrument on the serial port, read only.

    It stays open once it could be opened: propar reopens the port by itself after an error
    (for example an unplugged cable), and every new propar connection leaves a thread running.
    """

    def __init__(self, port=PORT, baudrate=BAUDRATE):
        import propar
        self.port = port
        self._instrument = propar.instrument(port, baudrate=baudrate)

    def identity(self):
        values = {name: self._instrument.readParameter(number) for name, number in IDENTITY.items()}
        values = {name: value.strip() if isinstance(value, str) else value for name, value in values.items()}
        if not values["unit"]:
            raise NoAnswer(f"The instrument on {self.port} does not answer.")
        return values

    def read(self):
        """(pressure, setpoint, valve output in % of full scale), asked for in one message."""
        answer = self._instrument.read_parameters(
            self._instrument.db.get_parameters([FMEASURE, FSETPOINT, VALVE_OUTPUT]))
        values = [item.get("data") for item in answer]
        if len(values) != 3 or any(item.get("status", 0) != 0 for item in answer) or None in values:
            raise NoAnswer(f"The instrument on {self.port} does not answer.")
        pressure, setpoint, valve = float(values[0]), float(values[1]), 100 * int(values[2]) / VALVE_FULL_SCALE
        if not (math.isfinite(pressure) and math.isfinite(setpoint)):
            raise NoAnswer(f"The instrument on {self.port} gave no valid reading.")
        return pressure, setpoint, valve


def describe(identity, port):
    text = " ".join(str(identity.get(name) or "").strip() for name in ("type", "model")).strip()
    details = [f"serial {identity['serial']}" if identity.get("serial") else "",
               f"tag {identity['tag']}" if identity.get("tag") else "",
               f"firmware {identity['firmware']}" if identity.get("firmware") else ""]
    span = [identity.get("low"), identity.get("high")]
    parts = [f"Bronkhorst {text}" + (f" ({', '.join(filter(None, details))})" if any(details) else "") + f" on {port}"]
    if identity.get("fluid"):
        parts.append(f"fluid {identity['fluid']}")
    if all(isinstance(value, (int, float)) for value in span):
        parts.append(f"range {span[0]:g} to {span[1]:g} {identity['unit']}")
    parts.append(f"pressure and setpoint in {identity['unit']}, valve output in % of full scale")
    return "; ".join(parts) + "."


class Recorder:
    """Appends readings to one CSV file per day. A reading that cannot be written (for example
    while the file is open in Excel) is kept and written with the next ones."""

    def __init__(self, data_dir, log=logging):
        self.data_dir, self.log = Path(data_dir), log
        self.about, self.unit = "Bronkhorst controller", ""
        self.pending = deque(maxlen=MAX_PENDING)
        self._handle, self._key, self._problem = None, None, ""

    def describe(self, about, unit):
        self.about, self.unit = about, unit

    def write(self, stamp, pressure, setpoint, valve):
        self.pending.append((datetime.fromtimestamp(stamp).date(), self.unit,
                             bl.row_text(stamp, pressure, setpoint, valve)))
        self.flush()

    def flush(self):
        try:
            while self.pending:
                day, unit, text = self.pending[0]
                handle = self._file(day, unit)
                handle.write(text)
                handle.flush()
                self.pending.popleft()
        except OSError as exc:
            self.close()
            if str(exc) != self._problem:
                self.log.warning("Readings cannot be written (%s). They are kept and written later.", exc)
            self._problem = str(exc)
        else:
            if self._problem:
                self.log.info("Readings are written again.")
            self._problem = ""

    def _file(self, day, unit):
        if self._handle is not None and self._key == (day, unit):
            return self._handle
        self.close()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for path in bl.day_paths(self.data_dir, day):
            if not path.exists() or path.stat().st_size == 0:
                self._handle = path.open("a", encoding="utf-8", newline="")
                self._handle.write(bl.header_text(self.about, unit))
                break
            if bl.file_unit(path) == unit:
                with path.open("rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    complete = handle.read(1) == b"\n"
                self._handle = path.open("a", encoding="utf-8", newline="")
                if not complete:  # the PC stopped in the middle of a line
                    self._handle.write("\n")
                break
        self._key = (day, unit)
        return self._handle

    def close(self):
        handle, self._handle, self._key = self._handle, None, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass


def record(connect, recorder, stopped, *, log=logging, sleep=time.sleep, monotonic=time.monotonic, clock=time.time):
    """Read and record once per second until ``stopped()``. Any problem (the port in use, the
    controller off, a lost cable) is logged once; then it tries again every RETRY_S seconds."""
    controller, identified, problem, failures = None, False, "", 0
    due = monotonic()
    while not stopped():
        try:
            if controller is None:
                controller = connect()
            if not identified:  # also after a failure: another instrument may be there now
                identity = controller.identity()
                about = describe(identity, getattr(controller, "port", PORT))
                recorder.describe(about, identity["unit"])
                identified = True
                log.info("Recording: %s", about)
            values = controller.read()
        except Exception as exc:
            failures += 1
            text = f"{type(exc).__name__}: {exc}"
            if text != problem:
                log.warning("No reading (%s). Trying again every %g s.", text, RETRY_S)
            problem, identified = text, False
            due = monotonic() + RETRY_S
        else:
            if problem:
                log.info("Readings resumed after %d failed attempt%s.", failures, "" if failures == 1 else "s")
            problem, failures = "", 0
            recorder.write(clock(), *values)
            due += bl.SAMPLE_INTERVAL_S
            if due < monotonic():  # after a pause (the PC slept): no burst of late readings
                due = monotonic() + bl.SAMPLE_INTERVAL_S
        while not stopped() and (left := due - monotonic()) > 0:
            sleep(min(left, 0.5))
    recorder.flush()
    recorder.close()


# -- one copy, and switching it on and off ------------------------------------------------
class SingleInstance:
    """Held while recording, so that a second copy ends at once."""

    def __init__(self, path):
        self.path, self.handle = Path(path), None

    def acquire(self):
        import msvcrt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+")
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            handle.close()
            return False
        self.handle = handle
        return True

    def release(self):
        import msvcrt
        if self.handle is not None:
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            self.handle.close()
            self.handle = None


def lock_path():
    return bl.folder() / ".bronkhorst-logger.lock"


def stop_path():
    return bl.folder() / bl.STOP_NAME


def log_path(name="bronkhorst"):
    return bl.folder() / "log" / f"{name}.log"


def is_running():
    """True while a program records (it holds the lock)."""
    lock = SingleInstance(lock_path())
    if not lock.acquire():
        return True
    lock.release()
    return False


def configure_logging(name="bronkhorst"):
    log_path(name).parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(log_path(name), maxBytes=1_000_000, backupCount=3,
                                                   encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def lower_priority():
    """Below every measurement program."""
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as exc:
        logging.warning("The priority could not be lowered (%s).", exc)


def run():
    configure_logging()
    if stop_path().exists():
        logging.info("Not started: recording was switched off (%s).", bl.STOP_NAME)
        return 0
    lock = SingleInstance(lock_path())
    if not lock.acquire():
        logging.info("Not started: another copy records already.")
        return 0
    try:
        lower_priority()
        logging.info("Started (process %d, %s).", os.getpid(), PORT)
        record(Controller, Recorder(bl.folder() / bl.DATA_NAME), stop_path().exists)
        logging.info("Ended: recording was switched off.")
        return 0
    except Exception:
        # pythonw has no console: without this, a crash would leave no trace.
        logging.exception("Recording ended after an unexpected error.")
        return 1
    finally:
        lock.release()


def start_detached():
    executable = Path(sys.executable)
    pythonw = executable.with_name("pythonw.exe")
    command = [str(pythonw if pythonw.exists() else executable), str(Path(__file__).resolve())]
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW
    options = dict(cwd=Path(__file__).resolve().parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, close_fds=True)
    try:
        # Out of the task's job, so that the end of the watchdog task never ends the recording.
        subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options)
    except OSError:
        subprocess.Popen(command, creationflags=flags, **options)


def start():
    try:
        import propar  # noqa: F401
    except ImportError:
        print(f"The package bronkhorst-propar is missing. Install it for this Python:\n"
              f"    {sys.executable} -m pip install bronkhorst-propar")
        return 1
    stop_path().unlink(missing_ok=True)
    if is_running():
        print("Recording already runs.")
    else:
        started = time.time()
        start_detached()
        print("Starting ...")
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            time.sleep(0.5)
            reading = bl.last_reading(bl.folder() / bl.DATA_NAME)
            if reading is not None and reading[0] >= started:
                break
    print()
    return status()


def stop():
    path = stop_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"Recording was switched off on purpose on {datetime.now():%Y-%m-%d %H:%M} "
                    "(Bronkhorst-Stop.bat).\nIt stays off until Bronkhorst-Start.bat.\n", encoding="utf-8")
    deadline = time.monotonic() + STOP_WAIT_S
    while is_running() and time.monotonic() < deadline:
        time.sleep(0.5)
    if is_running():
        print("Recording has not ended yet. Check again with Bronkhorst-Status.bat in a minute.")
        return 1
    print(f"Recording is off, and {PORT} is free for other programs such as FlowSuite.\n"
          "It stays off until you start it with Bronkhorst-Start.bat.")
    return 0


def status():
    print(f"Bronkhorst recording, {datetime.now():%Y-%m-%d %H:%M}\n")
    running, off = is_running(), stop_path().exists()
    print(f"  Recording: {'running' if running else 'not running'}"
          + (" (switched off on purpose; Bronkhorst-Start.bat switches it on)" if off else ""))
    reading = bl.last_reading(bl.folder() / bl.DATA_NAME)
    if reading is None:
        print("  Last reading: none in the last two days")
    else:
        stamp, pressure, setpoint, valve, unit = reading
        age = time.time() - stamp
        print(f"  Last reading: {pressure:.3f} {unit}, set to {setpoint:.3f} {unit}, valve {valve:.1f} %, "
              f"{bl.describe_age(age)} ago")
        if running and age > bl.STALE_AFTER_S:
            print("  WARNING: no new readings. The end of the log says why:")
            print_log_end()
    if running and reading is None:
        print_log_end()
    print(f"  Files: {bl.folder() / bl.DATA_NAME}\n  Log:   {log_path()}")
    print(f"  Automatic restart (Windows task '{TASK_NAME}'): {task_state()}")
    return 0


def print_log_end(lines=4):
    try:
        for line in log_path().read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]:
            print(f"    {line}")
    except OSError:
        pass


def watchdog():
    configure_logging("watchdog")
    if stop_path().exists() or is_running():
        return 0
    try:
        start_detached()
        logging.info("Started the recording; it was not running.")
        return 0
    except Exception:
        logging.exception("The recording could not be started.")
        return 1


# -- the Windows task -----------------------------------------------------------------------
def task_state():
    try:
        result = subprocess.run(["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "CSV", "/NH"],
                                capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode != 0 or not result.stdout.strip():
        return "not installed"
    return result.stdout.strip().splitlines()[-1].split('","')[-1].strip('"')


def run_powershell(command):
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip() or "PowerShell failed.")


def quoted(value):
    return "'" + str(value).replace("'", "''") + "'"


def install_task():
    pythonw, script = Path(sys.executable).with_name("pythonw.exe"), Path(__file__).resolve()
    if not pythonw.exists():
        raise SystemExit(f"pythonw.exe is not next to {sys.executable}.")
    argument = quoted(f'"{script}" watchdog')
    run_powershell(f"""
$action = New-ScheduledTaskAction -Execute {quoted(pythonw)} -Argument {argument} -WorkingDirectory {quoted(script.parent)}
$logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\\$env:USERNAME"
$every = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName {quoted(TASK_NAME)} -Action $action -Trigger $logon,$every -Settings $settings -Force -Description 'Starts the Bronkhorst recording (bronkhorst_logger.py) if it is not running, unless it was switched off on purpose.' | Out-Null
""")
    print(f"Installed the Windows task '{TASK_NAME}': at log-on and every 5 minutes.\n"
          f"It runs {script}, so keep that file where it is.")
    return 0


def remove_task():
    run_powershell(f"Unregister-ScheduledTask -TaskName {quoted(TASK_NAME)} -Confirm:$false")
    print(f"Removed the Windows task '{TASK_NAME}'. A running recording goes on.")
    return 0


def main(argv=None):
    commands = {"run": run, "start": start, "stop": stop, "status": status, "watchdog": watchdog,
                "install-task": install_task, "remove-task": remove_task}
    parser = argparse.ArgumentParser(description="Record the Bronkhorst controller (docs/BRONKHORST.md).")
    parser.add_argument("command", nargs="?", default="run", choices=list(commands))
    return commands[parser.parse_args(argv).command]()


if __name__ == "__main__":
    sys.exit(main())
