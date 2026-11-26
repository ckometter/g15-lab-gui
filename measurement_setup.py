"""The Measurement setup: the sample name, the data folder and the channel limits.

These belong to the sample and the cooldown, not to a tab, so they are set in one place:
the dashboard asks for them when it opens from the Device Manager (filled in with the last
values), and again after the Keysight or the uVoltDAQ connects, for that instrument's outputs.
Every tab uses them: the limits (channel_limits.py), the folder files go to
(measurement_data_paths.py) and the sample name, which every data file records together with
the limits it ran with. They are saved in measurement_setup.json next to the code, not in
value_storage, so that a tab saving its own settings cannot overwrite them. A missing or
unreadable file gives -1 V to +1 V for every output, never the instruments' full range.
"""
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import channel_limits as cl
import measurement_data_paths

SETUP_FILENAME = "measurement_setup.json"
CODE_DIR = Path(__file__).resolve().parent
VERSION = 1
ROLE_LABELS = {"top": "top gate", "bottom": "bottom gate", "sample": "sample"}


@dataclass(frozen=True)
class MeasurementSetup:
    sample_name: str = ""
    data_folder: str = ""  # "" means the data folder inside the code folder
    limits: cl.ChannelLimits = field(default_factory=cl.ChannelLimits)

    def __post_init__(self):
        object.__setattr__(self, "sample_name", " ".join(str(self.sample_name or "").split()))
        object.__setattr__(self, "data_folder", str(self.data_folder or "").strip())

    def folder(self, code_dir=None):
        return Path(self.data_folder) if self.data_folder else code_folder(code_dir) / "data"

    def to_dict(self):
        return {"version": VERSION, "sample_name": self.sample_name, "data_folder": self.data_folder,
                "channel_limits": self.limits.to_dict()}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("it holds no table")
        name, folder = data.get("sample_name", ""), data.get("data_folder", "")
        if not isinstance(name, str) or not isinstance(folder, str):
            raise ValueError("the sample name or the data folder is not text")
        return cls(name, folder, cl.ChannelLimits.from_dict(data.get("channel_limits", {})))

    def file_attributes(self):
        """What every data file records about the setup it ran with."""
        return {"sample_name": self.sample_name,
                "channel_limits_json": json.dumps(self.limits.to_dict(), sort_keys=True)}


def code_folder(code_dir=None):
    """The folder of the code, value_storage and measurement_setup.json (CODE_DIR, read when
    called, so tests can point it elsewhere)."""
    return Path(code_dir if code_dir is not None else CODE_DIR)


def setup_path(code_dir=None):
    return code_folder(code_dir) / SETUP_FILENAME


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def limits_from_tab_settings(storage):
    """Channel limits from the tabs' own settings in value_storage, as they were kept until
    26 Nov 2026, and notes on where they came from.

    Each output gets the narrowest window any tab gave it (-1 V to +1 V where none did):
    Dual-Gate's window for the output of each gate, and the Max |V| of Capacitance and
    Transport for every output they wire to an electrode. Their dielectric limits become
    difference limits between the outputs wired to that gate and to the sample. An output
    gets the electrode's name as its label where the two tabs agree on it.
    """
    windows, notes, roles, differences = {}, [], {}, {}

    def narrow(output, low, high, source):
        limit = cl.output_range(output)
        low, high = max(min(low, 0.0), -limit), min(max(high, 0.0), limit)
        if output in windows:
            low, high = max(low, windows[output][0]), min(high, windows[output][1])
        windows[output] = (low, high)
        notes.append(f"{cl.SHORT_NAMES[output]}: {source}")

    dual = storage.get("dual_gate") if isinstance(storage.get("dual_gate"), dict) else {}
    for axis in (1, 2):
        output = dual.get(f"gate_output_{axis}", f"smu:{axis}")
        low, high = _number(dual.get(f"v{axis}_min")), _number(dual.get(f"v{axis}_max"))
        if output in cl.OUTPUTS and low is not None and high is not None:
            narrow(output, low, high, f"Dual-Gate ch{axis} window")
    for tab, title in (("capacitance", "Capacitance"), ("transport", "Transport")):
        settings = storage.get(tab) if isinstance(storage.get(tab), dict) else {}
        wiring = settings.get("wiring") if isinstance(settings.get("wiring"), dict) else {}
        largest = _number(settings.get("max_abs"))
        for role in ("top", "bottom", "sample"):
            output = wiring.get(role)
            if output not in cl.OUTPUTS:
                continue
            roles.setdefault(output, set()).add(ROLE_LABELS[role])
            if largest is not None and largest > 0:
                narrow(output, -largest, largest, f"{title} Max |V| ({ROLE_LABELS[role]})")
        for role, key in (("top", "max_top_sample"), ("bottom", "max_bottom_sample")):
            first, second, value = wiring.get(role), wiring.get("sample"), _number(settings.get(key))
            if first in cl.OUTPUTS and second in cl.OUTPUTS and first != second and value and value > 0:
                limit = cl.DifferenceLimit(first, second, min(value, cl.output_range(first) + cl.output_range(second)))
                if limit.outputs not in differences or limit.max_v < differences[limit.outputs]:
                    differences[limit.outputs] = limit.max_v
                notes.append(f"{limit.pair_text()}: {title} {ROLE_LABELS[role]} dielectric limit")
    labels = {}
    for output, names in roles.items():
        if len(names) == 1:
            labels[output] = next(iter(names))
        else:
            notes.append(f"{cl.SHORT_NAMES[output]} is wired as {' and as '.join(sorted(names))} in different tabs, "
                         "so it has no label")
    limits = cl.ChannelLimits(windows, labels, [cl.DifferenceLimit(a, b, v) for (a, b), v in differences.items()])
    return limits, notes


def load_setup(code_dir=None):
    """(setup, note): the saved setup; on the first start without one, the limits the tabs kept
    in value_storage; otherwise -1 V to +1 V for every output. The note says which."""
    code_dir = code_folder(code_dir)
    path = setup_path(code_dir)
    if path.exists():
        try:
            return MeasurementSetup.from_dict(json.loads(path.read_text(encoding="utf-8"))), ""
        except (OSError, ValueError) as exc:
            return MeasurementSetup(), (f"{SETUP_FILENAME} could not be read ({exc}), so every output starts "
                                        "at -1 V to +1 V. Check every limit before you measure.")
    try:
        storage = json.loads((Path(code_dir) / "value_storage").read_text(encoding="utf-8"))
        if not isinstance(storage, dict):
            raise ValueError("no table")
    except (OSError, ValueError):
        return MeasurementSetup(), "No setup saved yet, so every output starts at -1 V to +1 V."
    limits, notes = limits_from_tab_settings(storage)
    names = {str((storage.get(tab) or {}).get("sample_name") or "").strip()
             for tab in ("capacitance", "transport") if isinstance(storage.get(tab), dict)} - {""}
    note = ("First start with the Measurement setup: the limits below come from the tabs' own settings"
            + (" (" + "; ".join(notes) + ")" if notes else "")
            + ". Outputs without one start at -1 V to +1 V. Check them before you measure.")
    return MeasurementSetup(sample_name=names.pop() if len(names) == 1 else "", limits=limits), note


def save_setup(setup, code_dir=None):
    """Write the file in one piece (a new file, then a rename), so a crash cannot leave half of it."""
    path = setup_path(code_dir)
    text = json.dumps(setup.to_dict(), indent=2, ensure_ascii=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".measurement_setup.",
                                     suffix=".tmp", delete=False) as handle:
        handle.write(text)
        temporary = handle.name
    os.replace(temporary, path)


# -- the setup in use ---------------------------------------------------------------
_current = None


def current():
    """The setup in use, or None until the dashboard applies one (tests, scripts)."""
    return _current


def limits():
    """The channel limits in effect; without a setup only the instrument ranges."""
    return _current.limits if _current is not None else cl.ChannelLimits.instrument_ranges()


def sample_name():
    return _current.sample_name if _current is not None else ""


def require_confirmed(outputs):
    """Refuse a run on outputs whose instrument's limits are not confirmed since it connected."""
    guard = cl.guard()
    if guard is None:
        return
    missing = [instrument for instrument in cl.INSTRUMENTS
               if instrument in {cl.instrument_of(output) for output in outputs} and not guard.is_confirmed(instrument)]
    if missing:
        names = " and the ".join(cl.INSTRUMENT_NAMES[instrument] for instrument in missing)
        raise RuntimeError(f"The channel limits of the {names} are not confirmed yet. Confirm them in the "
                           "Measurement setup first; until then its outputs only move toward 0 V.")


def snapshot():
    """The setup to record with a run that starts now (immutable)."""
    return _current if _current is not None else MeasurementSetup(limits=cl.ChannelLimits.instrument_ranges())


def apply(setup):
    """Use this setup everywhere from now on: limits for the tabs and the drivers, the data folder."""
    global _current
    _current = setup
    measurement_data_paths.set_data_folder(setup.data_folder or None)
    guard = cl.guard()
    if guard is not None:
        guard.set_limits(setup.limits)


def reset():
    """Back to no setup (tests)."""
    global _current
    _current = None
    measurement_data_paths.set_data_folder(None)
