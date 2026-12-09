"""The Measurement setup: the sample name, the data folder, the channel limits, how each output
ramps, the sweep variables, how far and fast a sweep may take the magnet's field and the scanner's
µm per V (scanner_frame.ScannerCalibration).

These belong to the sample and the cooldown, not to a tab, so they are set in one place:
the dashboard asks for them when it opens from the Device Manager (filled in with the last
values), and again after the Keysight or the uVoltDAQ connects, for that instrument's outputs.
Every tab uses them: the limits (channel_limits.py), the folder files go to
(measurement_data_paths.py), the sweep variables its axes and held values are made of
(sweep_variables.py) and the sample name, which every data file records together with the
limits and variables it ran with. They are saved in measurement_setup.json next to the code, not in
value_storage, so that a tab saving its own settings cannot overwrite them. A missing or
unreadable file gives -1 V to +1 V for every output, never the instruments' full range.
"""
import json
import math
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import channel_limits as cl
import measurement_data_paths
import sweep_variables as sv
from scanner_frame import ScannerCalibration
from gate_safety import (DEFAULT_GATE_RAMP_RATE_V_PER_S, GATE_CURRENT_COMPLIANCE_A,
                         validate_current_compliance)

SETUP_FILENAME = "measurement_setup.json"
CODE_DIR = Path(__file__).resolve().parent
# 2: with the sweep variables, 3: with the ramp rates and current limits (27 Nov 2026), 4: with the
# magnet's field window and ramp rate (2 Dec 2026), 5: with the scanner's µm per V (6 Dec 2026)
VERSION = 5
RAMP_RATE_RANGE_V_PER_S = (1e-4, 10.0)
KEYSIGHT_OUTPUTS = ("smu:1", "smu:2")
# The magnet (drivers/oxford_magnet.py): ±15 T, at most 1.05 T/min (OxfordMagnet.MAX_SWEEP_RATE_LOW_B).
MAGNET_RANGE_T = 15.0
FIELD_RATE_RANGE_T_PER_MIN = (1e-3, 1.05)
# Until the setup says otherwise: B within ±1 T, at 0.5 T/min (the retired B/V Sweep tab's default rate).
DEFAULT_MAX_FIELD_T = 1.0
DEFAULT_FIELD_RATE_T_PER_MIN = 0.5


@dataclass(frozen=True)
class MagnetSettings:
    """How far and how fast a tab may take the magnet's field when B is one of its axes
    (Capacitance and Transport, since 2 Dec 2026): |B| at most ``max_field`` (T), ramped at
    ``ramp_rate`` (T/min). Every field of a sweep is checked against it before anything moves."""
    max_field: float = DEFAULT_MAX_FIELD_T
    ramp_rate: float = DEFAULT_FIELD_RATE_T_PER_MIN

    def __post_init__(self):
        for name, value in (("field window", self.max_field), ("field ramp rate", self.ramp_rate)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"the magnet's {name} must be a number")
        if not 0.0 <= float(self.max_field) <= MAGNET_RANGE_T:
            raise ValueError(f"the magnet's field window must be 0 to {MAGNET_RANGE_T:g} T")
        low, high = FIELD_RATE_RANGE_T_PER_MIN
        if not low <= float(self.ramp_rate) <= high:
            raise ValueError(f"the magnet's ramp rate must be {low:g} to {high:g} T/min")
        object.__setattr__(self, "max_field", float(self.max_field))
        object.__setattr__(self, "ramp_rate", float(self.ramp_rate))

    def check(self, fields, context="Sweep"):
        """Raise ValueError if a field is not finite or outside ±max_field; nothing is clipped."""
        for value in np.asarray(fields, dtype=float).ravel():
            if not math.isfinite(value) or abs(value) > self.max_field + 1e-9:
                raise ValueError(f"{context}: B would reach {value:g} T, outside the magnet's ±{self.max_field:g} T "
                                 "window of the Measurement setup. Nothing was moved.")

    def to_dict(self):
        return {"max_field_T": self.max_field, "ramp_rate_T_per_min": self.ramp_rate}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("the magnet settings are not a table")
        return cls(data.get("max_field_T", DEFAULT_MAX_FIELD_T),
                   data.get("ramp_rate_T_per_min", DEFAULT_FIELD_RATE_T_PER_MIN))


@dataclass(frozen=True)
class OutputSettings:
    """How every tab and the Gates panel move each output: its ramp rate (V/s) and, for a Keysight
    channel, its current limit (A). Until 27 Nov 2026 the Dual-Gate tab kept both for its two
    gates, and Capacitance and Transport a DAC ramp rate of their own."""
    ramp_rates: tuple = ()      # ((output, V/s), ...): outputs left out ramp at the default
    current_limits: tuple = ()  # (("smu:1", A), ("smu:2", A)): left out, the gate default

    def __post_init__(self):
        rates, limits = dict(self.ramp_rates), dict(self.current_limits)
        for output, rate in rates.items():
            if output not in cl.OUTPUTS:
                raise ValueError(f"there is no output {output!r}")
            low, high = RAMP_RATE_RANGE_V_PER_S
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not low <= float(rate) <= high:
                raise ValueError(f"the ramp rate of {cl.SHORT_NAMES[output]} must be {low:g} to {high:g} V/s")
        for output, limit in limits.items():
            if output not in KEYSIGHT_OUTPUTS:
                raise ValueError(f"only Keysight CH1 and CH2 have a current limit, not {output!r}")
            if isinstance(limit, bool) or not isinstance(limit, (int, float)):
                raise ValueError(f"the current limit of {cl.SHORT_NAMES[output]} must be a number")
            validate_current_compliance(limit)
        # Only what differs from the defaults, so that equal settings compare equal.
        object.__setattr__(self, "ramp_rates", tuple(
            (output, float(rates[output])) for output in cl.OUTPUTS
            if output in rates and not math.isclose(float(rates[output]), DEFAULT_GATE_RAMP_RATE_V_PER_S,
                                                    rel_tol=1e-9, abs_tol=0)))
        object.__setattr__(self, "current_limits", tuple(
            (output, float(limits[output])) for output in KEYSIGHT_OUTPUTS
            if output in limits and not math.isclose(float(limits[output]), GATE_CURRENT_COMPLIANCE_A,
                                                     rel_tol=1e-9, abs_tol=0)))

    def ramp_rate(self, output):
        return dict(self.ramp_rates).get(output, DEFAULT_GATE_RAMP_RATE_V_PER_S)

    def current_limit(self, output):
        return dict(self.current_limits).get(output, GATE_CURRENT_COMPLIANCE_A)

    def to_dict(self):
        return {"ramp_rates": dict(self.ramp_rates), "current_limits": dict(self.current_limits)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("the output settings are not a table")
        rates, limits = data.get("ramp_rates", {}), data.get("current_limits", {})
        if not isinstance(rates, dict) or not isinstance(limits, dict):
            raise ValueError("the ramp rates or current limits are not tables")
        return cls(tuple(rates.items()), tuple(limits.items()))
ROLE_LABELS = {"top": "top gate", "bottom": "bottom gate", "sample": "sample"}


@dataclass(frozen=True)
class MeasurementSetup:
    sample_name: str = ""
    data_folder: str = ""  # "" means the data folder inside the code folder
    limits: cl.ChannelLimits = field(default_factory=cl.ChannelLimits)
    variables: sv.Variables = field(default_factory=sv.Variables)
    outputs: OutputSettings = field(default_factory=OutputSettings)
    magnet: MagnetSettings = field(default_factory=MagnetSettings)
    scanner: ScannerCalibration = field(default_factory=ScannerCalibration)

    def __post_init__(self):
        object.__setattr__(self, "sample_name", " ".join(str(self.sample_name or "").split()))
        object.__setattr__(self, "data_folder", str(self.data_folder or "").strip())

    def folder(self, code_dir=None):
        return Path(self.data_folder) if self.data_folder else code_folder(code_dir) / "data"

    def to_dict(self):
        return {"version": VERSION, "sample_name": self.sample_name, "data_folder": self.data_folder,
                "channel_limits": self.limits.to_dict(), "sweep_variables": self.variables.to_list(),
                "output_settings": self.outputs.to_dict(), "magnet": self.magnet.to_dict(),
                "scanner": self.scanner.to_dict()}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("it holds no table")
        name, folder = data.get("sample_name", ""), data.get("data_folder", "")
        if not isinstance(name, str) or not isinstance(folder, str):
            raise ValueError("the sample name or the data folder is not text")
        return cls(name, folder, cl.ChannelLimits.from_dict(data.get("channel_limits", {})),
                   sv.Variables.from_list(data.get("sweep_variables", [])),
                   OutputSettings.from_dict(data.get("output_settings", {})),
                   MagnetSettings.from_dict(data.get("magnet", {})),
                   ScannerCalibration.from_dict(data.get("scanner", {})))

    def file_attributes(self):
        """What every data file records about the setup it ran with."""
        return {"sample_name": self.sample_name,
                "channel_limits_json": json.dumps(self.limits.to_dict(), sort_keys=True),
                "sweep_variables_json": json.dumps(self.variables.to_list()),
                "output_settings_json": json.dumps(self.outputs.to_dict(), sort_keys=True),
                "magnet_settings_json": json.dumps(self.magnet.to_dict(), sort_keys=True),
                # The scanner's µm per V, {} for none (positions then in V); since 6 Dec 2026.
                "scanner_calibration_json": json.dumps(self.scanner.to_dict(), sort_keys=True)}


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


def output_settings_from_tab_settings(storage):
    """(OutputSettings, notes): the ramp rates the tabs kept in value_storage until 27 Nov 2026:
    Dual-Gate's ramp rate of each gate for the output driving it; Capacitance's and Transport's DAC
    ramp rate for the DAC outputs they wired to an electrode (where Dual-Gate gave none).

    Never a current limit. The tabs stored the Keysight's, but the program never applied a stored
    one: every start began at the 100 nA gate default. Taking them over on 29 Nov 2026 put Keysight
    CH2 at 5 mA, 50 000 times that, until the limits were set to 10 nA on 30 Nov."""
    storage = storage if isinstance(storage, dict) else {}
    dual = storage.get("dual_gate") if isinstance(storage.get("dual_gate"), dict) else {}
    rates, notes = {}, []
    low, high = RAMP_RATE_RANGE_V_PER_S
    for axis in (1, 2):
        output = dual.get(f"gate_output_{axis}", f"smu:{axis}")
        rate = _number(dual.get(f"ramprate{axis}"))
        if output in cl.OUTPUTS and rate is not None and low <= rate <= high:
            rates[output] = rate
            notes.append(f"{cl.SHORT_NAMES[output]} ramps at {rate:g} V/s (Dual-Gate)")
    for tab, title in (("capacitance", "Capacitance"), ("transport", "Transport")):
        settings = storage.get(tab) if isinstance(storage.get(tab), dict) else {}
        wiring = settings.get("wiring") if isinstance(settings.get("wiring"), dict) else {}
        rate = _number(settings.get("dac_ramp_rate"))
        if rate is None or not low <= rate <= high:
            continue
        for output in wiring.values():
            if isinstance(output, str) and output.startswith("dac:") and output in cl.OUTPUTS and output not in rates:
                rates[output] = rate
                notes.append(f"{cl.SHORT_NAMES[output]} ramps at {rate:g} V/s ({title})")
    return OutputSettings(tuple(rates.items())), notes


def _storage(code_dir):
    """value_storage as a table, or None."""
    try:
        storage = json.loads((Path(code_dir) / "value_storage").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return storage if isinstance(storage, dict) else None


def _variable_note(notes):
    return ". ".join(notes) + "." if notes else ""


def load_setup(code_dir=None):
    """(setup, note): the saved setup; on the first start without one, the limits the tabs kept
    in value_storage and the Dual-Gate matrix as the sweep variables; otherwise -1 V to +1 V for
    every output and no variables. The note says which."""
    code_dir = code_folder(code_dir)
    path = setup_path(code_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            setup = MeasurementSetup.from_dict(data)
        except (OSError, ValueError) as exc:
            return MeasurementSetup(), (f"{SETUP_FILENAME} could not be read ({exc}), so every output starts "
                                        "at -1 V to +1 V and there are no sweep variables. Check every limit "
                                        "before you measure.")
        storage, notes = None, []
        if "sweep_variables" not in data:
            # Saved before the setup held the sweep variables: they come from the Dual-Gate matrix.
            storage = _storage(code_dir) or {}
            variables, variable_notes = sv.variables_from_tab_settings(storage)
            setup = replace(setup, variables=variables)
            notes.append("The Measurement setup now holds the sweep variables, which every tab sweeps and holds. "
                         + (_variable_note(variable_notes) if variable_notes
                            else "There are none yet: add the ones you sweep."))
        if "output_settings" not in data:
            # Saved before the setup held the ramp rates and current limits: the tabs' own.
            storage = _storage(code_dir) or {} if storage is None else storage
            outputs, output_notes = output_settings_from_tab_settings(storage)
            setup = replace(setup, outputs=outputs)
            notes.append("It also holds each output's ramp rate, which the tabs kept until now"
                         + (": " + "; ".join(output_notes) if output_notes else "")
                         + ", and the current limits of Keysight CH1 and CH2, which start at "
                         f"{GATE_CURRENT_COMPLIANCE_A * 1e9:g} nA.")
        if "magnet" not in data:
            # Saved before B could be an axis of Capacitance and Transport: the safe defaults.
            notes.append("The Measurement setup now also holds how far and how fast Capacitance and Transport "
                         f"may take the magnet's field when B is an axis: ±{DEFAULT_MAX_FIELD_T:g} T at "
                         f"{DEFAULT_FIELD_RATE_T_PER_MIN:g} T/min to start with.")
        if "scanner" not in data:
            # Saved before the scanner had a calibration: none, so its positions stay in volts.
            notes.append("It also holds the scanner's µm per V now. There is none yet, so scanner positions "
                         "stay in volts; set it under Scanner, or with Calibrate in the Dashboard.")
        if not notes:
            return setup, ""
        return setup, " ".join(notes) + " Check them before you measure."
    storage = _storage(code_dir)
    if storage is None:
        return MeasurementSetup(), ("No setup saved yet, so every output starts at -1 V to +1 V and there "
                                    "are no sweep variables.")
    limits, notes = limits_from_tab_settings(storage)
    variables, variable_notes = sv.variables_from_tab_settings(storage)
    outputs, _output_notes = output_settings_from_tab_settings(storage)
    names = {str((storage.get(tab) or {}).get("sample_name") or "").strip()
             for tab in ("capacitance", "transport") if isinstance(storage.get(tab), dict)} - {""}
    note = ("First start with the Measurement setup: the limits below come from the tabs' own settings"
            + (" (" + "; ".join(notes) + ")" if notes else "")
            + ". Outputs without one start at -1 V to +1 V. "
            + (_variable_note(variable_notes) + " " if variable_notes else "")
            + "Check them before you measure.")
    return MeasurementSetup(sample_name=names.pop() if len(names) == 1 else "", limits=limits,
                            variables=variables, outputs=outputs), note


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


def variables():
    """The sweep variables in effect; without a setup none, so only the outputs themselves."""
    return _current.variables if _current is not None else sv.Variables()


def ramp_rate(output):
    """The ramp rate (V/s) of an output: the setup's, or the gate default without one."""
    return _current.outputs.ramp_rate(output) if _current is not None else DEFAULT_GATE_RAMP_RATE_V_PER_S


def ramp_rates():
    """{output: V/s} for every output, as a run records them at Begin."""
    return {output: ramp_rate(output) for output in cl.OUTPUTS}


def current_limit(output):
    """The current limit (A) of a Keysight channel: the setup's, or the gate default."""
    return _current.outputs.current_limit(output) if _current is not None else GATE_CURRENT_COMPLIANCE_A


def magnet():
    """The magnet's field window and ramp rate: the setup's, or the defaults without one."""
    return _current.magnet if _current is not None else MagnetSettings()


def scanner_calibration():
    """The scanner's µm per V (scanner_frame.ScannerCalibration); none without a setup."""
    return _current.scanner if _current is not None else ScannerCalibration()


def apply_output_settings(station):
    """Give the Keysight channels the setup's current limits as their runtime target: the driver
    sets and confirms it before every ramp and output change (enforce_current_compliance)."""
    smu = getattr(station, "smu", None)
    for number in (1, 2):
        channel = getattr(smu, f"ch{number}", None)
        if channel is not None and hasattr(channel, "current_compliance_target"):
            channel.current_compliance_target = current_limit(f"smu:{number}")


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
