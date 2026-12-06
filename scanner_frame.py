"""The scanner's frame: microns per volt, and scans and moves along axes turned by an angle.

The scanner is the ANC300's X (axis 1) and Y (axis 2) DC offsets. Its limits, ramp rates and
increments stay in volts (scanner_safety.py); this module only says which volts a position is.

* ScannerCalibration, set in the Measurement setup (since 6 Dec 2026): µm per V of X and of Y.
  With it, scanner positions, ranges and steps are entered and shown in µm, 0 µm being 0 V;
  without it in volts, as before. It is a straight line: piezo creep and hysteresis are not in it.
* ScanFrame: a scan's own axes, turned by an angle from scanner +X towards +Y about its Start
  point. The scan's coordinates (u along the angle, v at 90° to it) keep the Start point's own X
  and Y, so a scan runs from X start to X end along the angle, and at 0° u and v are the scanner's
  X and Y. With a calibration the turn is made in µm, so the angle is the real one on the sample
  even when X and Y have different factors; without one it is made in volts.

Every scan converts all its points to volts and checks every one with check_targets() before
anything moves; nothing is clipped.
"""
import math
from dataclasses import dataclass, field

import numpy as np

FACTOR_RANGE = (1e-5, 100.0)  # µm per V; typical piezo scanners are 0.05 to 1 µm/V when cold
FACTOR_DECIMALS = 5
ANGLE_LIMIT = 360.0           # degrees, either way
ANGLE_DECIMALS = 2
MICRON = "µm"
AXES = ("x", "y")
AXIS_NUMBERS = {"x": 1, "y": 2}
# The map axes that move the scanner (Vector Map, Scalar Map), and the scanner axis of each.
POSITION_PARAMS = {"position X": "x", "position Y": "y"}
TOLERANCE_V = 1e-9            # targets closer than this to where an axis is do not move it


def _snap(value):
    """cos and sin of whole multiples of 90° exactly: no 6e-17 V of Y on a scan along X."""
    for exact in (-1.0, 0.0, 1.0):
        if abs(value - exact) < 1e-12:
            return exact
    return value


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def normal_angle(degrees):
    """The angle in (-180°, 180°], for labels."""
    angle = math.fmod(float(degrees), 360.0)
    if angle <= -180.0:
        angle += 360.0
    elif angle > 180.0:
        angle -= 360.0
    return 0.0 if angle == 0 else angle


def angle_text(degrees):
    return f"{normal_angle(degrees):g}°"


def validate_angle(degrees):
    if not _number(degrees) or abs(float(degrees)) > ANGLE_LIMIT:
        raise ValueError(f"The scan angle must be a number from -{ANGLE_LIMIT:g}° to {ANGLE_LIMIT:g}°, "
                         f"not {degrees!r}.")
    return float(degrees)


@dataclass(frozen=True)
class ScannerCalibration:
    """µm per V of the scanner's X and Y; both None: no calibration, positions in volts."""
    x_um_per_V: float = None
    y_um_per_V: float = None

    def __post_init__(self):
        values = (self.x_um_per_V, self.y_um_per_V)
        if values == (None, None):
            return
        low, high = FACTOR_RANGE
        for name, value in zip("XY", values):
            if not _number(value) or not low <= float(value) <= high:
                raise ValueError(f"the scanner's {name} calibration must be {low:g} to {high:g} µm/V, "
                                 "for both X and Y, or none for either")
        object.__setattr__(self, "x_um_per_V", float(self.x_um_per_V))
        object.__setattr__(self, "y_um_per_V", float(self.y_um_per_V))

    @property
    def calibrated(self):
        return self.x_um_per_V is not None

    @property
    def unit(self):
        """What scanner positions are entered and shown in: 'µm' or 'V'."""
        return MICRON if self.calibrated else "V"

    def factor(self, axis):
        """µm per V of 'x' or 'y'; 1 without a calibration (the unit is then V)."""
        if not self.calibrated:
            return 1.0
        return self.x_um_per_V if axis == "x" else self.y_um_per_V

    def to_unit(self, axis, volts):
        """Volts of an axis as a position in the unit (µm or V); arrays too."""
        return volts if not self.calibrated else np.multiply(volts, self.factor(axis))

    def to_volts(self, axis, value):
        """A position (µm or V) of an axis as its volts; arrays too."""
        return value if not self.calibrated else np.divide(value, self.factor(axis))

    def to_dict(self):
        if not self.calibrated:
            return {}
        return {"x_um_per_V": self.x_um_per_V, "y_um_per_V": self.y_um_per_V}

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return cls()
        if isinstance(data, ScannerCalibration):
            return data
        if not isinstance(data, dict):
            raise ValueError("the scanner calibration is not a table")
        return cls(data.get("x_um_per_V"), data.get("y_um_per_V"))

    def text(self):
        if not self.calibrated:
            return "none: scanner positions in V"
        if self.x_um_per_V == self.y_um_per_V:
            return f"{self.x_um_per_V:g} µm/V (X and Y)"
        return f"X {self.x_um_per_V:g} µm/V, Y {self.y_um_per_V:g} µm/V"


def convert_positions(values, axis, old, new):
    """Positions of one axis typed for calibration ``old`` (µm or V) for calibration ``new``:
    through volts, so the scanner still goes where it went. A new factor changes the µm shown,
    not the volts: the sample has not moved, only what a volt is known to be."""
    if old == new:
        return values
    return new.to_unit(axis, old.to_volts(axis, values))


def convert_lengths(values, axis, old, new):
    """Sizes, steps and pixel sizes along one axis: 0 µm is 0 V, so they convert like positions."""
    return convert_positions(values, axis, old, new)


@dataclass(frozen=True)
class ScanFrame:
    """A scan's own axes: turned by ``angle`` (degrees, from scanner +X towards +Y) about
    ``start``, the Start point's scanner (X, Y) in the calibration's unit."""
    angle: float = 0.0
    calibration: ScannerCalibration = field(default_factory=ScannerCalibration)
    start: tuple = (0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "angle", validate_angle(self.angle))
        if not isinstance(self.calibration, ScannerCalibration):
            object.__setattr__(self, "calibration", ScannerCalibration.from_dict(self.calibration))
        start = tuple(float(value) for value in self.start)
        if len(start) != 2 or not all(math.isfinite(value) for value in start):
            raise ValueError("The scan's Start point must be two finite numbers.")
        object.__setattr__(self, "start", start)

    @property
    def turned(self):
        """False at 0° (and 360°): the scan's axes are the scanner's."""
        return math.fmod(self.angle, 360.0) != 0.0

    @property
    def unit(self):
        return self.calibration.unit

    def _cos_sin(self):
        radians = math.radians(self.angle)
        return _snap(math.cos(radians)), _snap(math.sin(radians))

    def direction(self, axis):
        """The angle (degrees) of the scan's 'x' or 'y' axis, from scanner +X towards +Y."""
        return normal_angle(self.angle + (90.0 if axis == "y" else 0.0))

    def positions(self, u, v):
        """Scanner (X, Y) of the scan's points (u, v), in the unit (µm or V)."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        if not self.turned:
            return u, v
        cos, sin = self._cos_sin()
        du, dv = u - self.start[0], v - self.start[1]
        return self.start[0] + du * cos - dv * sin, self.start[1] + du * sin + dv * cos

    def volts(self, u, v):
        """Scanner (X, Y) in volts of the scan's points (u, v); arrays broadcast."""
        x, y = self.positions(u, v)
        return self.calibration.to_volts("x", x), self.calibration.to_volts("y", y)

    def scan_coords(self, x_volts, y_volts):
        """The inverse of volts(): the scan's (u, v) of scanner volts."""
        x = np.asarray(self.calibration.to_unit("x", np.asarray(x_volts, dtype=float)), dtype=float)
        y = np.asarray(self.calibration.to_unit("y", np.asarray(y_volts, dtype=float)), dtype=float)
        if not self.turned:
            return x, y
        cos, sin = self._cos_sin()
        dx, dy = x - self.start[0], y - self.start[1]
        return self.start[0] + dx * cos + dy * sin, self.start[1] - dx * sin + dy * cos

    def axis_name(self, axis):
        """'X', or 'X along 30°' on a turned scan (its Y: 'Y along 120°')."""
        name = axis.upper()
        return f"{name} along {angle_text(self.direction(axis))}" if self.turned else name

    def point_text(self, u, v):
        """'X along 30° = 1.5 µm, Y along 120° = 2 µm (scanner 12.2 V, 16.1 V)'."""
        x_volts, y_volts = self.volts(u, v)
        unit = self.unit
        text = f"{self.axis_name('x')} = {float(u):g} {unit}, {self.axis_name('y')} = {float(v):g} {unit}"
        if self.turned or self.calibration.calibrated:
            text += f" (scanner {float(x_volts):.4f} V, {float(y_volts):.4f} V)"
        return text

    def describe(self):
        """For status lines and files: '30° turn about X 2 µm, Y 3 µm; 0.1 µm/V (X and Y)'."""
        unit = self.unit
        if self.turned:
            text = (f"turned {angle_text(self.angle)} about the Start point X {self.start[0]:g} {unit}, "
                    f"Y {self.start[1]:g} {unit}")
        else:
            text = "along the scanner's X and Y"
        return text + f"; calibration {self.calibration.text()}"


def check_targets(x_volts, y_volts, low, high, *, where=None, context="Scan blocked"):
    """Raise ValueError naming the first point whose X or Y output is not finite or outside
    ``low`` to ``high`` V. ``where(axis, index)`` describes that point. Nothing is clipped."""
    for name, values in (("X", x_volts), ("Y", y_volts)):
        if values is None:
            continue
        values = np.asarray(values, dtype=float)
        bad = ~np.isfinite(values) | (values < low) | (values > high)
        if bad.any():
            index = np.unravel_index(int(np.argmax(bad)), values.shape) if values.ndim else ()
            value = float(values[index]) if values.ndim else float(values)
            at = f" at {where(name, index)}" if where is not None else ""
            raise ValueError(f"{context}: scanner {name} would be {value:.4f} V{at}, outside its "
                             f"{low:g} to {high:g} V limits. Nothing was moved.")


class MapScannerPlan:
    """Where a Vector or Scalar Map takes the scanner.

    ``params``: the map's x_param and y_param ('position X', 'position Y', B or a variable), its
    x_start and y_start, ``angle`` (degrees, 0 when missing) and ``scanner_calibration`` (the
    Measurement setup's, {} for none). The values of a position axis are in the calibration's
    unit. ``present``: the scanner's (X, Y) in volts now. At 0° only the swept axes move, as
    before 6 Dec 2026. On a turned scan both move; for an axis no map axis sweeps, the Start
    point then takes its present position, so ``present`` is needed.
    """

    def __init__(self, params, present=None):
        self.x_param, self.y_param = params.get("x_param"), params.get("y_param")
        self.calibration = ScannerCalibration.from_dict(params.get("scanner_calibration") or {})
        angle = validate_angle(params.get("angle", 0.0) or 0.0)
        # The scanner axis -> the map axis ('x' or 'y') that sweeps it.
        self.swept = {}
        for map_axis, param in (("x", self.x_param), ("y", self.y_param)):
            if param in POSITION_PARAMS:
                self.swept.setdefault(POSITION_PARAMS[param], map_axis)
        self.active = bool(self.swept)
        start = []
        for axis in AXES:
            if axis in self.swept:
                start.append(float(params[f"{self.swept[axis]}_start"]))
            elif self.active and math.fmod(angle, 360.0) != 0.0:
                if present is None:
                    raise ValueError("The scanner's present position is needed for a turned map.")
                start.append(float(self.calibration.to_unit(axis, float(present[AXIS_NUMBERS[axis] - 1]))))
            else:
                start.append(0.0)
        self.frame = ScanFrame(angle, self.calibration, tuple(start))
        if self.frame.turned and self.x_param == self.y_param and self.x_param in POSITION_PARAMS:
            raise ValueError(f"{self.x_param} is both map axes; a turned map needs position X and "
                             "position Y at most once each.")

    @staticmethod
    def needs_present(params):
        """True when the plan needs the scanner's present position: a turned map that sweeps one
        scanner axis only (the Start point takes the other from where it is)."""
        swept = {POSITION_PARAMS[params.get(key)] for key in ("x_param", "y_param")
                 if params.get(key) in POSITION_PARAMS}
        angle = params.get("angle", 0.0) or 0.0
        return len(swept) == 1 and _number(angle) and math.fmod(float(angle), 360.0) != 0.0

    @property
    def turned(self):
        return self.active and self.frame.turned

    @property
    def unit(self):
        return self.calibration.unit

    def _scan_values(self, x_value, y_value):
        values = {"x": x_value, "y": y_value}
        return tuple(values[self.swept[axis]] if axis in self.swept else self.frame.start[index]
                     for index, axis in enumerate(AXES))

    def targets(self, x_value, y_value):
        """{scanner axis: V} for the map point (x_value, y_value): at 0° the swept axes only,
        X first; on a turned map both."""
        if not self.active:
            return {}
        u, v = self._scan_values(x_value, y_value)
        x_volts, y_volts = self.frame.volts(u, v)
        if self.frame.turned:
            return {1: float(x_volts), 2: float(y_volts)}
        return {AXIS_NUMBERS[axis]: float(value) for axis, value in (("x", x_volts), ("y", y_volts))
                if axis in self.swept}

    def grids(self, x_values, y_values):
        """(X, Y): the scanner volts at every map point [iy, ix]; None for an axis that stays."""
        if not self.active:
            return None, None
        xs, ys = np.meshgrid(np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float))
        u, v = self._scan_values(xs, ys)
        x_volts, y_volts = self.frame.volts(np.broadcast_to(u, xs.shape), np.broadcast_to(v, xs.shape))
        moving = AXES if self.frame.turned else tuple(self.swept)
        return (np.array(x_volts, dtype=float) if "x" in moving else None,
                np.array(y_volts, dtype=float) if "y" in moving else None)

    def check(self, x_values, y_values, low, high, context="Map blocked"):
        """Every point's scanner X and Y within low to high V; ValueError names the first that is
        not. Returns the grids (X, Y) of volts, None for an axis that stays."""
        x_values = np.atleast_1d(np.asarray(x_values, dtype=float))
        y_values = np.atleast_1d(np.asarray(y_values, dtype=float))
        if not self.active:
            return None, None
        if self.frame.turned:
            def where(_axis, index):
                iy, ix = index
                u, v = self._scan_values(x_values[ix], y_values[iy])
                return f"the point {self.frame.point_text(u, v)}"
            x_grid, y_grid = self.grids(x_values, y_values)
            check_targets(x_grid, y_grid, low, high, where=where, context=context)
            return x_grid, y_grid
        # At 0° every value of a position axis goes to its scanner axis as it is, also when one
        # scanner axis is on both map axes (then it visits both axes' values).
        for map_axis, param, values in (("x", self.x_param, x_values), ("y", self.y_param, y_values)):
            if param in POSITION_PARAMS:
                axis = POSITION_PARAMS[param]
                volts = self.calibration.to_volts(axis, values)
                unit = self.unit
                check_targets(volts if axis == "x" else None, volts if axis == "y" else None, low, high,
                              where=lambda _name, index, values=values, map_axis=map_axis:
                              f"the map's {map_axis.upper()} value {float(values[index]):g} {unit}",
                              context=context)
        return self.grids(x_values, y_values)

    def axis_label(self, param):
        """The plot label of a map axis: 'position X along 30° (µm)', 'B', 'n0' ..."""
        return position_axis_label(param, self.frame.angle if self.active else 0.0, self.unit)

    def file_attributes(self):
        """What a map file records about its scanner axes."""
        return {"scan_angle_deg": self.frame.angle if self.active else 0.0,
                "scanner_unit": self.unit,
                "scan_pivot": list(self.frame.start) if self.turned else [],
                "scan_frame": self.frame.describe() if self.active else "no scanner axis"}


def position_axis_label(param, angle=0.0, unit="V"):
    """A map axis label: 'position X along 30° (µm)', 'position X (µm)'; at 0° in volts
    'position X', as before 6 Dec 2026. Other axes ('B', 'n0') as they are."""
    if param not in POSITION_PARAMS:
        return param
    frame = ScanFrame(angle if _number(angle) and abs(angle) <= ANGLE_LIMIT else 0.0)
    if not frame.turned and unit == "V":
        return param
    name = f"position {frame.axis_name(POSITION_PARAMS[param])}" if frame.turned else param
    return f"{name} ({unit})"


def polar_delta(distance, degrees, calibration):
    """{1: dX, 2: dY} volts of a move ``distance`` (µm or V) towards ``degrees`` from +X towards +Y."""
    if not _number(distance) or not _number(degrees):
        raise ValueError("The distance and direction must be finite numbers.")
    radians = math.radians(float(degrees))
    dx, dy = float(distance) * _snap(math.cos(radians)), float(distance) * _snap(math.sin(radians))
    return {1: float(calibration.to_volts("x", dx)), 2: float(calibration.to_volts("y", dy))}
