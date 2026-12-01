"""Sweep variables: named linear combinations of the outputs, set once in the Measurement setup.

    n0 = 0.7111·CH1 + 1.2889·CH2          p0 = 0.7111·CH1 − 1.2889·CH2

Every tab sweeps and holds these, and each output is a variable of its own as well (CH1, CH2,
DAC0 ... DAC3). A sweep sets some variables: its axes, and the ones it holds at a value. The
voltages of the outputs they use then follow by solving those equations, so the variables set
together must be independent and exactly as many as the outputs they use. They need not be
orthogonal. "Sweep n0" alone does not say where two gates go; "sweep n0, hold p0 at 0.3" does,
and so does "sweep n0, hold CH2 at 0 V". Outputs that no set variable uses stay where they are.

Until 27 Nov 2026 each tab had its own coordinates: the Dual-Gate matrix, B/V's control
variable, the maps' virtual gates (which applied the Dual-Gate matrix the wrong way round) and
the asymmetry delta of Capacitance and Transport. The Dual-Gate matrix became the first
variables (variables_from_tab_settings).
"""
import math
from dataclasses import dataclass

import numpy as np

import channel_limits as cl

# Axes some tabs sweep that are not outputs: no variable may take their names.
OTHER_AXES = ("B", "position X", "position Y")
# Earlier names of outputs: the maps called Keysight CH1 and CH2 "V1" and "V2".
OUTPUT_ALIASES = {"V1": "smu:1", "V2": "smu:2"}
MAX_NAME_LENGTH = 32
COEFFICIENT_LIMIT = 100.0  # as the Dual-Gate matrix fields, which show a variable's coefficients
COEFFICIENT_DECIMALS = 4
VALUE_LIMIT = 1000.0  # a held value's field
FORBIDDEN_CHARACTERS = "=,;:|"
DEPENDENCE_TOLERANCE = 1e-9  # smallest / largest singular value: below it the variables depend on each other


class VariableError(ValueError):
    """A variable, or a set of variables a sweep sets, that cannot work."""


def output_of(name):
    """The output a name means ('CH1', 'smu:1', 'V1'), or None."""
    if name in cl.OUTPUTS:
        return name
    text = str(name).strip()
    for output in cl.OUTPUTS:
        if text.casefold() == cl.SHORT_NAMES[output].casefold():
            return output
    return OUTPUT_ALIASES.get(text)


def _join(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def output_list(outputs):
    return _join(cl.SHORT_NAMES[output] for output in outputs)


def check_name(name):
    """The name, stripped of outer spaces; raises VariableError when no variable may have it."""
    if not isinstance(name, str):
        raise VariableError("A variable's name must be text.")
    name = " ".join(name.split())
    if not name:
        raise VariableError("Every variable needs a name.")
    if len(name) > MAX_NAME_LENGTH:
        raise VariableError(f"{name[:MAX_NAME_LENGTH]}…: a name has at most {MAX_NAME_LENGTH} characters.")
    bad = sorted({character for character in name if character in FORBIDDEN_CHARACTERS})
    if bad:
        raise VariableError(f"{name}: a name cannot contain {' '.join(bad)}.")
    if output_of(name) is not None:
        raise VariableError(f"{name} is the name of an output; give the variable another name.")
    if name.casefold() in {axis.casefold() for axis in OTHER_AXES}:
        raise VariableError(f"{name} is the name of another sweep axis; give the variable another name.")
    return name


def format_number(value):
    """A coefficient with its decimals and no trailing zeros: 1.2889, 0.5, 2."""
    text = f"{value:.{COEFFICIENT_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


@dataclass(frozen=True)
class Variable:
    """name = sum of coefficient × output voltage, over the outputs with a coefficient."""
    name: str
    coefficients: tuple  # ((output, coefficient), ...) in cl.OUTPUTS order, none of them 0

    @classmethod
    def define(cls, name, coefficients):
        """A variable of the Measurement setup; raises VariableError naming what is wrong."""
        name = check_name(name)
        terms = []
        for output, value in dict(coefficients).items():
            if output not in cl.OUTPUTS:
                raise VariableError(f"{name}: there is no output {output!r}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise VariableError(f"{name}: the coefficient of {cl.SHORT_NAMES[output]} must be a finite number.")
            value = float(value)
            if abs(value) > COEFFICIENT_LIMIT:
                raise VariableError(f"{name}: the coefficient of {cl.SHORT_NAMES[output]} must be within "
                                    f"±{COEFFICIENT_LIMIT:g}.")
            if round(value, COEFFICIENT_DECIMALS) != value:
                # The Dual-Gate matrix fields hold 4 decimals and its sweep uses what they hold.
                raise VariableError(f"{name}: the coefficient of {cl.SHORT_NAMES[output]} has more than "
                                    f"{COEFFICIENT_DECIMALS} decimals.")
            if value != 0.0:
                terms.append((output, value))
        if not terms:
            raise VariableError(f"{name} needs at least one output with a coefficient other than 0.")
        return cls(name, tuple(sorted(terms, key=lambda term: cl.OUTPUTS.index(term[0]))))

    @classmethod
    def of_output(cls, output):
        """The output itself: CH1 = 1·CH1."""
        return cls(cl.SHORT_NAMES[output], ((output, 1.0),))

    @property
    def outputs(self):
        return tuple(output for output, _value in self.coefficients)

    @property
    def is_output(self):
        return (len(self.coefficients) == 1 and self.coefficients[0][1] == 1.0
                and self.name == cl.SHORT_NAMES[self.coefficients[0][0]])

    def coefficient(self, output):
        return dict(self.coefficients).get(output, 0.0)

    def value(self, voltages):
        """The variable at these output voltages ({output: V or array})."""
        return sum(value * np.asarray(voltages[output], dtype=float) for output, value in self.coefficients)

    def formula(self, ascii=False):
        """'0.7111·CH1 + 1.2889·CH2' ('0.7111*CH1 + 1.2889*CH2' with ascii)."""
        times, minus = ("*", "-") if ascii else ("·", "−")
        parts = []
        for index, (output, value) in enumerate(self.coefficients):
            name = cl.SHORT_NAMES[output]
            size = abs(value)
            term = name if size == 1.0 else f"{format_number(size)}{times}{name}"
            if index == 0:
                parts.append(f"{minus}{term}" if value < 0 else term)
            else:
                parts.append(f" {minus} {term}" if value < 0 else f" + {term}")
        return "".join(parts)

    def text(self, ascii=False):
        return f"{self.name} = {self.formula(ascii)}"

    def to_dict(self):
        return {"name": self.name, "coefficients": {output: value for output, value in self.coefficients}}


class Variables:
    """The Measurement setup's sweep variables, in the order they are listed there."""

    def __init__(self, variables=()):
        variables = tuple(variables)
        seen = set()
        for variable in variables:
            if not isinstance(variable, Variable) or variable.is_output:
                raise VariableError("The sweep variables must be defined variables, not outputs.")
            key = variable.name.casefold()
            if key in seen:
                raise VariableError(f"Two variables are called {variable.name}.")
            seen.add(key)
        self.user = variables

    def __iter__(self):
        return iter(self.user)

    def __len__(self):
        return len(self.user)

    def __eq__(self, other):
        return isinstance(other, Variables) and self.user == other.user

    def __hash__(self):
        return hash(self.user)

    def __repr__(self):
        return f"Variables({list(self.user)!r})"

    def names(self):
        return tuple(variable.name for variable in self.user)

    def get(self, name):
        """The variable called name: one of the setup's, or an output (CH1, smu:1, or V1 as the
        maps called it); None when there is none."""
        if isinstance(name, str):
            for variable in self.user:
                if variable.name == name:
                    return variable
            for variable in self.user:
                if variable.name.casefold() == " ".join(name.split()).casefold():
                    return variable
        output = output_of(name)
        return Variable.of_output(output) if output is not None else None

    def require(self, name):
        variable = self.get(name)
        if variable is None:
            raise VariableError(f"{name} is not a sweep variable of the Measurement setup.")
        return variable

    def choices(self, outputs=None):
        """The names a tab driving these outputs offers (all outputs when None): the setup's
        variables over them, then the outputs themselves."""
        outputs = tuple(cl.OUTPUTS if outputs is None else outputs)
        names = [variable.name for variable in self.user if set(variable.outputs) <= set(outputs)]
        return names + [cl.SHORT_NAMES[output] for output in cl.OUTPUTS if output in outputs]

    def text(self, ascii=False):
        return "; ".join(variable.text(ascii) for variable in self.user)

    def to_list(self):
        return [variable.to_dict() for variable in self.user]

    @classmethod
    def from_list(cls, data):
        if not isinstance(data, list):
            raise VariableError("the sweep variables are not a list")
        variables = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("coefficients"), dict):
                raise VariableError("a sweep variable has no name and coefficients")
            variables.append(Variable.define(item.get("name"), item["coefficients"]))
        return cls(variables)


# -- solving ------------------------------------------------------------------------------
def used_outputs(variables):
    """The outputs these variables use, in cl.OUTPUTS order."""
    used = {output for variable in variables for output in variable.outputs}
    return tuple(output for output in cl.OUTPUTS if output in used)


def _matrix(rows, outputs):
    return np.array([[row.coefficient(output) for output in outputs] for row in rows], dtype=float)


def independent(rows, outputs=None):
    """True when no one of these variables is a combination of the others."""
    rows = list(rows)
    if not rows:
        return True
    outputs = used_outputs(rows) if outputs is None else outputs
    if len(rows) > len(outputs):
        return False
    singular = np.linalg.svd(_matrix(rows, outputs), compute_uv=False)
    return bool(singular[-1] > DEPENDENCE_TOLERANCE * singular[0])


def problem(variables, names, required=()):
    """Why setting these variables (names) cannot fix their outputs and ``required``, or ''."""
    try:
        _rows_for(variables, names, required)
    except VariableError as exc:
        return str(exc)
    return ""


def missing(variables, names, required=()):
    """How many more variables must be set: the outputs used (and required) minus the variables."""
    rows = [variables.get(name) for name in names]
    rows = [row for row in rows if row is not None]
    outputs = set(used_outputs(rows)) | set(required)
    return len(outputs) - len(rows)


def _rows_for(variables, names, required=()):
    rows, seen = [], set()
    for name in names:
        variable = variables.require(name)
        if variable.name in seen:
            raise VariableError(f"{variable.name} is set twice.")
        seen.add(variable.name)
        rows.append(variable)
    outputs = tuple(output for output in cl.OUTPUTS if output in set(used_outputs(rows)) | set(required))
    if not rows:
        if outputs:
            raise VariableError(f"{output_list(outputs)} must be set: sweep or hold a variable over "
                                f"{'it' if len(outputs) == 1 else 'them'}.")
        return rows, outputs
    set_names = _join(row.name for row in rows)
    count, needed = len(rows), len(outputs)
    if count < needed:
        more = needed - count
        uses = "uses" if count == 1 else "use"
        must = (f"{output_list(outputs)} must all be set" if set(required) - set(used_outputs(rows))
                else f"{set_names} {uses} {output_list(outputs)}")
        raise VariableError(f"{must}, so {'one more variable' if more == 1 else f'{more} more variables'} over "
                            f"{'it' if needed == 1 else 'them'} must be held at a value.")
    if count > needed:
        raise VariableError(f"{set_names} are {count} variables for {needed} output"
                            f"{'s' if needed > 1 else ''} ({output_list(outputs)}); set at most {needed} of them.")
    if not independent(rows, outputs):
        raise VariableError(f"{set_names} depend on each other, so they do not fix {output_list(outputs)}. "
                            "Hold another variable instead.")
    return rows, outputs


def solve(variables, settings, required=()):
    """{output: values}: the voltages of the outputs the set variables use, and ``required``.

    settings: [(name, values)], each a variable's value or values (numbers or arrays, which
    broadcast together). Raises VariableError when a name is unknown or set twice, or when the
    variables do not fix their outputs: fewer than the outputs, more, or dependent.
    """
    settings = list(settings)
    rows, outputs = _rows_for(variables, [name for name, _values in settings], required)
    if not rows:
        return {}
    values = np.broadcast_arrays(*[np.asarray(values, dtype=float) for _name, values in settings])
    if not all(np.isfinite(array).all() for array in values):
        raise VariableError("Every value of a sweep variable must be finite.")
    shape = values[0].shape
    stacked = np.stack([array.reshape(-1) for array in values])
    solution = np.linalg.solve(_matrix(rows, outputs), stacked)
    return {output: solution[index].reshape(shape) for index, output in enumerate(outputs)}


def hold_candidates(variables, set_names, allowed):
    """Names a sweep could also hold, best first: the setup's variables over outputs already
    used, the used outputs themselves, then the other variables and outputs it may drive."""
    rows = [variables.get(name) for name in set_names]
    used = set(used_outputs([row for row in rows if row is not None]))
    taken = {row.name for row in rows if row is not None}
    allowed = set(allowed)
    ranked = []
    for name in variables.choices(tuple(output for output in cl.OUTPUTS if output in allowed)):
        variable = variables.get(name)
        if variable.name in taken:
            continue
        inside = set(variable.outputs) <= used if used else False
        rank = (0 if inside else 2) + (1 if variable.is_output else 0)
        ranked.append((rank, len(ranked), variable.name))
    return [name for _rank, _index, name in sorted(ranked)]


def suggest_holds(variables, axes, holds, allowed, required=()):
    """Names to hold as well, so that the axes and holds fix their outputs (and ``required``);
    as few as needed, best candidates first. [] when nothing helps."""
    names = list(axes) + list(holds)
    added = []
    while missing(variables, names, required) > 0:
        before = missing(variables, names, required)
        for candidate in hold_candidates(variables, names, allowed):
            trial = names + [candidate]
            rows = [variables.get(name) for name in trial]
            if None in rows or not independent(rows):
                continue
            if missing(variables, trial, required) < before:
                names.append(candidate)
                added.append(candidate)
                break
        else:
            break
    return added


# -- the variables before the Measurement setup had them ------------------------------------
def _number(value, default):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return float(value)


def variables_from_tab_settings(storage):
    """(Variables, notes): the Dual-Gate tab's matrix as the first variables, with its names,
    over the outputs that drove its gates, as value_storage kept them until 27 Nov 2026."""
    storage = storage if isinstance(storage, dict) else {}
    dual = storage.get("dual_gate") if isinstance(storage.get("dual_gate"), dict) else {}
    shared = storage.get("shared") if isinstance(storage.get("shared"), dict) else {}

    def pick(key, default):
        return shared.get(key, dual.get(key, default))

    outputs = [dual.get(f"gate_output_{axis}", f"smu:{axis}") for axis in (1, 2)]
    if any(output not in cl.OUTPUTS for output in outputs) or outputs[0] == outputs[1]:
        outputs = ["smu:1", "smu:2"]
    rows = ((pick("c1_name", "Vc1"), "Vc1", pick("coeff_a", 1.0), pick("coeff_b", 0.0), 1.0, 0.0),
            (pick("c2_name", "Vc2"), "Vc2", pick("coeff_c", 0.0), pick("coeff_d", 1.0), 0.0, 1.0))
    variables, notes = [], []
    for name, fallback, first, second, first_default, second_default in rows:
        try:
            name = check_name(name)
        except VariableError:
            name = fallback
        if any(name.casefold() == variable.name.casefold() for variable in variables):
            name = fallback if fallback.casefold() != name.casefold() else fallback + " 2"
        coefficients = {outputs[0]: _number(first, first_default), outputs[1]: _number(second, second_default)}
        try:
            variables.append(Variable.define(name, coefficients))
        except VariableError:
            continue  # all zero, or beyond the fields: no variable
    result = Variables(variables)
    if result:
        notes.append(f"{_join(result.names())} come{'s' if len(result) == 1 else ''} from the Dual-Gate tab's "
                     f"matrix: {result.text()}")
    density = [title for key, title in (("capacitance", "Capacitance"), ("transport", "Transport"))
               if isinstance(storage.get(key), dict) and storage[key].get("coordinate_mode") == "density"]
    if density:
        notes.append(f"{_join(density)} swept n0 and p0 of their own (with the asymmetry delta); those are "
                     "not carried over. Add them here if you sweep them")
    return result, notes
