"""The axis choosers and the "Hold … at …" rows of the sweep tabs (sweep_variables.py).

A tab's gate axes and held values are names of the Measurement setup's sweep variables, or of
outputs (CH1, DAC0, ...). The setup alone defines what they mean; the tabs only choose. When
the setup changes, every chooser keeps its name and every tab shows what the name means now.
A name the setup no longer has stays shown, so that the tab can say what is wrong with it.
"""
import html
import math

from PyQt6 import QtCore, QtWidgets

import measurement_setup as ms
import sweep_variables as sv
from measurements.setup_window import ERROR_COLOR, hub


def is_gate_axis(name):
    """True for a sweep variable or output, False for B, position X and position Y."""
    return name not in sv.OTHER_AXES


def definitions_text(names, variables=None):
    """'n0 = 0.7111·CH1 + 1.2889·CH2 · p0 = …' for the setup's variables among names."""
    variables = ms.variables() if variables is None else variables
    texts = []
    for name in names:
        variable = variables.get(name)
        if variable is not None and not variable.is_output and variable.text() not in texts:
            texts.append(variable.text())
    return " · ".join(texts)


def fill_combo(combo, choices, current):
    """Put these choices in the combo and keep ``current`` selected, shown even when it is not a
    choice; no signal."""
    with QtCore.QSignalBlocker(combo):
        combo.clear()
        combo.addItems(list(choices))
        if current and combo.findText(current) < 0:
            combo.addItem(current)
        index = combo.findText(current) if current else -1
        combo.setCurrentIndex(index if index >= 0 else (0 if combo.count() else -1))


class VariableCombo(QtWidgets.QComboBox):
    """One axis: the setup's variables over the outputs the tab may drive (``outputs()``), then
    those outputs, between the tab's other axes ``before`` and ``after`` (position X, B, ...)."""

    def __init__(self, outputs, before=(), after=(), parent=None):
        super().__init__(parent)
        self.outputs, self.before, self.after = outputs, tuple(before), tuple(after)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.refresh()
        hub().changed.connect(self.refresh)

    def choices(self):
        try:
            outputs = tuple(self.outputs())
        except Exception:
            outputs = ()
        return list(self.before) + ms.variables().choices(outputs) + list(self.after)

    def refresh(self):
        fill_combo(self, self.choices(), self.currentText())

    def name(self):
        return self.currentText()

    def set_name(self, name):
        """Select name, showing it even when the setup has no such variable."""
        fill_combo(self, self.choices(), str(name))


class HoldRow(QtWidgets.QWidget):
    def __init__(self, panel, name, value):
        super().__init__()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("Hold"))
        self.combo = QtWidgets.QComboBox()
        self.combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo.addItem(name)
        self.combo.setToolTip("A sweep variable or output that stays at this value during the sweep.")
        layout.addWidget(self.combo)
        layout.addWidget(QtWidgets.QLabel("at"))
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(-sv.VALUE_LIMIT, sv.VALUE_LIMIT)
        self.spin.setDecimals(4)
        self.spin.setSingleStep(0.1)
        self.spin.setSuffix(" V")
        self.spin.setKeyboardTracking(False)
        self.spin.setValue(float(value))
        layout.addWidget(self.spin)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.setToolTip("Stop holding this variable.")
        layout.addWidget(self.remove_button)
        layout.addStretch(1)
        self.combo.currentTextChanged.connect(lambda _text: panel.on_row_changed())
        self.spin.valueChanged.connect(lambda _value: panel.on_row_changed())
        self.remove_button.clicked.connect(lambda: panel.remove_row(self))

    def name(self):
        return self.combo.currentText()

    def value(self):
        self.spin.interpretText()
        return float(self.spin.value())


class HoldPanel(QtWidgets.QWidget):
    """The variables a sweep holds at a value, so that together with its gate axes they fix
    every output they use, and every output in ``required()`` (sweep_variables.solve).

    ``axes()``: the names of the tab's axes now (B and the positions are left out here);
    ``outputs()``: the outputs the tab may drive. When the axes change, the panel adds the
    rows they need (best choice first) and drops a row that holds an axis; it never drops a
    row of yours otherwise. ``changed`` follows every change of a row.
    """
    changed = QtCore.pyqtSignal()

    def __init__(self, axes, outputs, required=None, parent=None):
        super().__init__(parent)
        self.axes, self.outputs = axes, outputs
        self.required = required or (lambda: ())
        self.rows = []
        self._quiet = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.row_layout = QtWidgets.QVBoxLayout()
        self.row_layout.setSpacing(4)
        layout.addLayout(self.row_layout)
        bottom = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton("Hold another variable")
        self.add_button.setToolTip("Hold one more sweep variable or output at a value, for example a gate "
                                   "during a scanner map.")
        self.add_button.clicked.connect(self.add_free_row)
        bottom.addWidget(self.add_button)
        bottom.addStretch(1)
        layout.addLayout(bottom)
        self.definition_label = QtWidgets.QLabel()
        self.definition_label.setWordWrap(True)
        self.definition_label.setStyleSheet("color: #475569;")
        layout.addWidget(self.definition_label)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {ERROR_COLOR};")
        layout.addWidget(self.status_label)
        hub().changed.connect(self.refresh)
        self.refresh()

    # -- what the tab reads ------------------------------------------------------------
    def gate_axes(self):
        try:
            return [name for name in self.axes() if is_gate_axis(name)]
        except Exception:
            return []

    def allowed(self):
        try:
            return tuple(self.outputs())
        except Exception:
            return ()

    def required_outputs(self):
        try:
            return tuple(self.required())
        except Exception:
            return ()

    def holds(self):
        """[(name, value)] of every row."""
        return [(row.name(), row.value()) for row in self.rows]

    def names(self):
        """The gate axes and the held variables, as the sweep sets them."""
        return self.gate_axes() + [name for name, _value in self.holds()]

    def problem(self):
        """Why the axes and holds cannot fix the outputs, or ''."""
        names = self.names()
        variables = ms.variables()
        for name in names:
            variable = variables.get(name)
            if variable is not None and not set(variable.outputs) <= set(self.allowed()):
                return f"{name} uses {sv.output_list(variable.outputs)}, which this tab does not drive."
        return sv.problem(variables, names, self.required_outputs())

    # -- rows ------------------------------------------------------------------------------
    def add_row(self, name, value=0.0):
        row = HoldRow(self, name, value)
        self.rows.append(row)
        self.row_layout.addWidget(row)
        return row

    def add_free_row(self):
        variables = ms.variables()
        candidates = sv.hold_candidates(variables, self.names(), self.allowed())
        if not candidates:
            self.status_label.setText("Every variable this tab can drive is swept or held already.")
            return
        self.add_row(candidates[0])
        self.refresh(auto=False)

    def remove_row(self, row, refresh=True):
        if row in self.rows:
            self.rows.remove(row)
            row.setParent(None)
            row.deleteLater()
        if refresh:
            self.refresh(auto=False)

    def set_holds(self, holds):
        """Show these (name, value) rows, as saved; no row is added or dropped."""
        self._quiet = True
        try:
            for row in list(self.rows):
                self.remove_row(row, refresh=False)
            for name, value in holds or ():
                self.add_row(str(name), float(value))
        finally:
            self._quiet = False
        self.refresh(auto=False)

    def refresh(self, auto=True):
        """Each row's choices from the setup; with ``auto``, drop rows holding an axis and add
        the rows the axes need."""
        variables = ms.variables()
        axes = self.gate_axes()
        self._quiet = True
        try:
            if auto:
                for row in list(self.rows):
                    if row.name() in axes:
                        self.remove_row(row, refresh=False)
                # Only axes this tab can drive get holds added; otherwise the problem shows.
                if self.axes_fit(variables, axes):
                    for name in sv.suggest_holds(variables, axes, [row.name() for row in self.rows], self.allowed(),
                                                 self.required_outputs()):
                        self.add_row(name)
            for row in self.rows:
                taken = set(axes) | {other.name() for other in self.rows if other is not row}
                choices = [name for name in variables.choices(self.allowed()) if name not in taken]
                fill_combo(row.combo, choices, row.name())
        finally:
            self._quiet = False
        self.update_status()

    def axes_fit(self, variables, axes):
        """True when every axis is a variable over outputs this tab drives."""
        allowed = set(self.allowed())
        rows = [variables.get(name) for name in axes]
        return all(row is not None and set(row.outputs) <= allowed for row in rows)

    def on_row_changed(self):
        if self._quiet:
            return
        self.refresh(auto=False)

    def update_status(self):
        problem = self.problem()
        self.status_label.setText(problem)
        self.status_label.setVisible(bool(problem))
        definitions = definitions_text(self.names())
        self.definition_label.setText(html.escape(definitions) if definitions else "")
        self.definition_label.setVisible(bool(definitions))
        self.changed.emit()

    def set_editable(self, editable):
        for row in self.rows:
            row.combo.setEnabled(editable)
            row.spin.setEnabled(editable)
            row.remove_button.setEnabled(editable)
        self.add_button.setEnabled(editable)

    # -- the measurement queue (measurements/tab_queues.py) --------------------------------
    def queue_value(self):
        return [[name, value] for name, value in self.holds()]

    def set_queue_value(self, value):
        self.set_holds([(name, number) for name, number in value])

    @staticmethod
    def queue_problem(label, value):
        if not isinstance(value, list):
            return f"{label} must be a list of [variable, value] pairs."
        for item in value:
            if (not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str)
                    or isinstance(item[1], bool) or not isinstance(item[1], (int, float))
                    or not math.isfinite(item[1])):
                return f"{label} must be a list of [variable, value] pairs, not {value!r}."
            if abs(item[1]) > sv.VALUE_LIMIT or abs(round(item[1], 4) - item[1]) > 1e-9 * max(1.0, abs(item[1])):
                return f"{label}: {item[1]!r} is not a value the field holds (±{sv.VALUE_LIMIT:g}, 4 decimals)."
        return None
