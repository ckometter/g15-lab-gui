"""The Measurement setup window, and the limits line each tab shows (measurement_setup.py).

The dashboard opens the window when it first opens from the Device Manager, and again after a
physical Keysight or uVoltDAQ connects. Its top bar and each tab's limits line open it too,
while nothing measures or ramps, so the limits never change under a running measurement.
"""
import html
import os
from datetime import date
from pathlib import Path

from PyQt6 import QtCore, QtWidgets

import channel_limits as cl
import measurement_setup as ms
import sweep_variables as sv
from gate_safety import GATE_CURRENT_COMPLIANCE_A
from measurement_data_paths import is_network_path
from scanner_frame import AXES, FACTOR_DECIMALS, FACTOR_RANGE, ScannerCalibration
from theme import SCIENTIFIC_THEME_QSS

NOTE_STYLE = ("background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
              "border-radius: 4px; padding: 6px;")
ERROR_COLOR = "#b91c1c"
WARNING_COLOR = "#b45309"
NAME_WIDTH = 120
COEFFICIENT_WIDTH = 86


class SetupHub(QtCore.QObject):
    """Tells every tab when the setup changed, and asks the dashboard to open the window.
    ``scanner_calibration_proposed(calibration, note)``: Calibrate in the Dashboard measured the
    scanner's µm per V; the dashboard opens the window with it filled in, to keep or not."""
    changed = QtCore.pyqtSignal()
    edit_requested = QtCore.pyqtSignal()
    scanner_calibration_proposed = QtCore.pyqtSignal(object, str)


_hub = None


def hub():
    global _hub
    if _hub is None:
        _hub = SetupHub()
    return _hub


def confirmation_text(outputs=None):
    """Why some of these outputs only move toward 0 V, or '' when their limits are confirmed."""
    guard = cl.guard()
    if guard is None:
        return ""
    used = {cl.instrument_of(output) for output in (cl.OUTPUTS if outputs is None else outputs)}
    missing = [instrument for instrument in cl.INSTRUMENTS if instrument in used and not guard.is_confirmed(instrument)]
    if not missing:
        return ""
    names = " and the ".join(cl.INSTRUMENT_NAMES[instrument] for instrument in missing)
    return (f"The limits of the {names} are not confirmed yet; until they are, "
            f"{'its' if len(missing) == 1 else 'their'} outputs only move toward 0 V.")


def compact_window(low, high):
    if low == -high:
        return f"±{high:g}"
    return f"{low:+g}…{high:+g}" if low else f"0…{high:+g}"


def compact_summary(limits, outputs=None):
    """'CH1 −4…+4.7 · CH2 ±1 · |CH1−CH2| ≤ 6 V' for a toolbar."""
    outputs = cl.OUTPUTS if outputs is None else tuple(outputs)
    parts = [f"{cl.SHORT_NAMES[output]} {compact_window(*limits.window(output))}" for output in outputs]
    parts += [f"|{cl.SHORT_NAMES[limit.first]}−{cl.SHORT_NAMES[limit.second]}| ≤ {limit.max_v:g}"
              for limit in limits.differences if set(limit.outputs) & set(outputs)]
    return " · ".join(parts) + " V"


def _same_folder(first, second):
    return os.path.normcase(os.path.abspath(str(first))) == os.path.normcase(os.path.abspath(str(second)))


class MeasurementSetupDialog(QtWidgets.QDialog):
    """Sample name, data folder, channel limits, the magnet's field window and ramp rate, the
    scanner's µm per V and the sweep variables, filled in with ``setup``.

    ``focus``: 'smu' or 'dac' marks that instrument's rows (it just connected); 'scanner' the
    scanner's µm per V (Calibrate proposes it). ``setpoints``:
    {output: V} shown in the Now column, red when outside the limits being entered.
    After accept(), ``result_setup`` holds the new MeasurementSetup.
    """

    def __init__(self, setup, *, parent=None, note="", focus=None, setpoints=None, code_dir=None):
        super().__init__(parent)
        self.setWindowTitle("Measurement setup")
        self.setModal(True)
        # The dashboard's light theme, whichever window opens it: from the Device Manager it would
        # otherwise take that window's light text onto its own light background.
        self.setStyleSheet(SCIENTIFIC_THEME_QSS)
        self.code_dir = ms.code_folder(code_dir)
        self.setpoints = dict(setpoints or {})
        self.result_setup = None
        self.difference_rows = []
        self.variable_rows = []
        layout = QtWidgets.QVBoxLayout(self)

        intro = QtWidgets.QLabel(
            "These hold for every tab until you change them here. The sample name goes into every "
            "file and files go to the data folder. No tab, queue entry or manual setpoint takes an "
            "output beyond its limits; the Keysight and uVoltDAQ drivers refuse any step that would. "
            "The tabs sweep the variables at the bottom.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.note_label = QtWidgets.QLabel(note)
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet(NOTE_STYLE)
        self.note_label.setVisible(bool(note))
        layout.addWidget(self.note_label)

        form = QtWidgets.QFormLayout()
        self.sample_edit = QtWidgets.QLineEdit(setup.sample_name)
        self.sample_edit.setPlaceholderText("Sample or device name, saved in every file")
        form.addRow("Sample", self.sample_edit)
        self.folder_edit = QtWidgets.QLineEdit(str(setup.folder(self.code_dir)))
        self.folder_edit.setToolTip("Each day's files go into a dated folder below this one.")
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self.browse_folder)
        folder_row = QtWidgets.QHBoxLayout()
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        form.addRow("Data folder", folder_row)
        self.folder_note = QtWidgets.QLabel()
        self.folder_note.setWordWrap(True)
        form.addRow("", self.folder_note)
        layout.addLayout(form)

        group = QtWidgets.QGroupBox("Channel limits and ramps")
        grid = QtWidgets.QGridLayout(group)
        for column, text in enumerate(("Output", "Connected to", "Lowest", "Highest", "Ramp rate", "Current limit",
                                       "Now")):
            grid.addWidget(QtWidgets.QLabel(f"<b>{text}</b>"), 0, column)
        self.label_edits, self.low_boxes, self.high_boxes, self.now_labels = {}, {}, {}, {}
        self.ramp_boxes, self.current_boxes = {}, {}
        for row, output in enumerate(cl.OUTPUTS, 1):
            name = QtWidgets.QLabel(cl.OUTPUT_NAMES[output])
            if focus and cl.instrument_of(output) == focus:
                name.setStyleSheet("font-weight: bold; color: #1d4ed8;")
            label = QtWidgets.QLineEdit(setup.limits.label(output))
            label.setPlaceholderText("e.g. top gate")
            low, high = setup.limits.window(output)
            span = cl.output_range(output)
            low_box = self._spin(-span, 0.0, low, f"The lowest voltage {cl.OUTPUT_NAMES[output]} may get "
                                                  f"(-{span:g} V to 0 V).")
            high_box = self._spin(0.0, span, high, f"The highest voltage {cl.OUTPUT_NAMES[output]} may get "
                                                   f"(0 V to +{span:g} V).")
            ramp_box = QtWidgets.QDoubleSpinBox()
            ramp_box.setRange(*ms.RAMP_RATE_RANGE_V_PER_S)
            ramp_box.setDecimals(4)
            ramp_box.setSingleStep(0.1)
            ramp_box.setSuffix(" V/s")
            ramp_box.setKeyboardTracking(False)
            ramp_box.setValue(setup.outputs.ramp_rate(output))
            ramp_box.setToolTip(f"How fast every tab and the Gates panel ramp {cl.OUTPUT_NAMES[output]}.")
            if output in ms.KEYSIGHT_OUTPUTS:
                current = QtWidgets.QDoubleSpinBox()
                current.setRange(1.0, 3e9)
                current.setDecimals(1)
                current.setSingleStep(10.0)
                current.setSuffix(" nA")
                current.setKeyboardTracking(False)
                current.setValue(setup.outputs.current_limit(output) * 1e9)
                current.valueChanged.connect(lambda value, box=current, name=cl.OUTPUT_NAMES[output]:
                                             self.show_current_limit(box, name))
                self.show_current_limit(current, cl.OUTPUT_NAMES[output])
                self.current_boxes[output] = current
            else:
                current = QtWidgets.QLabel("—")
                current.setToolTip("The uVoltDAQ has no current limit or current readback.")
            now = QtWidgets.QLabel()
            for column, widget in enumerate((name, label, low_box, high_box, ramp_box, current, now)):
                grid.addWidget(widget, row, column)
            self.label_edits[output], self.low_boxes[output] = label, low_box
            self.high_boxes[output], self.now_labels[output] = high_box, now
            self.ramp_boxes[output] = ramp_box
        grid.setColumnStretch(1, 1)
        layout.addWidget(group)

        # How far and how fast Capacitance and Transport may take the field when B is an axis.
        self.magnet_group = QtWidgets.QGroupBox("Magnet (B as an axis of Capacitance and Transport)")
        row = QtWidgets.QHBoxLayout(self.magnet_group)
        self.max_field_box = QtWidgets.QDoubleSpinBox()
        self.max_field_box.setRange(0.0, ms.MAGNET_RANGE_T)
        self.max_field_box.setDecimals(3)
        self.max_field_box.setSingleStep(0.1)
        self.max_field_box.setSuffix(" T")
        self.max_field_box.setKeyboardTracking(False)
        self.max_field_box.setValue(setup.magnet.max_field)
        self.max_field_box.setToolTip("No sweep takes the field beyond ±this; a sweep that would is refused before "
                                      f"anything moves (the magnet itself allows ±{ms.MAGNET_RANGE_T:g} T).")
        low, high = ms.FIELD_RATE_RANGE_T_PER_MIN
        self.field_rate_box = QtWidgets.QDoubleSpinBox()
        self.field_rate_box.setRange(low, high)
        self.field_rate_box.setDecimals(3)
        self.field_rate_box.setSingleStep(0.05)
        self.field_rate_box.setSuffix(" T/min")
        self.field_rate_box.setKeyboardTracking(False)
        self.field_rate_box.setValue(setup.magnet.ramp_rate)
        self.field_rate_box.setToolTip(f"How fast a sweep ramps the field ({low:g} to {high:g} T/min, the "
                                       "magnet's own limit).")
        for widget in (QtWidgets.QLabel("|B| at most"), self.max_field_box, QtWidgets.QLabel("ramped at"),
                       self.field_rate_box):
            row.addWidget(widget)
        self.field_rate_note = QtWidgets.QLabel()
        row.addWidget(self.field_rate_note)
        row.addStretch(1)
        self.field_rate_box.valueChanged.connect(self.refresh)
        self.max_field_box.valueChanged.connect(self.refresh)
        layout.addWidget(self.magnet_group)

        # The scanner's µm per V: with it, scanner positions, ranges and steps are in µm.
        self.scanner_group = QtWidgets.QGroupBox("Scanner (the ANC300's X and Y offsets)")
        column = QtWidgets.QVBoxLayout(self.scanner_group)
        row = QtWidgets.QHBoxLayout()
        self.scanner_boxes = {}
        for axis in AXES:
            factor = getattr(setup.scanner, f"{axis}_um_per_V")
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(0.0, FACTOR_RANGE[1])
            box.setDecimals(FACTOR_DECIMALS)
            box.setSingleStep(0.01)
            box.setSuffix(" µm/V")
            box.setSpecialValueText("none")
            box.setKeyboardTracking(False)
            box.setValue(factor or 0.0)
            box.setToolTip(f"How far the scanner's {axis.upper()} moves per volt of its offset, in µm "
                           f"({FACTOR_RANGE[0]:g} to {FACTOR_RANGE[1]:g}); 0 shows none. Calibrate in the "
                           "Dashboard measures it on a feature of known length.")
            label = QtWidgets.QLabel(f"{axis.upper()}:")
            if focus == "scanner":
                label.setStyleSheet("font-weight: bold; color: #1d4ed8;")
            row.addWidget(label)
            row.addWidget(box)
            self.scanner_boxes[axis] = box
        self.scanner_same = QtWidgets.QCheckBox("Y the same as X")
        self.scanner_same.setToolTip("One factor for both axes; untick it if X and Y move differently.")
        self.scanner_same.setChecked(setup.scanner.x_um_per_V == setup.scanner.y_um_per_V)
        row.addWidget(self.scanner_same)
        row.addStretch(1)
        column.addLayout(row)
        self.scanner_note = QtWidgets.QLabel()
        self.scanner_note.setWordWrap(True)
        column.addWidget(self.scanner_note)
        self.scanner_same.toggled.connect(self.follow_scanner_x)
        self.scanner_boxes["x"].valueChanged.connect(self.follow_scanner_x)
        self.scanner_boxes["y"].valueChanged.connect(self.refresh)
        self.follow_scanner_x()
        layout.addWidget(self.scanner_group)

        self.difference_group = QtWidgets.QGroupBox("Difference limits (optional)")
        column = QtWidgets.QVBoxLayout(self.difference_group)
        hint = QtWidgets.QLabel("|A − B| ≤ X V: for two gates that overlap, or across a gate dielectric "
                                "when the sample is driven. Ramps then keep it on the way, too.")
        hint.setWordWrap(True)
        column.addWidget(hint)
        self.difference_layout = QtWidgets.QVBoxLayout()
        column.addLayout(self.difference_layout)
        add = QtWidgets.QPushButton("Add difference limit")
        add.clicked.connect(lambda: self.add_difference_row())
        column.addWidget(add, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.difference_group)
        for limit in setup.limits.differences:
            self.add_difference_row(limit)

        self.variable_group = QtWidgets.QGroupBox("Sweep variables")
        column = QtWidgets.QVBoxLayout(self.variable_group)
        hint = QtWidgets.QLabel(
            "Each is a sum of output voltages, for example n0 = 0.7111·CH1 + 1.2889·CH2. Every tab "
            "sweeps and holds these, and the outputs themselves. They need not be orthogonal: a sweep "
            "only needs as many independent variables, swept or held, as the outputs they use.")
        hint.setWordWrap(True)
        column.addWidget(hint)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("<b>Name</b>")
        title.setFixedWidth(NAME_WIDTH)
        header.addWidget(title)
        for output in cl.OUTPUTS:
            title = QtWidgets.QLabel(f"<b>× {cl.SHORT_NAMES[output]}</b>")
            title.setFixedWidth(COEFFICIENT_WIDTH)
            title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            header.addWidget(title)
        header.addStretch(1)
        column.addLayout(header)
        self.variable_layout = QtWidgets.QVBoxLayout()
        column.addLayout(self.variable_layout)
        add = QtWidgets.QPushButton("Add variable")
        add.clicked.connect(lambda: self.add_variable_row())
        column.addWidget(add, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.variable_group)
        for variable in setup.variables:
            self.add_variable_row(variable)

        self.error_label = QtWidgets.QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {ERROR_COLOR};")
        layout.addWidget(self.error_label)
        buttons = QtWidgets.QDialogButtonBox()
        self.ok_button = buttons.addButton("Use these settings", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.ok_button.setDefault(True)

        self.sample_edit.textChanged.connect(self.refresh)
        self.folder_edit.textChanged.connect(self.refresh)
        for box in list(self.low_boxes.values()) + list(self.high_boxes.values()):
            box.valueChanged.connect(self.refresh)
        self.refresh()

    @staticmethod
    def _spin(low, high, value, tooltip):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(3)
        box.setSingleStep(0.1)
        box.setSuffix(" V")
        box.setKeyboardTracking(False)
        box.setValue(value)
        box.setToolTip(tooltip)
        return box

    def follow_scanner_x(self, *args):
        """With 'Y the same as X' ticked, Y takes X's µm per V and cannot be typed in."""
        same = self.scanner_same.isChecked()
        self.scanner_boxes["y"].setEnabled(not same)
        if same and self.scanner_boxes["y"].value() != self.scanner_boxes["x"].value():
            self.scanner_boxes["y"].setValue(self.scanner_boxes["x"].value())  # refreshes
        self.refresh()

    def scanner_calibration(self):
        """The ScannerCalibration in the Scanner boxes; ValueError when only one has a factor."""
        x_factor, y_factor = (self.scanner_boxes[axis].value() or None for axis in AXES)
        if (x_factor is None) != (y_factor is None):
            raise ValueError("Scanner: give X and Y each a µm per V, or neither (positions then stay in volts).")
        return ScannerCalibration(x_factor, y_factor)

    def add_difference_row(self, limit=None):
        widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        combos = []
        for default in ((limit.first, limit.second) if limit else ("smu:1", "smu:2")):
            combo = QtWidgets.QComboBox()
            for output in cl.OUTPUTS:
                combo.addItem(cl.OUTPUT_NAMES[output], output)
            combo.setCurrentIndex(cl.OUTPUTS.index(default))
            combo.currentIndexChanged.connect(self.refresh)
            combos.append(combo)
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(0.001, 420.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.1)
        spin.setSuffix(" V")
        spin.setKeyboardTracking(False)
        spin.setValue(limit.max_v if limit else 1.0)
        spin.valueChanged.connect(self.refresh)
        remove = QtWidgets.QPushButton("Remove")
        entry = (widget, combos[0], combos[1], spin)
        remove.clicked.connect(lambda: self.remove_difference_row(entry))
        for item in (QtWidgets.QLabel("|"), combos[0], QtWidgets.QLabel("−"), combos[1],
                     QtWidgets.QLabel("|  ≤"), spin, remove):
            row.addWidget(item)
        row.addStretch(1)
        self.difference_layout.addWidget(widget)
        self.difference_rows.append(entry)
        self.refresh()
        return entry

    def remove_difference_row(self, entry):
        if entry in self.difference_rows:
            self.difference_rows.remove(entry)
            entry[0].setParent(None)
            entry[0].deleteLater()
        self.refresh()

    def add_variable_row(self, variable=None):
        widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLineEdit(variable.name if variable else self.unused_variable_name())
        name.setFixedWidth(NAME_WIDTH)
        name.setMaxLength(sv.MAX_NAME_LENGTH)
        name.setToolTip("The name the tabs show for this variable, e.g. n0.")
        name.textChanged.connect(self.refresh)
        row.addWidget(name)
        boxes = {}
        for output in cl.OUTPUTS:
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(-sv.COEFFICIENT_LIMIT, sv.COEFFICIENT_LIMIT)
            box.setDecimals(sv.COEFFICIENT_DECIMALS)
            box.setSingleStep(0.1)
            box.setKeyboardTracking(False)
            box.setFixedWidth(COEFFICIENT_WIDTH)
            box.setValue(variable.coefficient(output) if variable else 0.0)
            box.setToolTip(f"The coefficient of {cl.OUTPUT_NAMES[output]}; 0 leaves it out.")
            box.valueChanged.connect(self.refresh)
            row.addWidget(box)
            boxes[output] = box
        remove = QtWidgets.QPushButton("Remove")
        entry = (widget, name, boxes)
        remove.clicked.connect(lambda: self.remove_variable_row(entry))
        row.addWidget(remove)
        row.addStretch(1)
        self.variable_layout.addWidget(widget)
        self.variable_rows.append(entry)
        self.refresh()
        return entry

    def remove_variable_row(self, entry):
        if entry in self.variable_rows:
            self.variable_rows.remove(entry)
            entry[0].setParent(None)
            entry[0].deleteLater()
        self.refresh()

    def unused_variable_name(self):
        taken = {name.text().strip().casefold() for _widget, name, _boxes in self.variable_rows}
        number = 1
        while f"vc{number}" in taken:
            number += 1
        return f"Vc{number}"

    def browse_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(os.path.normpath(folder))

    def data_folder_value(self):
        """'' for the code folder's data folder, else the folder typed in."""
        folder = self.folder_edit.text().strip()
        if not folder or _same_folder(folder, self.code_dir / "data"):
            return ""
        if not Path(folder).is_absolute():
            raise ValueError("The data folder must be a full path, for example D:\\data\\G15.")
        return folder

    @staticmethod
    def show_current_limit(box, name):
        """A current limit above the gate default stands out: it protects a gate less."""
        default = GATE_CURRENT_COMPLIANCE_A * 1e9
        above = box.value() > default * (1 + 1e-9)
        box.setStyleSheet("color: #b45309; font-weight: bold;" if above else "")
        box.setToolTip((f"Above the {default:g} nA default for a gate: {name} may then pass more current. "
                        "Use it only if it drives something that needs it. " if above else "")
                       + f"The current compliance of {name} (1 nA to 3 A). The Keysight sets and confirms it "
                         "before every ramp and output change.")

    def build_setup(self):
        """The MeasurementSetup in the fields; raises ValueError naming what is wrong."""
        windows ={output: (self.low_boxes[output].value(), self.high_boxes[output].value()) for output in cl.OUTPUTS}
        labels = {output: self.label_edits[output].text() for output in cl.OUTPUTS}
        differences = [cl.DifferenceLimit(first.currentData(), second.currentData(), spin.value())
                       for _widget, first, second, spin in self.difference_rows]
        limits = cl.ChannelLimits(windows, labels, differences)
        variables = sv.Variables([sv.Variable.define(name.text(), {output: box.value() for output, box in boxes.items()})
                                  for _widget, name, boxes in self.variable_rows])
        outputs = ms.OutputSettings(tuple((output, box.value()) for output, box in self.ramp_boxes.items()),
                                    tuple((output, box.value() / 1e9) for output, box in self.current_boxes.items()))
        magnet = ms.MagnetSettings(self.max_field_box.value(), self.field_rate_box.value())
        return ms.MeasurementSetup(self.sample_edit.text(), self.data_folder_value(), limits, variables, outputs,
                                   magnet, self.scanner_calibration())

    def refresh(self, *args):
        if not hasattr(self, "error_label"):
            return  # still building the window
        try:
            setup = self.build_setup()
        except ValueError as exc:
            self.error_label.setText(str(exc))
            self.ok_button.setEnabled(False)
            setup = None
        else:
            self.error_label.setText("")
            self.ok_button.setEnabled(True)
        folder = Path(self.folder_edit.text().strip() or self.code_dir / "data")
        today = date.today().isoformat()
        text = f"Files go to {folder / today}, one folder per day."
        if is_network_path(folder):
            text += (f" This is a network drive, so the recovery files stay on this computer, in "
                     f"{self.code_dir / 'data' / today / 'autosave'}.")
        else:
            text += f" Recovery files go to {folder / today / 'autosave'}."
        if not folder.exists():
            text += " The folder will be created."
        self.folder_note.setText(text)
        rate = self.field_rate_box.value()
        self.field_rate_note.setText(f"= {rate / 60 * 1e3:.3g} mT/s; 1 T takes {1 / rate:.3g} min")
        x_factor, y_factor = (self.scanner_boxes[axis].value() for axis in AXES)
        if x_factor and y_factor:
            self.scanner_note.setText(
                f"1 V moves X {x_factor:g} µm and Y {y_factor:g} µm. Scanner positions, ranges and steps are "
                "then in µm, with volts alongside; its limits, ramp rate and increment stay in volts. A new "
                "factor changes the µm the tabs show, not where their scans go.")
        elif not x_factor and not y_factor:
            self.scanner_note.setText("None: scanner positions, ranges and steps are in V. Calibrate in the "
                                      "Dashboard measures it.")
        else:
            self.scanner_note.setText("")
        for output, label in self.now_labels.items():
            value = self.setpoints.get(output)
            if value is None:
                label.setText("—")
                label.setToolTip("Not read yet.")
                label.setStyleSheet("")
                continue
            label.setText(f"{value:+.3f} V")
            outside = setup is not None and not setup.limits.allowed({output: value})
            label.setStyleSheet(f"color: {ERROR_COLOR}; font-weight: bold;" if outside else "")
            label.setToolTip("Outside these limits: it may only move back toward them." if outside else
                             "Its setpoint now.")

    def accept(self):
        try:
            setup = self.build_setup()
            if setup.data_folder:
                Path(setup.data_folder).mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as exc:
            self.error_label.setText(str(exc))
            return
        self.result_setup = setup
        super().accept()


class LimitsLine(QtWidgets.QWidget):
    """'Limits: CH1 -4 V to +4.7 V · ...   [Measurement setup…]' for the outputs a tab drives.

    ``outputs``: a function returning the outputs the tab drives now (they can change with its
    wiring). The limits are set only in the Measurement setup, which the button opens.
    """

    def __init__(self, outputs, parent=None):
        super().__init__(parent)
        self.outputs = outputs
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QtWidgets.QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        layout.addWidget(self.label, 1)
        self.button = QtWidgets.QPushButton("Measurement setup…")
        self.button.setToolTip("The channel limits are set there, for every tab at once.")
        self.button.clicked.connect(hub().edit_requested.emit)
        layout.addWidget(self.button)
        hub().changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            outputs = tuple(self.outputs())
        except Exception:
            outputs = ()
        limits = ms.limits()
        text = "Limits: " + html.escape(limits.summary(outputs)) if outputs else "Limits: no output driven"
        warning = confirmation_text(outputs) if outputs else ""
        if warning:
            text += f"<br><span style='color:{WARNING_COLOR}'>{html.escape(warning)}</span>"
        self.label.setText(text)
        self.label.setToolTip("\n".join(f"{limits.name(output)}: {limits.window_text(output)}" for output in outputs))
