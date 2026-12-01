# -*- coding: utf-8 -*-
"""The dashboard's light and dark themes (docs/DASHBOARD_STRUCTURE.md, "Light and dark theme").

Every colour of the window stylesheet has a name and two values in TOKENS: the light one, which
is how the dashboard always looked, and the dark one. SCIENTIFIC_THEME_QSS is the light
stylesheet, unchanged; stylesheet(DARK) is the dark one.

The tabs keep writing their own colours for the light theme: inline styles such as
``setStyleSheet("color: #b91c1c;")``, pyqtgraph pens and plot backgrounds. While the dark theme
is on, every widget shows the dark counterpart of those colours (adapt()): the token with that
light value, otherwise the same hue made as readable on the dark background as it was on the
light one. Reds, ambers, greens and purples keep their hue, so errors, warnings, OK and
"simulated" mean the same in both themes. Colours in a label's rich text (``<span style=...>``)
follow the same way. ``widget.styleSheet()`` and ``label.text()`` still return what the code set;
shown_style_sheet() returns what is shown.

set_mode() switches while the program runs. save_mode() and saved_mode() keep the choice in
gui_preferences.json next to the code (not in git); lab_gui.main and data_plotter.main start
with it. The Device Manager keeps its own dark look (device_manager_theme.py, keep_fixed()).
"""
import contextlib
import functools
import json
import math
import os
import re
import tempfile
from pathlib import Path
from string import Template

from PyQt6 import QtCore, QtGui, QtWidgets

LIGHT, DARK = "light", "dark"
MODES = (LIGHT, DARK)
PREFERENCES_FILENAME = "gui_preferences.json"
CODE_DIR = Path(__file__).resolve().parent

# -- named colours ---------------------------------------------------------------------
# name: (light, dark, role). The role says which of the tabs' own colours turn into this
# token's dark value: "text" for color:, "surface" for backgrounds, "line" for borders, and
# "plot_*" for pyqtgraph. Tokens without a role are only used in the stylesheet.
TOKENS = {
    # surfaces
    "window": ("#FFFFFF", "#12171F", "surface"),
    "pane": ("#F8FAFC", "#171D26", "surface"),
    "raised": ("#F1F5F9", "#1D2531", "surface"),
    "control": ("#E2E8F0", "#283242", "surface"),
    "field": ("#FFFFFF", "#0F141B", None),
    "button_top": ("#FFFFFF", "#2A3547", None),
    "button_bottom": ("#F1F5F9", "#222B3A", None),
    "button_hover_top": ("#F1F5F9", "#33415A", None),
    "button_hover_bottom": ("#E2E8F0", "#2A3547", None),
    "selection": ("#3B82F6", "#2F5F9E", None),
    "selection_text": ("#FFFFFF", "#FFFFFF", None),
    # lines
    "border": ("#CBD5E1", "#3A4657", "line"),
    "border_soft": ("#E2E8F0", "#2B3545", "line"),
    "border_hover": ("#94A3B8", "#5E6E85", "line"),
    "focus": ("#3B82F6", "#60A5FA", "line"),
    "scroll_handle": ("#CBD5E1", "#3A4657", None),
    "scroll_hover": ("#94A3B8", "#56667D", None),
    "indicator_border": ("#CBD5E1", "#66758A", None),
    # text
    "text": ("#0F172A", "#E2E8F0", "text"),
    "text_muted": ("#64748B", "#9AA8BC", "text"),
    "text_disabled": ("#94A3B8", "#66758A", "text"),
    "text_faint": ("#CBD5E1", "#4E5B6E", "text"),
    "text_strong": ("#000000", "#EEF2F7", "text"),
    "text_soft": ("#1E293B", "#D5DCE6", "text"),
    "text_secondary": ("#334155", "#C3CCD9", "text"),
    "text_tertiary": ("#475569", "#AAB6C6", "text"),
    # meaning: the same hue in both themes
    "error": ("#B91C1C", "#F87171", "text"),
    "error_bright": ("#DC2626", "#F87171", "text"),
    "warning": ("#B45309", "#FBBF24", "text"),
    "ok": ("#059669", "#34D399", "text"),
    "ok_dark": ("#047857", "#34D399", "text"),
    "simulated": ("#7C3AED", "#C4B5FD", "text"),
    "info": ("#1D4ED8", "#93C5FD", "text"),
    "note_background": ("#FEF3C7", "#3A2D12", "surface"),
    "note_text": ("#92400E", "#FCD34D", "text"),
    "note_border": ("#F59E0B", "#C98A1B", "line"),
    # plots
    "plot_background": ("#FFFFFF", "#0D1218", "plot_surface"),
    "plot_axis": ("#334155", "#8F9CB0", "plot_line"),
    "plot_axis_text": ("#334155", "#B9C3D1", "plot_text"),
    "plot_text": ("#1E293B", "#CFD7E2", "plot_text"),
}

_STYLESHEET = Template("""
/* Global Widget Styles */
QWidget {
    background-color: ${window};
    color: ${text};
    font-family: 'Roboto', 'Montserrat', 'Segoe UI', sans-serif;
    font-size: 12px;
}

/* ScrollBars */
QScrollBar:vertical {
    border: none;
    background: ${window};
    width: 12px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: ${scroll_handle};
    min-height: 20px;
    border-radius: 0px;
    border: 1px solid ${border_soft};
}
QScrollBar::handle:vertical:hover {
    background: ${scroll_hover};
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    border: none;
    background: ${window};
    height: 12px;
    margin: 0px;
}
QScrollBar::handle:horizontal {
    background: ${scroll_handle};
    min-width: 20px;
    border-radius: 0px;
    border: 1px solid ${border_soft};
}
QScrollBar::handle:horizontal:hover {
    background: ${scroll_hover};
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

/* Tabs */
QTabWidget::pane {
    border: 1px solid ${border};
    border-radius: 0px;
    background-color: ${pane};
    padding: 2px;
}
QTabBar::tab {
    background-color: ${control};
    color: ${text_muted};
    border: 1px solid ${border};
    border-radius: 0px;
    padding: 6px 12px;
    margin-right: 2px;
    font-weight: normal;
}
QTabBar::tab:selected {
    background-color: ${pane};
    color: ${text};
    border-bottom-color: transparent;
    font-weight: bold;
}
QTabBar::tab:hover {
    background-color: ${raised};
    color: ${text};
}
QTabBar::tab:disabled {
    color: ${text_faint};
    background-color: ${pane};
    border-color: ${border_soft};
}

/* GroupBox Grouping */
QGroupBox {
    background-color: ${window};
    border: 1px solid ${border};
    border-radius: 0px;
    margin-top: 12px;
    color: ${text};
    font-weight: bold;
    font-size: 13px;
}
QGroupBox::title {
    subcontrol-origin: border;
    subcontrol-position: top center;
    padding: 0 8px;
    background-color: ${window};
    top: -10px;
}

/* Labels */
QLabel {
    color: ${text};
    background-color: transparent;
}

/* Input Fields (SpinBoxes, Combos, LineEdits) */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: ${field};
    border: 1px solid ${border};
    border-radius: 0px;
    color: ${text};
    padding: 3px 5px;
    font-family: Consolas, 'Courier New', monospace;
    font-size: 12px;
}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    background-color: ${pane};
    color: ${text_disabled};
    border-color: ${border_soft};
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    background-color: ${field};
    border: 1px solid ${focus};
}

/* ComboBox Dropdown Styling */
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border-left-width: 1px;
    border-left-color: ${border};
    border-left-style: solid;
    background-color: ${raised};
}
QComboBox::drop-down:hover {
    background-color: ${control};
}
QComboBox::down-arrow {
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid ${text_muted};
}

/* Hide SpinBox Buttons (Up/Down Arrows) */
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 0px;
    height: 0px;
    border: none;
    background: transparent;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow,
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    width: 0px;
    height: 0px;
    border: none;
    background: transparent;
}

/* Action Buttons */
QPushButton {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 ${button_top}, stop:1 ${button_bottom});
    color: ${text};
    border: 1px solid ${border};
    border-radius: 0px;
    padding: 6px 12px;
    font-weight: bold;
    font-size: 12px;
}
QPushButton:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 ${button_hover_top}, stop:1 ${button_hover_bottom});
    border-color: ${border_hover};
}
QPushButton:pressed {
    background-color: ${control};
    border-color: ${focus};
}
QPushButton:disabled {
    background-color: ${pane};
    color: ${text_disabled};
    border-color: ${border_soft};
}

/* Special Button Overrides */
/* Begin Button */
QPushButton#begin_btn, QPushButton#btn_begin, QPushButton#btn_start {
    background-color: #10B981; /* Solid green */
    color: #FFFFFF;
    border: 1px solid #059669;
}
QPushButton#begin_btn:hover, QPushButton#btn_begin:hover, QPushButton#btn_start:hover {
    background-color: #059669;
}
QPushButton#begin_btn:pressed, QPushButton#btn_begin:pressed, QPushButton#btn_start:pressed {
    background-color: #047857;
}

/* Interrupt Button */
QPushButton#pause_btn, QPushButton#btn_pause, QPushButton#btn_stop {
    background-color: #EF4444; /* Solid red */
    color: #FFFFFF;
    border: 1px solid #DC2626;
}
QPushButton#pause_btn:hover, QPushButton#btn_pause:hover, QPushButton#btn_stop:hover {
    background-color: #DC2626;
}
QPushButton#pause_btn:pressed, QPushButton#btn_pause:pressed, QPushButton#btn_stop:pressed {
    background-color: #B91C1C;
}

/* Reset Button */
QPushButton#reset_btn, QPushButton#btn_reset {
    background-color: #3B82F6; /* Solid blue */
    color: #FFFFFF;
    border: 1px solid #2563EB;
}
QPushButton#reset_btn:hover, QPushButton#btn_reset:hover {
    background-color: #2563EB;
}
QPushButton#reset_btn:pressed, QPushButton#btn_reset:pressed {
    background-color: #1D4ED8;
}

/* Progress Bar */
QProgressBar {
    background-color: ${control};
    border: 1px solid ${border};
    border-radius: 0px;
    text-align: center;
    color: ${text};
    font-weight: bold;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #10B981; /* Bright green */
    border-radius: 0px;
}

/* CheckBox & RadioButton */
QCheckBox, QRadioButton {
    background-color: transparent;
    color: ${text};
}
QCheckBox::indicator, QRadioButton::indicator {
    border: 1px solid ${indicator_border};
    border-radius: 0px;
    background-color: ${field};
    width: 14px;
    height: 14px;
}
QCheckBox::indicator:checked {
    background-color: #10B981;
    border-color: #059669;
}
QRadioButton::indicator {
    border-radius: 7px;
}
QRadioButton::indicator:checked {
    background-color: #10B981;
    border-color: #059669;
}

/* StatusBar */
QStatusBar {
    background-color: ${raised};
    border-top: 1px solid ${border};
    color: ${text_muted};
}
""")

# Parts that the light theme leaves to Windows and that would draw light on dark otherwise.
_DARK_ONLY = Template("""
/* Dark theme only: parts that Windows draws light */
QToolTip {
    background-color: ${raised};
    color: ${text};
    border: 1px solid ${border_hover};
    padding: 3px;
}
QMenu {
    background-color: ${pane};
    color: ${text};
    border: 1px solid ${border};
    padding: 3px 0px;
}
QMenu::item {
    background-color: transparent;
    padding: 4px 22px 4px 22px;
}
QMenu::item:selected {
    background-color: ${selection};
    color: ${selection_text};
}
QMenu::item:disabled {
    color: ${text_disabled};
}
QMenu::separator {
    height: 1px;
    background-color: ${border};
    margin: 3px 6px;
}
QToolButton {
    background-color: ${button_bottom};
    color: ${text};
    border: 1px solid ${border};
    padding: 3px 8px;
}
QToolButton:hover {
    background-color: ${button_hover_top};
    border-color: ${border_hover};
}
QToolButton:pressed, QToolButton:checked {
    background-color: ${control};
    border-color: ${focus};
}
QToolButton:disabled {
    color: ${text_disabled};
    border-color: ${border_soft};
}
QToolBar {
    background-color: ${window};
    border: none;
}
QDockWidget {
    color: ${text};
}
QDockWidget::title {
    background-color: ${raised};
    border: 1px solid ${border_soft};
    padding: 4px 6px;
}
QDockWidget::close-button, QDockWidget::float-button {
    background-color: ${border_hover};
    border: none;
}
QHeaderView::section {
    background-color: ${raised};
    color: ${text};
    border: none;
    border-right: 1px solid ${border};
    border-bottom: 1px solid ${border};
    padding: 3px 6px;
}
QTableCornerButton::section {
    background-color: ${raised};
    border: none;
}
QAbstractItemView {
    background-color: ${field};
    alternate-background-color: ${pane};
    color: ${text};
    gridline-color: ${border_soft};
    selection-background-color: ${selection};
    selection-color: ${selection_text};
}
QTextEdit, QPlainTextEdit, QTextBrowser {
    background-color: ${field};
    color: ${text};
    selection-background-color: ${selection};
    selection-color: ${selection_text};
}
QSplitter::handle {
    background-color: ${border_soft};
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: none;
}
QStatusBar::item {
    border: 1px solid ${border_soft};
}
""")


def token(name, mode=None):
    """The value of a named colour in ``mode`` (the theme in use by default)."""
    light, dark, _role = TOKENS[name]
    return dark if (mode or _mode) == DARK else light


@functools.lru_cache(maxsize=None)
def stylesheet(mode=LIGHT):
    """The window stylesheet of the dashboard, its tabs and dialogs in ``mode``."""
    values = {name: (dark if mode == DARK else light) for name, (light, dark, _role) in TOKENS.items()}
    sheet = _STYLESHEET.substitute(values)
    return sheet + _DARK_ONLY.substitute(values) if mode == DARK else sheet


SCIENTIFIC_THEME_QSS = stylesheet(LIGHT)

# -- colour arithmetic (sRGB, WCAG contrast and OKLab lightness) ----------------------
_WHITE = (255, 255, 255)


def _hex_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _linear(channel):
    c = channel / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _luminance(rgb):
    r, g, b = (_linear(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first, second):
    """WCAG contrast ratio of two (r, g, b) colours: 1 (none) to 21 (black on white)."""
    a, b = _luminance(first), _luminance(second)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _oklch(rgb):
    r, g, b = (_linear(c) for c in rgb)
    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = (math.copysign(abs(v) ** (1 / 3), v) for v in (l_, m_, s_))
    lightness = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return lightness, math.hypot(a, b), math.atan2(b, a)


def _linear_rgb(lightness, chroma, hue):
    a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
            -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
            -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)


def _from_oklch(lightness, chroma, hue):
    """The sRGB colour of this OKLab lightness and hue; the chroma shrinks until it fits."""
    lightness = min(max(lightness, 0.0), 1.0)

    def fits(c):
        return all(-1e-4 <= v <= 1 + 1e-4 for v in _linear_rgb(lightness, c, hue))

    if not fits(chroma):
        low, high = 0.0, chroma
        for _ in range(24):
            middle = (low + high) / 2
            low, high = (middle, high) if fits(middle) else (low, middle)
        chroma = low
    out = []
    for v in _linear_rgb(lightness, chroma, hue):
        v = min(max(v, 0.0), 1.0)
        c = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
        out.append(int(round(min(max(c, 0.0), 1.0) * 255)))
    return tuple(out)


def _with_contrast(rgb, background, target):
    """Same hue and chroma; the lightness moves away from ``background`` until the contrast
    reaches ``target`` (or as far as it goes)."""
    lightness, chroma, hue = _oklch(rgb)
    lighter = _luminance(background) < 0.18
    low, high = (lightness, 1.0) if lighter else (0.0, lightness)
    for _ in range(26):
        middle = (low + high) / 2
        enough = contrast(_from_oklch(middle, chroma, hue), background) >= target
        if lighter:
            low, high = (low, middle) if enough else (middle, high)
        else:
            low, high = (middle, high) if enough else (low, middle)
    return _from_oklch(high if lighter else low, chroma, hue)


# -- the dark counterpart of a light colour ----------------------------------------------
_TOKEN_MAP = {(role, _hex_rgb(light)): _hex_rgb(dark)
              for light, dark, role in reversed(list(TOKENS.values())) if role}
_DARK_WINDOW = _hex_rgb(TOKENS["window"][1])
_DARK_PLOT = _hex_rgb(TOKENS["plot_background"][1])
_dark_cache = {}


def _dark_text(rgb, light_background=_WHITE, dark_background=_DARK_WINDOW):
    """As readable on the dark background as it was on the light one, at least 4.5:1."""
    if light_background == dark_background:
        return rgb  # its background stays, so does the text on it
    target = min(max(contrast(rgb, light_background), 4.5), 15.0)
    if contrast(rgb, dark_background) >= target:
        return rgb
    return _with_contrast(rgb, dark_background, target)


def _dark_surface(rgb, dark_window=_DARK_WINDOW):
    lightness, chroma, hue = _oklch(rgb)
    if chroma >= 0.08 and lightness < 0.9:
        return rgb  # coloured fills (buttons, badges) stay, and so does the text on them
    if lightness < 0.5:
        # Dark grey and black buttons: a little lighter, to stand out from the dark window.
        return _from_oklch(0.30 + lightness * 0.45, chroma, hue) if chroma < 0.03 else rgb
    base = _oklch(dark_window)[0]
    return _from_oklch(base + (1.0 - lightness) * 0.9, min(chroma, 0.045), hue)


def _dark_line(rgb):
    lightness, chroma, hue = _oklch(rgb)
    if lightness < 0.5 or chroma >= 0.08:
        return rgb  # coloured and dark outlines stay
    return _from_oklch(0.33 + (1.0 - lightness) * 0.55, min(chroma, 0.03), hue)


def _dark_plot_line(rgb):
    """Data and crosshair colours stay unless they would be hard to see on the dark plot."""
    if contrast(rgb, _DARK_PLOT) >= 3.5:
        return rgb
    neutral = _oklch(rgb)[1] < 0.05  # black and the slate greys
    return _with_contrast(rgb, _DARK_PLOT, 9.0 if neutral else 4.0)


def _dark(rgb, role, light_background=None, dark_background=None):
    key = (rgb, role, light_background, dark_background)
    if key in _dark_cache:
        return _dark_cache[key]
    if role == "text" and light_background is not None and light_background == dark_background:
        mapped = rgb  # its background stays (a coloured button), so does the text on it
    else:
        mapped = _TOKEN_MAP.get((role, rgb))
        if mapped is None and role == "plot_text":
            mapped = _TOKEN_MAP.get(("text", rgb))  # red, amber, green... as in the tabs' labels
    if mapped is None:
        if role == "text":
            mapped = _dark_text(rgb, light_background or _WHITE, dark_background or _DARK_WINDOW)
        elif role == "surface":
            mapped = _dark_surface(rgb)
        elif role == "line":
            mapped = _dark_line(rgb)
        elif role == "plot_surface":
            mapped = _dark_surface(rgb, _DARK_PLOT)
        elif role == "plot_text":
            mapped = _dark_text(rgb, _WHITE, _DARK_PLOT)
        elif role == "plot_line":
            mapped = _dark_plot_line(rgb)
        else:
            raise ValueError(f"unknown colour role {role!r}")
    _dark_cache[key] = mapped
    return mapped


# -- colours in stylesheets ----------------------------------------------------------------
_COLOR = re.compile(r"#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|\brgba?\([^)]*\)|\b[a-zA-Z]+\b")
_ROLES = {"color": "text", "selection-color": "selection_text", "background": "surface",
          "background-color": "surface", "alternate-background-color": "surface",
          "selection-background-color": "surface", "gridline-color": "line", "outline": "line",
          "outline-color": "line"}
_NOT_COLOURS = {"transparent", "none", "solid", "dashed", "dotted", "double", "groove", "ridge",
                "inset", "outset", "inherit", "palette"}


def _role_of(name):
    if name in _ROLES:
        return _ROLES[name]
    if name.startswith("border") and not name.endswith(("radius", "width", "style", "image")):
        return "line"
    return None


def _parse(text):
    """(r, g, b, alpha 0-1, kind) of a colour as written in a stylesheet, or None."""
    if text.startswith("#"):
        digits = text[1:]
        if len(digits) == 3:
            digits = "".join(c * 2 for c in digits)
        if len(digits) == 8:  # #AARRGGBB, as Qt writes it
            return (*_hex_rgb(digits[2:]), int(digits[:2], 16) / 255.0, "argb")
        return (*_hex_rgb(digits), 1.0, "hex")
    if text[:3].lower() == "rgb":
        parts = [p.strip() for p in text[text.index("(") + 1:-1].split(",")]
        try:
            rgb = tuple(min(max(int(round(float(p.rstrip("%")) * (2.55 if p.endswith("%") else 1))), 0), 255)
                        for p in parts[:3])
        except ValueError:
            return None
        alpha = 1.0
        if len(parts) > 3:
            try:
                alpha = float(parts[3].rstrip("%")) / (100.0 if parts[3].endswith("%") else 255.0)
            except ValueError:
                alpha = 1.0
        return (*rgb, alpha, "rgb")
    if text.lower() in _NOT_COLOURS or not QtGui.QColor.isValidColorName(text):
        return None
    color = QtGui.QColor(text)
    return (color.red(), color.green(), color.blue(), color.alphaF(), "name")


def _write(original, rgb, before=None):
    """``rgb`` written the way ``original`` was (alpha kept); an unchanged colour as it was."""
    if rgb == before:
        return original
    if original.startswith("#") and len(original) == 9:
        return original[:3] + _rgb_hex(rgb)[1:]
    if original[:3].lower() == "rgb":
        parts = [p.strip() for p in original[original.index("(") + 1:-1].split(",")]
        head = original[:original.index("(")]
        return f"{head}({', '.join(str(c) for c in rgb)}{''.join(', ' + p for p in parts[3:])})"
    return _rgb_hex(rgb)


def _first_colour(value):
    for match in _COLOR.finditer(value):
        parsed = _parse(match.group())
        if parsed is not None:
            return parsed
    return None


def _property(name):
    return name.split("*/")[-1].strip().lower()  # a comment may come before the property


def _declarations_dark(text):
    parts = text.split(";")
    surfaces = {}
    for part in parts:
        name, colon, value = part.partition(":")
        name = _property(name)
        if colon and name in ("background", "background-color", "selection-background-color"):
            parsed = _first_colour(value)
            if parsed is not None and parsed[3] >= 0.5:
                rgb = tuple(parsed[:3])
                surfaces["selection" if name.startswith("selection") else "own"] = (rgb, _dark(rgb, "surface"))
    out = []
    for part in parts:
        name, colon, value = part.partition(":")
        role = _role_of(_property(name)) if colon else None
        if role is None:
            out.append(part)
            continue
        if role == "selection_text":
            if "selection" not in surfaces:
                out.append(part)
                continue
            role, background = "text", surfaces["selection"]
        else:
            background = surfaces.get("own", (_WHITE, _DARK_WINDOW))

        def swap(match, role=role, background=background):
            parsed = _parse(match.group())
            if parsed is None:
                return match.group()
            rgb = tuple(parsed[:3])
            shown = _dark(rgb, "text", *background) if role == "text" else _dark(rgb, role)
            return _write(match.group(), shown, rgb)

        out.append(name + colon + _COLOR.sub(swap, value))
    return ";".join(out)


_sheet_cache = {}


def translate(sheet, mode=None):
    """``sheet``, written for the light theme, as shown in ``mode`` (the theme in use)."""
    if not sheet or (mode or _mode) == LIGHT:
        return sheet
    cached = _sheet_cache.get(sheet)
    if cached is None:
        if sheet == SCIENTIFIC_THEME_QSS:
            cached = stylesheet(DARK)
        elif "{" not in sheet:
            cached = _declarations_dark(sheet)
        else:
            cached = re.sub(r"\{([^{}]*)\}", lambda m: "{" + _declarations_dark(m.group(1)) + "}", sheet)
        _sheet_cache[sheet] = cached
    return cached


_HTML_STYLE = re.compile(r"""(\bstyle\s*=\s*)(["'])(.*?)\2""", re.IGNORECASE | re.DOTALL)
_HTML_FONT = re.compile(r"""(<font\b[^>]*?\bcolor\s*=\s*)(["']?)(#[0-9a-fA-F]{3,8}|[a-zA-Z]+)\2""", re.IGNORECASE)
_html_cache = {}


def translate_html(text, mode=None):
    """Rich label text such as ``<span style='color:#b91c1c'>`` as shown in ``mode``."""
    if not text or (mode or _mode) == LIGHT or "<" not in text or "color" not in text.lower():
        return text
    cached = _html_cache.get(text)
    if cached is None:
        cached = _HTML_STYLE.sub(lambda m: m.group(1) + m.group(2) + _declarations_dark(m.group(3)) + m.group(2), text)
        cached = _HTML_FONT.sub(lambda m: m.group(1) + m.group(2) + adapt(m.group(3), "text", DARK) + m.group(2),
                                cached)
        _html_cache[text] = cached
    return cached


def adapt(color, role="text", mode=None):
    """A colour written for the light theme (``"#b91c1c"``, ``"white"``, QColor) as shown in
    ``mode`` (the theme in use). Roles: text, surface, line, plot_surface, plot_text, plot_line."""
    if (mode or _mode) == LIGHT:
        return color
    if isinstance(color, QtGui.QColor):
        rgb = _dark((color.red(), color.green(), color.blue()), role)
        shown = QtGui.QColor(*rgb)
        shown.setAlpha(color.alpha())
        return shown
    parsed = _parse(str(color).strip())
    if parsed is None:
        return color
    return _write(str(color).strip(), _dark(tuple(parsed[:3]), role), tuple(parsed[:3]))


# -- the theme in use --------------------------------------------------------------------
_mode = LIGHT
_SOURCE = "_g15ThemeLightStyleSheet"  # dynamic property: the sheet as the code set it
_TEXT_SOURCE = "_g15ThemeLightText"  # dynamic property: a label's rich text as the code set it
_FIXED = "_g15ThemeFixed"
_CLOSED = "_g15ThemeClosed"  # dynamic property: a window closed for good, see forget()
_original_set = None
_original_get = None
_original_set_text = None
_original_text = None
_pyqtgraph_light = None


class _Notifier(QtCore.QObject):
    changed = QtCore.pyqtSignal(str)


_notifier = None


def notifier():
    """``notifier().changed`` is emitted with the new mode after every switch."""
    global _notifier
    if _notifier is None:
        _notifier = _Notifier()
    return _notifier


def mode():
    return _mode


def _fixed(widget):
    window = widget.window()
    return bool(window is not None and window.property(_FIXED))


def forget(window):
    """``window`` was closed for good: no later switch restyles it. Its widgets stay in memory
    while anything refers to them, and restyling hidden ones takes as long as visible ones: the
    test suite, which keeps every dashboard it opened, took 7 hours instead of 10 minutes."""
    window.setProperty(_CLOSED, True)


def _widgets(root=None):
    """The widgets in ``root``, or else all of them but those of windows closed for good."""
    if root is not None:
        return [root, *root.findChildren(QtWidgets.QWidget)]
    found = []
    for widget in QtWidgets.QApplication.allWidgets():
        try:
            window = widget.window()
            if window is None or not window.property(_CLOSED):
                found.append(widget)
        except RuntimeError:
            continue  # deleted meanwhile
    return found


def install():
    """Show every stylesheet and rich label text set from Python in the theme in use (idempotent)."""
    global _original_set, _original_get, _original_set_text, _original_text
    if _original_set is not None:
        return
    _original_set, _original_get = QtWidgets.QWidget.setStyleSheet, QtWidgets.QWidget.styleSheet
    _original_set_text, _original_text = QtWidgets.QLabel.setText, QtWidgets.QLabel.text

    def setStyleSheet(widget, sheet):
        sheet = sheet or ""
        if _mode == LIGHT or _fixed(widget):
            if widget.property(_SOURCE) is not None:
                widget.setProperty(_SOURCE, None)
            _original_set(widget, sheet)
            return
        widget.setProperty(_SOURCE, sheet)
        _original_set(widget, translate(sheet, DARK))

    def styleSheet(widget):
        source = widget.property(_SOURCE)
        return _original_get(widget) if source is None else source

    def setText(label, text):
        text = text or ""
        shown = text if _mode == LIGHT or "<" not in text or _fixed(label) else translate_html(text, DARK)
        if shown is text or shown == text:
            if label.property(_TEXT_SOURCE) is not None:
                label.setProperty(_TEXT_SOURCE, None)
        else:
            label.setProperty(_TEXT_SOURCE, text)
        _original_set_text(label, shown)

    def text(label):
        source = label.property(_TEXT_SOURCE)
        return _original_text(label) if source is None else source

    QtWidgets.QWidget.setStyleSheet = setStyleSheet
    QtWidgets.QWidget.styleSheet = styleSheet
    QtWidgets.QLabel.setText = setText
    QtWidgets.QLabel.text = text


def shown_style_sheet(widget):
    """The stylesheet the widget shows, which differs from widget.styleSheet() in the dark theme."""
    return (_original_get or QtWidgets.QWidget.styleSheet)(widget)


def shown_text(label):
    """The text a label shows, which differs from label.text() for coloured rich text in the dark theme."""
    return (_original_text or QtWidgets.QLabel.text)(label)


def keep_fixed(window):
    """``window`` and the widgets in it keep their own colours in both themes (the Device Manager)."""
    window.setProperty(_FIXED, True)
    if _original_set is None:
        return
    for widget in (window, *window.findChildren(QtWidgets.QWidget)):
        if widget.window() is not window:
            continue
        source = widget.property(_SOURCE)
        if source is not None:
            widget.setProperty(_SOURCE, None)
            _original_set(widget, source)
        text = widget.property(_TEXT_SOURCE)
        if text is not None:
            widget.setProperty(_TEXT_SOURCE, None)
            _original_set_text(widget, text)


def set_mode(new_mode):
    """Switch every window (except fixed ones), its stylesheets and its plots to ``new_mode``."""
    global _mode
    if new_mode not in MODES:
        raise ValueError(f"unknown theme {new_mode!r}")
    install()
    if new_mode == _mode:
        return
    _mode = new_mode
    _restyle_widgets()
    restyle_plots()
    notifier().changed.emit(new_mode)


def _restyle_widgets():
    widgets = [w for w in _widgets() if not _fixed(w)]
    windows = [w for w in widgets if w.isWindow() and w.isVisible()]
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
    for window in windows:
        window.setUpdatesEnabled(False)
    try:
        # Windows last: a window's own sheet restyles everything in it once.
        for widget in sorted(widgets, key=lambda w: w.isWindow()):
            try:
                _restyle(widget)
            except RuntimeError:
                continue  # deleted meanwhile
    finally:
        for window in windows:
            window.setUpdatesEnabled(True)
            window.update()
        QtWidgets.QApplication.restoreOverrideCursor()


def _restyle(widget):
    if widget.property(_MENU):
        return  # a plot menu: styled when it opens (_show_menu)
    source = widget.property(_SOURCE)
    if source is None:
        source = _original_get(widget)
    if source:
        shown = translate(source, _mode)
        widget.setProperty(_SOURCE, None if _mode == LIGHT else source)
        if shown != _original_get(widget):
            _original_set(widget, shown)
    if isinstance(widget, QtWidgets.QLabel):
        text = widget.property(_TEXT_SOURCE)
        if text is None:
            text = _original_text(widget)
        shown = translate_html(text, _mode)
        widget.setProperty(_TEXT_SOURCE, None if shown == text else text)
        if shown != _original_text(widget):
            _original_set_text(widget, shown)


_MENU = "_g15ThemeMenu"  # dynamic property: a menu without a parent window, styled as it opens


def _hook_popup_menus(widgets):
    """Menus without a parent window (pyqtgraph's plot menus, hundreds of them) take the theme of
    the moment they open, so a switch does not have to restyle them all."""
    for widget in widgets:
        try:
            if (not isinstance(widget, QtWidgets.QMenu) or widget.parentWidget() is not None
                    or widget.property(_MENU) or widget.property(_SOURCE) is not None or _original_get(widget)):
                continue
            widget.setProperty(_MENU, True)
            widget.aboutToShow.connect(functools.partial(_show_menu, widget))
        except RuntimeError:
            continue  # deleted meanwhile


def _show_menu(menu):
    wanted = stylesheet(DARK) if _mode == DARK else ""
    if _original_get(menu) != wanted:
        _original_set(menu, wanted)


# -- plots ---------------------------------------------------------------------------------
_PLOT_LIGHT = "_g15_theme_light"  # attribute on pyqtgraph objects: their colours in the light theme


def _configure_pyqtgraph(pg):
    """pyqtgraph's default colours, for plots and labels made from now on."""
    global _pyqtgraph_light
    if _pyqtgraph_light is None:
        _pyqtgraph_light = (pg.getConfigOption("background"), pg.getConfigOption("foreground"))
    background, foreground = _pyqtgraph_light
    if _mode == DARK:
        pg.setConfigOptions(background=_pg_color(pg, background, "plot_surface").name(),
                            foreground=_pg_color(pg, foreground, "plot_text").name())
    else:
        pg.setConfigOptions(background=background, foreground=foreground)


def _pg_color(pg, spec, role):
    """A pyqtgraph colour spec of the light theme ('w', '#ffffff', 'default') in the dark theme."""
    if isinstance(spec, str) and spec == "default":
        spec = _pyqtgraph_light[0] if role == "plot_surface" else _pyqtgraph_light[1]
    return adapt(pg.mkColor(spec), role, DARK)


def _pen(pg, pen, role):
    if pen is None:
        return None
    pen = QtGui.QPen(pg.mkPen(pen))
    if pen.style() != QtCore.Qt.PenStyle.NoPen:
        pen.setColor(adapt(pen.color(), role, DARK))
    return pen


def _brush(pg, brush, role):
    if brush is None or isinstance(brush, (list, tuple)) and brush and not isinstance(brush[0], (int, float)):
        return brush
    brush = QtGui.QBrush(pg.mkBrush(brush))
    if brush.style() != QtCore.Qt.BrushStyle.NoBrush:
        brush.setColor(adapt(brush.color(), role, DARK))
    return brush


def restyle_plots(root=None):
    """pyqtgraph plots in ``root`` (every window by default) in the theme in use: background,
    axes and their grid, tick labels, titles, labels, text, crosshairs and data pens. A plot that
    was never dark is left as the tab drew it."""
    try:
        import pyqtgraph as pg
    except ImportError:
        return
    _configure_pyqtgraph(pg)
    for view in _widgets(root):
        try:
            if isinstance(view, pg.GraphicsView) and not _fixed(view):
                _style_view(pg, view)
        except RuntimeError:
            continue  # deleted meanwhile
    if _original_set is not None and _mode == DARK:
        _hook_popup_menus(QtWidgets.QApplication.allWidgets())  # they belong to no window


def _remember(item, read):
    """The item's light colours (recorded the first time it turns dark), or None."""
    saved = getattr(item, _PLOT_LIGHT, None)
    if saved is None and _mode == DARK:
        saved = read()
        setattr(item, _PLOT_LIGHT, saved)
    return saved


def _style_view(pg, view):
    dark = _mode == DARK
    saved = _remember(view, lambda: {"background": view._background})
    if saved is not None:
        background = saved["background"]
        view.setBackground(_pg_color(pg, background, "plot_surface").name() if dark and background is not None
                           else background)
    scene = view.scene()
    if scene is None:
        return
    for item in scene.items():
        try:
            _style_item(pg, item, dark)
        except (RuntimeError, TypeError, AttributeError, KeyError):
            continue  # an item type this does not know in detail keeps its colours


def _style_item(pg, item, dark):
    if isinstance(item, pg.AxisItem):
        saved = _remember(item, lambda: {"pen": getattr(item, "_pen", None), "text": getattr(item, "_textPen", None),
                                         "label": dict(item.labelStyle)})
        if saved is None:
            return
        foreground = pg.mkPen(_pyqtgraph_light[1])
        if dark:
            item.setPen(_pen(pg, saved["pen"] if saved["pen"] is not None else foreground, "plot_line"))
            item.setTextPen(_pen(pg, saved["text"] if saved["text"] is not None else foreground, "plot_text"))
        else:
            item.setPen(saved["pen"] if saved["pen"] is not None else foreground)
            item.setTextPen(saved["text"] if saved["text"] is not None else foreground)
            item.labelStyle = dict(saved["label"])
            item._updateLabel()
    elif isinstance(item, pg.LabelItem):
        saved = _remember(item, lambda: {"color": item.opts.get("color")})
        if saved is None:
            return
        if dark:
            color = saved["color"] if saved["color"] is not None else _pyqtgraph_light[1]
            item.setText(item.text, color=_pg_color(pg, color, "plot_text"))
        else:
            item.opts["color"] = saved["color"]
            item.setText(item.text)
    elif isinstance(item, pg.TextItem):
        saved = _remember(item, lambda: {"color": QtGui.QColor(item.color)})
        if saved is not None:
            item.setColor(adapt(saved["color"], "plot_text", DARK) if dark else saved["color"])
    elif isinstance(item, pg.InfiniteLine):
        saved = _remember(item, lambda: {"pen": QtGui.QPen(item.pen), "hover": QtGui.QPen(item.hoverPen)})
        if saved is not None:
            item.setPen(_pen(pg, saved["pen"], "plot_line") if dark else saved["pen"])
            item.setHoverPen(_pen(pg, saved["hover"], "plot_line") if dark else saved["hover"])
    elif isinstance(item, pg.PlotDataItem):
        keys = ("pen", "shadowPen", "symbolPen", "symbolBrush")
        saved = _remember(item, lambda: {key: item.opts.get(key) for key in keys})
        if saved is None:
            return
        if saved["pen"] is not None:
            item.setPen(_pen(pg, saved["pen"], "plot_line") if dark else saved["pen"])
        if saved["shadowPen"] is not None:
            item.setShadowPen(_pen(pg, saved["shadowPen"], "plot_line") if dark else saved["shadowPen"])
        if saved["symbolPen"] is not None:
            item.setSymbolPen(_pen(pg, saved["symbolPen"], "plot_line") if dark else saved["symbolPen"])
        if saved["symbolBrush"] is not None:
            item.setSymbolBrush(_brush(pg, saved["symbolBrush"], "plot_line") if dark else saved["symbolBrush"])
    elif isinstance(item, (pg.PlotCurveItem, pg.ScatterPlotItem)):
        if isinstance(item.parentItem(), pg.PlotDataItem):
            return  # styled through its PlotDataItem
        saved = _remember(item, lambda: {"pen": item.opts.get("pen"), "brush": item.opts.get("brush")})
        if saved is None:
            return
        if saved["pen"] is not None:
            item.setPen(_pen(pg, saved["pen"], "plot_line") if dark else saved["pen"])
        if saved["brush"] is not None and isinstance(item, pg.ScatterPlotItem):
            item.setBrush(_brush(pg, saved["brush"], "plot_line") if dark else saved["brush"])


# -- the saved choice ------------------------------------------------------------------
def preferences_path(code_dir=None):
    return Path(code_dir if code_dir is not None else CODE_DIR) / PREFERENCES_FILENAME


def _read_choice(code_dir=None):
    """The saved theme, or None when there is no readable choice."""
    try:
        data = json.loads(preferences_path(code_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data["theme"] if isinstance(data, dict) and data.get("theme") in MODES else None


def saved_mode(code_dir=None):
    """The theme saved by the dashboard's switch; light when there is none or it is unreadable."""
    return _read_choice(code_dir) or LIGHT


def save_mode(new_mode, code_dir=None):
    """Keep ``new_mode`` for the next start: a new file, then a rename (other entries stay)."""
    if new_mode not in MODES:
        raise ValueError(f"unknown theme {new_mode!r}")
    path = preferences_path(code_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data["theme"] = new_mode
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".gui_preferences.",
                                     suffix=".tmp", delete=False) as handle:
        handle.write(json.dumps(data, indent=2))
        temporary = handle.name
    try:
        os.replace(temporary, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(temporary)
        raise


class SavedModeFollower(QtCore.QObject):
    """Switch when another program (the dashboard) saves a new choice; used by the Data plotter."""

    def __init__(self, code_dir=None, parent=None):
        super().__init__(parent)
        self.path = preferences_path(code_dir)
        self.code_dir = code_dir
        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.addPath(str(self.path.parent))
        if self.path.exists():
            self.watcher.addPath(str(self.path))
        self.watcher.fileChanged.connect(self.check)
        self.watcher.directoryChanged.connect(self.check)

    def check(self, *_args):
        if self.path.exists() and str(self.path) not in self.watcher.files():
            self.watcher.addPath(str(self.path))  # a rename replaced the watched file
        saved = _read_choice(self.code_dir)  # None while the file is being replaced: wait for the next change
        if saved is not None and saved != _mode:
            set_mode(saved)
