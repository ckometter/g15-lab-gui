"""The IV channel pages of the Vector Map and Scalar Map tabs (since 8 Dec 2026).

As in the Dual-Gate sweep, each gate, V1 and V2, has a page next to the map's own: the current its
output carried at each measured point, as a map over the scan's X and Y with a crosshair of its own,
and two slices through the crosshair, the current against Y at its X (top right) and against X at
its Y (bottom left). Click the map to move the crosshair, or drag its lines.

The map reads a Keysight channel at every point while its output is on, and records 0 A while it is
off, as the Dual-Gate sweep does (dgs_gate_outputs.read_gate_point). A uVoltDAQ DAC has no current
readback, and without a Keysight a gate that drives nothing has nothing to read it with: those
currents are NaN, as is one that could not be read. A page whose measured points carry no current
says so in its title and its tab. Points not measured yet are left out of the maps and slices.
"""
import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from measurements.utils import EnhancedViewBox, configure_plot_axes, grid_rect, update_current_slice

# The crosshair colours of the Dual-Gate sweep's IV channel 1 and 2.
CROSSHAIR_COLORS = {1: "#ea580c", 2: "#16a34a"}


def tab_text(axis, has_current=True):
    return f"IV channel {axis}" + ("" if has_current else " (no current)")


def current_levels(values):
    """Colour limits of the finite currents; one value alone gets a narrow band around it."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1e-12
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        pad = max(abs(low) * 0.05, 1e-12)
        low, high = low - pad, high + pad
    return low, high


def axis_span(coordinates):
    """The plotted range of one scan axis, as update_current_slice pads a single point."""
    low, high = float(np.min(coordinates)), float(np.max(coordinates))
    if low == high:
        pad = max(abs(low) * .01, .01)
        low, high = low - pad, high + pad
    return low, high


def style_plot(plot):
    """The map tabs' plot style (their apply_theme)."""
    configure_plot_axes(plot)
    plot.setBackground("#ffffff")
    for side in ("left", "bottom"):
        plot.getAxis(side).setPen(pg.mkPen("#334155"))
        plot.getAxis(side).setTextPen(pg.mkPen("#334155"))
    plot.showGrid(x=False, y=False)


class CurrentPage(QtWidgets.QWidget):
    """IV channel ``axis``: gate V{axis}'s current map, its crosshair and the two slices, added as
    a tab of ``tabs``. ``window`` holds the scan (x_coords, y_coords, data_measured_mask and
    data_current_ch1 or 2) and makes the colour bar (setup_histogram_lut). It is kept as
    ``map_window``: an attribute ``window`` would hide QWidget.window(), which the theme calls."""

    def __init__(self, window, axis, tabs):
        super().__init__()
        self.map_window, self.axis, self.tabs = window, axis, tabs
        self.title = f"V{axis} Current Heatmap"
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(6)

        self.heatmap = pg.PlotWidget(viewBox=EnhancedViewBox(), title=self.title)
        view = self.heatmap.getViewBox()
        view.setMouseEnabled(x=True, y=True)
        view.enableAutoRange(enable=False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.heatmap.addItem(self.image)
        self.colorbar = window.setup_histogram_lut(self.heatmap, self.image, interactive=True)
        pen = pg.mkPen(CROSSHAIR_COLORS[axis], width=2)
        self.cross_v = pg.InfiniteLine(angle=90, movable=True, pen=pen)
        self.cross_h = pg.InfiniteLine(angle=0, movable=True, pen=pen)
        for line in (self.cross_v, self.cross_h):
            self.heatmap.addItem(line)
            line.sigPositionChanged.connect(self.refresh_slices)
        view.originalMouseClickEvent = view.mouseClickEvent
        view.mouseClickEvent = self.map_clicked
        layout.addWidget(self.heatmap, 0, 0)

        self.y_slice, self.y_curve = self.slice_plot("Slice at fixed X", "#d97706")
        self.x_slice, self.x_curve = self.slice_plot("Slice at fixed Y", "#2563eb")
        layout.addWidget(self.y_slice, 0, 1)
        layout.addWidget(self.x_slice, 1, 0)
        layout.addWidget(QtWidgets.QWidget(), 1, 1)
        for plot in self.plots():
            style_plot(plot)
        tabs.addTab(self, tab_text(axis))

    @staticmethod
    def slice_plot(title, color):
        plot = pg.PlotWidget(viewBox=EnhancedViewBox(), title=title)
        view = plot.getViewBox()
        view.setMouseEnabled(x=True, y=True)
        view.enableAutoRange(axis="x", enable=False)
        view.enableAutoRange(axis="y", enable=True)
        curve = plot.plot(pen=pg.mkPen(color, width=2))
        plot.setLabel("left", "Current", units="A")
        return plot, curve

    def plots(self):
        return self.heatmap, self.y_slice, self.x_slice

    # -- the scan
    def grid(self):
        """(currents, measured mask, x, y) of the window's scan, or None when there is none, or
        when the Scan area's boxes already describe another grid than the data's."""
        window = self.map_window
        currents = getattr(window, f"data_current_ch{self.axis}", None)
        mask, x, y = window.data_measured_mask, window.x_coords, window.y_coords
        if currents is None or mask is None or x is None or y is None:
            return None
        currents, mask = np.asarray(currents, dtype=float), np.asarray(mask, dtype=bool)
        if currents.shape != mask.shape or mask.shape != (len(y), len(x)):
            return None
        return currents, mask, np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    # -- drawing
    def reset_bounds(self, x_label, y_label):
        """Axis labels and ranges of the scan in the boxes (the window's x_coords and y_coords)."""
        self.heatmap.setLabel("bottom", x_label)
        self.heatmap.setLabel("left", y_label)
        self.x_slice.setLabel("bottom", x_label)
        self.y_slice.setLabel("bottom", y_label)
        x, y = self.map_window.x_coords, self.map_window.y_coords
        if x is None or y is None or not len(x) or not len(y):
            return
        rect = grid_rect(x, y)
        if self.image.image is not None:
            self.image.setRect(rect)
        area = rect.normalized()
        self.heatmap.setLimits(xMin=area.left(), xMax=area.right(), yMin=area.top(), yMax=area.bottom())
        self.heatmap.setRange(xRange=(area.left(), area.right()), yRange=(area.top(), area.bottom()), padding=0)
        for plot, coordinates in ((self.x_slice, x), (self.y_slice, y)):
            view = plot.getViewBox()
            view._current_user_zoom = False  # a new scan fits its slices again
            low, high = axis_span(coordinates)
            view.update_bounds(low, high, None, None)
            view.setRange(xRange=(low, high), padding=0)

    def clear(self):
        """No point measured yet: an empty map and empty slices."""
        self.image.clear()
        self.image.setVisible(True)
        self.x_curve.clear()
        self.y_curve.clear()
        self.show_title(True)

    def redraw(self):
        """The current of every measured point, and the slices through the crosshair."""
        grid = self.grid()
        if grid is None:
            return
        currents, mask, x, y = grid
        if not mask.any():
            self.clear()
            return
        measured = currents[mask]
        has_current = bool(np.isfinite(measured).any())
        self.image.setVisible(has_current)
        self.show_title(has_current)
        if has_current:
            self.image.setImage(np.where(mask, currents, np.nan))
            self.image.setRect(grid_rect(x, y))
            self.colorbar.setLevels(*current_levels(measured))
        self.refresh_slices()

    def show_title(self, has_current):
        text = self.title if has_current else f"{self.title}: no current readback"
        if self.heatmap.getPlotItem().titleLabel.text != text:
            self.heatmap.setTitle(text)
        index = self.tabs.indexOf(self)
        if index >= 0 and self.tabs.tabText(index) != tab_text(self.axis, has_current):
            self.tabs.setTabText(index, tab_text(self.axis, has_current))

    def refresh_slices(self, *_args):
        grid = self.grid()
        if grid is None or not grid[1].any():
            return
        currents, mask, x, y = grid
        ix = int(np.argmin(np.abs(x - self.cross_v.value())))
        iy = int(np.argmin(np.abs(y - self.cross_h.value())))
        update_current_slice(self.x_slice, self.x_curve, x, currents[iy, :], mask[iy, :])
        update_current_slice(self.y_slice, self.y_curve, y, currents[:, ix], mask[:, ix])

    # -- the crosshair
    def place_crosshair(self, x, y):
        for line, value in ((self.cross_v, x), (self.cross_h, y)):
            line.blockSignals(True)
            line.setValue(value)
            line.blockSignals(False)
        self.refresh_slices()

    def map_clicked(self, ev):
        view = self.heatmap.getViewBox()
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            point = view.mapSceneToView(ev.scenePos())
            self.place_crosshair(point.x(), point.y())
            ev.accept()
        else:
            view.originalMouseClickEvent(ev)

    # -- View Control
    def autoscale(self, mode, heatmap=True, y_slice=True, x_slice=True):
        """Autoscale Now on this page: ``mode`` 'both', 'x' or 'y' (any case)."""
        mode = str(mode).lower()
        for plot, chosen in ((self.heatmap, heatmap), (self.y_slice, y_slice), (self.x_slice, x_slice)):
            if not chosen:
                continue
            view = plot.getViewBox()
            if mode == "x":
                view.enableAutoRange(axis=pg.ViewBox.XAxis, enable=True)
            elif mode == "y":
                view.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)
            elif mode == "both":
                view.enableAutoRange(enable=True)


class MapCurrentPages:
    """Mixin for PhotoluminescenceMapWindow and ScalarMapWindow: their IV channel pages, after the
    map's own page in the QTabWidget ``right_panel``."""

    def build_current_pages(self):
        self.current_pages = tuple(CurrentPage(self, axis, self.right_panel) for axis in (1, 2))

    def reset_current_pages(self, x_label, y_label):
        for page in getattr(self, "current_pages", ()):
            page.reset_bounds(x_label, y_label)

    def clear_current_pages(self):
        for page in self.current_pages:
            page.clear()

    def redraw_current_pages(self, x=None, y=None):
        """Redraw both pages; with ``x`` and ``y`` their crosshairs move there first (the first
        point of a scan, or of a file)."""
        for page in self.current_pages:
            if x is not None and y is not None:
                page.place_crosshair(x, y)
            page.redraw()

    def current_page_shown(self):
        """The IV channel page on show, or None while the map's own page is."""
        widget = self.right_panel.currentWidget()
        return next((page for page in self.current_pages if page is widget), None)
