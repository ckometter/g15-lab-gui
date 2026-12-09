import pyqtgraph as pg
from PyQt6 import QtCore


def configure_plot_axes(plot):
    """Adaptive numeric ticks, with voltage labels consistently expressed in V.

    Formatting only: leave data, ranges, view links and hardware untouched.
    Current and power axes retain their useful nA/uA and nW/uW prefixes.
    """
    for side in ('bottom', 'left'):
        axis = plot.getAxis(side)
        axis.setTicks(None)
        axis.setTickSpacing()  # Recompute spacing for each visible range.
        axis.setTickDensity(1.5)
        axis.setStyle(autoExpandTextSpace=True, autoReduceTextSpace=True,
                      hideOverlappingLabels=True)
        if axis.labelUnits == 'V':
            # Disabling auto-prefixes still recalculates once from the current
            # range, which can leave a stale mV scale behind.
            if hasattr(axis, 'setSIPrefixEnableRanges'):  # pyqtgraph >= 0.14
                # Clear any previous mV scale as well as preventing future changes.
                axis.setSIPrefixEnableRanges(())
                axis.enableAutoSIPrefix(False)
            else:  # pyqtgraph 0.13 has no prefix ranges: undo that recalculation.
                axis.enableAutoSIPrefix(False)
                axis.autoSIPrefixScale = 1.0
                axis.labelUnitPrefix = ''
                axis._updateLabel()


def grid_rect(x_coords, y_coords):
    """Where a row-major image of a [y, x] grid goes: from the first to the last coordinate of each
    axis, so that a scan typed from high to low is not drawn mirrored (a negative width flips the
    image); 1 wide along an axis of a single point."""
    x0, x1 = float(x_coords[0]), float(x_coords[-1])
    y0, y1 = float(y_coords[0]), float(y_coords[-1])
    return QtCore.QRectF(x0, y0, (x1 - x0) or 1.0, (y1 - y0) or 1.0)


def update_current_slice(plot, curve, coordinates, currents, measured):
    """Draw only acquired points and scale current axes in their actual units."""
    import numpy as np
    x, y = np.asarray(coordinates), np.asarray(currents)
    valid = np.asarray(measured, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    curve.setData(x, np.where(valid, y, np.nan), connect='finite')
    vb = plot.getViewBox()
    # Older reset code disables autoRange after setting a manual Y range.
    # Fit on each update until the user explicitly zooms/pans the plot.
    if not getattr(vb, '_current_zoom_connected', False):
        vb._current_user_zoom = getattr(vb, '_current_user_zoom', False)
        vb._current_zoom_connected = True
        vb.sigRangeChangedManually.connect(lambda axes: setattr(vb, '_current_user_zoom', True))
    if vb._current_user_zoom or not np.any(valid):
        return
    x0, x1 = float(np.min(x)), float(np.max(x))
    if x0 == x1:
        padding = max(abs(x0) * .01, .01)
        x0, x1 = x0 - padding, x1 + padding
    y0, y1 = float(np.min(y[valid])), float(np.max(y[valid]))
    padding = max((y1 - y0) * .05, abs(y0) * .05, abs(y1) * .05, 1e-12)
    vb.update_bounds(x0, x1, None, None)
    vb.setRange(xRange=(x0, x1), yRange=(y0 - padding, y1 + padding), padding=0)


class EnhancedViewBox(pg.ViewBox):
    """Custom ViewBox to provide axis‑specific mouse‑wheel zooming with limits.

    * Scrolling inside the plot area zooms both X and Y.
    * Scrolling over the bottom axis label zooms X only.
    * Scrolling over the left axis label zooms Y only.
    * Zoom range is clamped to user‑defined bounds (set via ``update_bounds``).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.x_limits = None  # (min, max)
        self.y_limits = None  # (min, max)

    def update_bounds(self, x_min, x_max, y_min, y_max):
        """Update the permissible zoom bounds.
        The view will never go outside these ranges.
        """
        self.x_limits = (x_min, x_max)
        self.y_limits = (y_min, y_max)
        # Ensure current view respects new bounds
        self.enforce_limits()

    def enforce_limits(self):
        vr = self.state.get('viewRange', None)
        if not vr:
            return
        x_range, y_range = vr
        x0, x1 = x_range
        y0, y1 = y_range
        if self.x_limits:
            if self.x_limits[0] is not None:
                x0 = max(x0, self.x_limits[0])
            if self.x_limits[1] is not None:
                x1 = min(x1, self.x_limits[1])
        if self.y_limits:
            if self.y_limits[0] is not None:
                y0 = max(y0, self.y_limits[0])
            if self.y_limits[1] is not None:
                y1 = min(y1, self.y_limits[1])
        self.setXRange(x0, x1, padding=0)
        self.setYRange(y0, y1, padding=0)

    def get_plot_item(self):
        p = self.parentItem()
        while p is not None:
            if hasattr(p, 'getAxis'):
                return p
            p = p.parentItem()
        return None

    def wheelEvent(self, ev: QtCore.QEvent, axis=None):
        # Determine zoom factor based on wheel direction
        if hasattr(ev, 'angleDelta') and ev.angleDelta() is not None:
            delta = ev.angleDelta().y()
        else:
            delta = ev.delta()
        if delta == 0:
            ev.accept()
            return
        factor = 0.8 if delta > 0 else 1.25  # wheel up = zoom in
        # Identify cursor location relative to the ViewBox bounding rect
        scene_pos = ev.scenePos()
        vb_rect = self.sceneBoundingRect()
        x = scene_pos.x()
        y = scene_pos.y()

        margin = 30  # Pixels of margin to extend axis detection area
        # Check axis using parameter or bounding rect logic
        is_bottom = (axis == 0) or ((y > vb_rect.bottom()) and (vb_rect.left() - margin <= x <= vb_rect.right() + margin))
        is_left = (axis == 1) or ((x < vb_rect.left()) and (vb_rect.top() - margin <= y <= vb_rect.bottom() + margin))
        # Current view ranges
        x_range, y_range = self.state['viewRange']
        x0, x1 = x_range
        y0, y1 = y_range
        # Get mouse position in view (data) coordinates
        mouse_in_view = self.mapSceneToView(scene_pos)
        mx = mouse_in_view.x()
        my = mouse_in_view.y()

        if is_bottom:
            # Zoom X only centered at mouse X
            new_x0 = mx - (mx - x0) * factor
            new_x1 = mx + (x1 - mx) * factor
            new_y0, new_y1 = y0, y1
        elif is_left:
            # Zoom Y only centered at mouse Y
            new_y0 = my - (my - y0) * factor
            new_y1 = my + (y1 - my) * factor
            new_x0, new_x1 = x0, x1
        else:
            # Zoom both axes centered at mouse position
            new_x0 = mx - (mx - x0) * factor
            new_x1 = mx + (x1 - mx) * factor
            new_y0 = my - (my - y0) * factor
            new_y1 = my + (y1 - my) * factor
        # Apply limits if defined
        if self.x_limits:
            if self.x_limits[0] is not None:
                new_x0 = max(new_x0, self.x_limits[0])
            if self.x_limits[1] is not None:
                new_x1 = min(new_x1, self.x_limits[1])
        if self.y_limits:
            if self.y_limits[0] is not None:
                new_y0 = max(new_y0, self.y_limits[0])
            if self.y_limits[1] is not None:
                new_y1 = min(new_y1, self.y_limits[1])
        # Update view
        self.setXRange(new_x0, new_x1, padding=0)
        self.setYRange(new_y0, new_y1, padding=0)
        axes = [True, False] if is_bottom else [False, True] if is_left else [True, True]
        self.sigRangeChangedManually.emit(axes)
        ev.accept()


def calculate_expected_duration(
    v_points,  # List of (v1, v2) tuples in sequence
    b_points,  # List of B-field values in sequence
    exposure_time,
    settling_time,
    num_spectra,
    sweep_rate_b,  # T/s
    initial_b,
    initial_v1=0.0,
    initial_v2=0.0,
    ramp_rate_v1=None,  # V/s or A/s
    ramp_rate_v2=None,  # V/s or A/s
    max_step_v1=0.1,
    delay_v1=0.05,
    max_step_v2=0.1,
    delay_v2=0.05
):
    """
    Calculate the total expected duration of a 2D measurement sweep.
    Includes settling delay, multi-exposure acquisition times, camera readout/comm overheads,
    and simulated voltage/field travel times.
    """
    total_points = len(v_points)
    
    # 1. Measurement time per point (settling + exposure + CCD readout + TCP/IP latency)
    ccd_readout_overhead = 2.05
    comm_overhead = 0.05
    point_meas_time = settling_time + (num_spectra * (exposure_time + ccd_readout_overhead)) + comm_overhead
    total_meas_time = total_points * point_meas_time

    # 2. Voltage ramping time
    def get_ramp_time_v1(diff):
        if abs(diff) < 1e-6:
            return 0.04  # visa query read overhead even for no voltage change
        if ramp_rate_v1 is not None and ramp_rate_v1 > 0:
            return 0.04 + abs(diff) / ramp_rate_v1
        else:
            steps = max(1, int(abs(diff) / max_step_v1))
            return 0.04 + steps * (delay_v1 + 0.015) + 0.015

    def get_ramp_time_v2(diff):
        if abs(diff) < 1e-6:
            return 0.04  # visa query read overhead even for no voltage change
        if ramp_rate_v2 is not None and ramp_rate_v2 > 0:
            return 0.04 + abs(diff) / ramp_rate_v2
        else:
            steps = max(1, int(abs(diff) / max_step_v2))
            return 0.04 + steps * (delay_v2 + 0.015) + 0.015

    total_volt_ramp_time = 0.0
    prev_v1 = initial_v1
    prev_v2 = initial_v2
    for v1, v2 in v_points:
        total_volt_ramp_time += get_ramp_time_v1(v1 - prev_v1)
        total_volt_ramp_time += get_ramp_time_v2(v2 - prev_v2)
        prev_v1 = v1
        prev_v2 = v2

    # 3. B-field travel time
    total_b_ramp_time = 0.0
    prev_b = initial_b
    for b in b_points:
        if abs(b - prev_b) > 1e-6:
            total_b_ramp_time += abs(b - prev_b) / sweep_rate_b
            prev_b = b

    return total_meas_time + total_volt_ramp_time + total_b_ramp_time
