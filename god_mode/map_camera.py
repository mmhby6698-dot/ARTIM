"""Camera maths for the single world map (no Tk here, so it is easy to test).

The world is a torus of ``n`` x ``n`` cells. The camera stores the world
position (in cells, floats) that sits at the centre of the canvas and a scale
in pixels per cell. Screen = canvas_centre + wrapped_delta(world - centre) * scale.
"""

from __future__ import annotations

import math

TARGET_CELLS = 50.0      # default view shows about 50 x 50 cells ...
TARGET_PX = 12.0         # ... at about 12 px per cell when the canvas is big enough
MAX_PX = 30.0            # closest zoom
MIN_PX_FLOOR = 1.0


def wrap_delta(d: float, n: float) -> float:
    """Shortest signed distance on a torus of size n (result in [-n/2, n/2))."""
    return (d + n / 2.0) % n - n / 2.0


class MapCamera:
    def __init__(self, world_size: int = 48):
        self.n = int(world_size)
        self.cx = self.n / 2.0
        self.cy = self.n / 2.0
        self.scale = TARGET_PX
        self.follow = True
        self.view_w = 700
        self.view_h = 500
        self._default_done = False

    # ------------------------------------------------------------ limits
    def fit_scale(self) -> float:
        """Pixels per cell at which the whole world exactly fits the canvas."""
        return max(MIN_PX_FLOOR, min(self.view_w, self.view_h) / float(self.n))

    def min_scale(self) -> float:
        return self.fit_scale()

    def max_scale(self) -> float:
        return max(MAX_PX, self.fit_scale())

    def default_scale(self) -> float:
        """Medium zoom: about 12 px per cell, but never below the whole-world fit
        and never so close that fewer than ~20 cells fit across the short side."""
        fit = self.fit_scale()
        short = min(self.view_w, self.view_h)
        want = min(TARGET_PX, short / 20.0)
        return self.clamp_scale(max(fit, want))

    def clamp_scale(self, s: float) -> float:
        return max(self.min_scale(), min(self.max_scale(), float(s)))

    def set_viewport(self, w: int, h: int) -> None:
        w, h = max(1, int(w)), max(1, int(h))
        if (w, h) != (self.view_w, self.view_h):
            self.view_w, self.view_h = w, h
            if not self._default_done:
                self.scale = self.default_scale()
                self._default_done = True
            else:
                self.scale = self.clamp_scale(self.scale)

    def reset_default(self) -> None:
        self.scale = self.default_scale()
        self.follow = True

    # -------------------------------------------------------- transforms
    def world_to_screen(self, x: float, y: float):
        dx = wrap_delta(x - self.cx, self.n)
        dy = wrap_delta(y - self.cy, self.n)
        return self.view_w / 2.0 + dx * self.scale, self.view_h / 2.0 + dy * self.scale

    def screen_to_world(self, sx: float, sy: float):
        x = self.cx + (sx - self.view_w / 2.0) / self.scale
        y = self.cy + (sy - self.view_h / 2.0) / self.scale
        return x % self.n, y % self.n

    def visible_cells(self):
        """Range of integer offsets (relative to the centre cell) that touch the canvas."""
        half_x = self.view_w / 2.0 / self.scale
        half_y = self.view_h / 2.0 / self.scale
        return half_x, half_y

    # ------------------------------------------------------------ actions
    def zoom_at(self, factor: float, sx: float = None, sy: float = None) -> None:
        """Multiply the scale; keep the world point under (sx, sy) fixed."""
        old = self.scale
        new = self.clamp_scale(old * factor)
        if abs(new - old) < 1e-12:
            return
        if sx is None:
            sx, sy = self.view_w / 2.0, self.view_h / 2.0
        wx, wy = self.screen_to_world(sx, sy)
        self.scale = new
        # centre so that wx,wy lands on sx,sy again
        self.cx = (wx - (sx - self.view_w / 2.0) / new) % self.n
        self.cy = (wy - (sy - self.view_h / 2.0) / new) % self.n

    def pan_pixels(self, dx_px: float, dy_px: float) -> None:
        """Drag the map by (dx_px, dy_px) screen pixels (content follows the mouse)."""
        self.cx = (self.cx - dx_px / self.scale) % self.n
        self.cy = (self.cy - dy_px / self.scale) % self.n
        self.follow = False

    def center_on(self, x: float, y: float) -> None:
        self.cx = (x + 0.5) % self.n
        self.cy = (y + 0.5) % self.n

    def fit_world(self) -> None:
        self.scale = self.fit_scale()
        self.cx = self.cy = self.n / 2.0
        self.follow = False

    def is_whole_world(self) -> bool:
        return self.scale <= self.fit_scale() * 1.001

    def percent(self) -> int:
        return int(round(100.0 * self.scale / max(1e-9, self.fit_scale())))
