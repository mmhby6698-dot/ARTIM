"""Stable, visually distinct colours per species (v0.10).

The hue follows the golden-angle sequence (≈137.508°), which spreads
successive species as far apart on the colour wheel as possible. Each species
signature gets the next index the first time it is seen, so descendants keep
their species colour and new species get a new one. Saturation/value alternate
a little between successive indices for extra separation. Colours are chosen
to stay readable on the white canvas (no pale yellows).
"""

from __future__ import annotations

import colorsys
from typing import Dict, Optional

__all__ = ["SpeciesColors", "golden_angle_color"]

GOLDEN_ANGLE = 137.50776405003785
_VARIANTS = (0.85, 0.95)
_MAX_LUMINANCE = 150.0


def _luminance(rgb) -> float:
    red, green, blue = rgb
    return 0.299 * red + 0.587 * green + 0.114 * blue


def golden_angle_color(index: int) -> str:
    """Colour for position ``index`` of the golden-angle hue sequence.

    Value is lowered (keeping the hue) until the colour is dark enough to be
    seen clearly on the white canvas.
    """
    hue = ((index * GOLDEN_ANGLE) % 360.0) / 360.0
    saturation = _VARIANTS[index % len(_VARIANTS)]
    value = 0.9
    rgb = tuple(c * 255 for c in colorsys.hsv_to_rgb(hue, saturation, value))
    while _luminance(rgb) > _MAX_LUMINANCE and value > 0.2:
        value -= 0.05
        rgb = tuple(c * 255 for c in colorsys.hsv_to_rgb(hue, saturation, value))
    return "#%02x%02x%02x" % tuple(int(round(c)) for c in rgb)


class SpeciesColors:
    def __init__(self, mapping: Optional[Dict[str, int]] = None) -> None:
        self.index: Dict[str, int] = {}
        if mapping:
            for signature, value in mapping.items():
                try:
                    self.index[str(signature)] = int(value)
                except (TypeError, ValueError):
                    continue

    def color(self, signature: str) -> str:
        signature = str(signature)
        if signature not in self.index:
            self.index[signature] = len(self.index)
        return golden_angle_color(self.index[signature])

    def to_dict(self) -> Dict[str, int]:
        return dict(self.index)

    @classmethod
    def from_dict(cls, data) -> "SpeciesColors":
        return cls(data if isinstance(data, dict) else None)
