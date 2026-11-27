"""Tree size classes: the task's definition of small, medium and large trees.

Classes are defined by trunk diameter, as nurseries and orchard surveys grade trees by trunk
caliper: small < 14 cm <= medium < 24 cm <= large. This is part of the task, not knowledge
of a particular orchard: the agent measures diameters and applies these bounds; the
simulator draws each class's trees inside its range (``orchard.TREE_CLASSES``).
"""

from __future__ import annotations

import numpy as np

CLASS_NAMES = ["small", "medium", "large"]
CLASS_DIAMETER_BOUNDS = (0.14, 0.24)  # m: small | medium | large


def classify_diameter(d: float | np.ndarray) -> np.ndarray:
    """Tree class index (0 small, 1 medium, 2 large) from trunk diameter in metres."""
    return np.digitize(d, CLASS_DIAMETER_BOUNDS)
