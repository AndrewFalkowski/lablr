"""lablr: Automatic point-label placement for Matplotlib.

Uses exact 2D signed distance fields (SDFs), pairwise target-distance
potentials, and AABB-accelerated FIRE 2.0 inertial relaxation in physical typography points.
"""

from .mpl import PlacementResult, measure_labels_pt, place_labels
from .optimizer import DEFAULT_ANGLES_DEG, LayoutMetrics, LayoutResult, optimize_layout
from .potentials import Potential
from .sdf import (
    box_box_sdf,
    box_circle_sdf,
    box_frame_sdf,
    box_point_sdf,
    box_segment_sdf,
    circle_segment_sdf,
    count_segment_crossings,
    segment_segment_sdf,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_ANGLES_DEG",
    "LayoutMetrics",
    "LayoutResult",
    "PlacementResult",
    "Potential",
    "__version__",
    "box_box_sdf",
    "box_circle_sdf",
    "box_frame_sdf",
    "box_point_sdf",
    "box_segment_sdf",
    "circle_segment_sdf",
    "count_segment_crossings",
    "measure_labels_pt",
    "optimize_layout",
    "place_labels",
    "segment_segment_sdf",
]
