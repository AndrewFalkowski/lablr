# lablr

Automatic, non-overlapping point-label placement for Matplotlib. Only depends on `numpy` and `matplotlib`.

![Dense scatter plot with 84 optimized labels](docs/dense_example.png)

## Install

```bash
pip install git+https://github.com/AndrewFalkowski/lablr.git
```

## Usage

Plot your data, finalize the axes layout, and call `place_labels`:

```python
import matplotlib.pyplot as plt
import numpy as np
from lablr import place_labels

rng = np.random.default_rng(1)
points = rng.random((40, 2))
labels = [f"Label {i}" for i in range(len(points))]

fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
ax.scatter(points[:, 0], points[:, 1], s=50, zorder=3)
fig.tight_layout()  # finalize layout before placing labels

place_labels(
    ax,
    points,
    labels,
    distance=8.0,  # preferred gap from label to its point (pt)
    padding=4.0,   # minimum clearance from other labels, points, lines & border (pt)
    text_kwargs={"fontsize": 9},
    bbox_kwargs={"boxstyle": "round,pad=0.2", "facecolor": "white"},
)
plt.show()
```

### Common options

| Parameter | Default | Description |
| --- | --- | --- |
| `distance` | `8.0` | Preferred edge-to-marker gap between a label and its own point (in pt). |
| `padding` | `4.0` | Minimum clearance from other labels, points, leader lines, and the plot border (in pt). |
| `keep_in_frame` | `True` | Keep all labels inside the axes bounds. |
| `avoid_other_points` | `True` | Automatically detect and avoid unlabeled markers on the axes. |
| `leader_lines` | `True` | Draw flush leader lines color-matched to each point (customize via `arrowprops`). |
| `text_kwargs` / `bbox_kwargs` | `None` | Standard Matplotlib styling dicts passed to `ax.annotate`. |

`place_labels` returns a `PlacementResult` with the created annotations, final positions, and overlap/crossing counts (`result.metrics`).

## How it works

`lablr` measures rendered text boxes and markers in physical typography points (`1 pt = 1/72 in`), making layouts invariant to axis scaling, aspect ratio, and DPI. It computes exact 2D signed distance fields (SDFs) between boxes, markers, leader lines, and plot bounds, then relaxes label positions with AABB-accelerated FIRE 2.0 and uncrosses leader lines.

## Development

```bash
pip install -e ".[dev]"
pytest
python examples/demo.py
```
