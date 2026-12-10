# fab-data-gen

Synthetic semiconductor wafer maps where every defect pattern has a known process cause.

![Sample wafer maps](samples.png)

## Why this exists

Real fab data is rarely shared, and the public wafer-map datasets label only the defect *pattern* (for example "edge-ring"), not the process step that caused it. This project generates wafer maps where each pattern is tied to a cause, such as etch non-uniformity, spin-coat non-uniformity or a CMP scratch. That makes it possible to practice and benchmark root-cause analysis, not just pattern classification, without needing confidential fab data.

Every wafer is randomized (ring width, cluster size, scratch angle, position and thickness), so a model has to learn the pattern rather than memorize one fixed picture.

## What it generates

400 wafers by default (100 per class), each a 40x40 die grid inside a circular wafer.

| Label | Pattern | Process cause modeled |
|---|---|---|
| `random_particles` | Scattered failures, no structure | Random particle contamination |
| `etch_nonuniformity` | Failures concentrated at the edge | Etch non-uniformity |
| `spin_coat_nonuniformity` | Failures clustered at the center | Spin-coat non-uniformity |
| `cmp_scratch` | Thin line of failures across the wafer | CMP scratch |

All patterns are generated with seeded random numbers, so results are reproducible.

## Quick start

```bash
pip install numpy matplotlib
python wafer.py          # generates wafers.npz
python check_dataset.py  # prints a summary and shows sample wafers
```

Load the data in your own code:

```python
import numpy as np

data = np.load("wafers.npz")
maps = data["maps"]      # shape (400, 40, 40), True = failed die
labels = data["labels"]  # cause label for each wafer
mask = data["mask"]      # True where a die exists on the wafer
```

Or generate a different size directly:

```python
from wafer import generate_dataset

maps, labels, mask = generate_dataset(n_per_class=500)
```

## Files

- `wafer.py`: wafer grid, the four defect patterns and the dataset generator
- `check_dataset.py`: loads the saved dataset and plots one wafer per class

## Status

Work in progress. Planned next: a post-maintenance recovery simulator that compares run-to-run control strategies, and sensor-trace data with injected faults.

## Author

Akash ([@akash2042goyal](https://github.com/akash2042goyal))
