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
## Sensor traces

Each wafer also has a 200-sample sensor trace (think chamber pressure or motor current during the process step). The trace signature depends on the wafer's cause and is scaled by that wafer's own parameters, so a trace carries both the cause and its severity.

| Cause | Trace signature | Scaled by |
|---|---|---|
| `etch_nonuniformity` | Slow upward drift over the run | `p_ring` |
| `spin_coat_nonuniformity` | Periodic wobble (8 cycles) | `p_center` |
| `cmp_scratch` | Short sharp spike at a position set by the scratch offset | `offset` |
| `random_particles` | Extra noise | `defect_density` |

These signatures are modeling assumptions chosen to be plausible, not measurements from real tools, because public fab trace data does not exist. Mild faults (for example a weak etch drift) are deliberately hard to separate from a normal trace by eye.

Generate and load the traces:

```bash
python traces.py   # writes traces.npz
```

```python
t = np.load("traces.npz")
traces = t["traces"]   # shape (400, 200), same order as the wafer maps
labels = t["labels"]
```

Trace seeds are not shared with the wafer-map seeds, so a trace and a map are linked by their wafer's parameters, not by one common random seed.

## Baseline classifier

`classify.py` trains a random forest to predict the cause of each wafer from its map, its sensor trace, or both. Results on the 400 default wafers (5-fold cross-validation, mean ± standard deviation across folds):

| Features | Accuracy |
|---|---|
| Wafer map only | 0.952 ± 0.020 |
| Sensor trace only | 0.960 ± 0.022 |
| Map + trace | 0.970 ± 0.013 |

The three results are within about one standard deviation of each other, so the differences between feature sets are not conclusive. The map-only model's main error is small center clusters being called scratches. The trace-only model occasionally confuses scratch and random-particle wafers, because some healthy-looking traces include small glitches.

These numbers show the causes are separable in this synthetic data, not that real wafers would be as easy: the patterns and trace signatures are simple models, the classes are balanced, and every wafer has exactly one cause. Harder variants (mixed causes, a clean-wafer class, lot and tool effects) are future work.

## Validation against real data

The generator was compared against a sample of 1,200 real wafers from the public WM-811K dataset (300 each of Edge-Ring, Center, Scratch and Random), resized to 40x40. Pattern parameters were tuned so that both the overall failure rate and the radial failure profile (failure rate by distance from the wafer center) land close to the real wafers.

![Real vs synthetic radial profiles](real_vs_synthetic.png)

| Class | Real failure rate, median (10th-90th percentile) | Synthetic mean |
|---|---|---|
| Random | 0.47 (0.33-0.62) | 0.47 |
| Edge ring | 0.15 (0.10-0.22) | 0.13 |
| Center | 0.25 (0.08-0.34) | 0.18 |
| Scratch | 0.10 (0.03-0.20) | 0.08 |

**What matches:** the edge-ring and center radial profiles follow the real curves closely, and the random class is flat at about the right level.

**Known differences:**
- Scratch: the synthetic failure rate falls off more slowly from the center than the real one (scratches are thin and random, so this comparison is weak evidence for that class).
- The real wafers show a rise in failure rate at the outermost ring in every class, including non-edge patterns. The synthetic data does not reproduce this.
- The synthetic center class has a lower average failure rate than the real median.
- Real maps come in many sizes and were stretched to 40x40, which affects the comparison near the wafer edge.
- Only four of the nine WM-811K defect classes are covered (not Edge-Loc, Loc, Donut or Near-full).

This is a calibration to overall failure rate and radial shape, not a proof that the data is realistic. The patterns are simple models, and the process causes are modeling assumptions.

## Files

- `traces.py`: sensor-trace generator 
- `compare_real.py`: compares synthetic and real WM-811K wafers
- `sample_real.py`: samples WM-811K for the comparison
- `wafer.py`: wafer grid, the four defect patterns and the dataset generator
- `check_dataset.py`: loads the saved dataset and plots one wafer per class

## Status

Work in progress. Wafer maps, validation against real data and sensor traces are done. Planned next: a post-maintenance recovery simulator that compares run-to-run control strategies.

## Author

Akash ([@akash2042goyal](https://github.com/akash2042goyal))
