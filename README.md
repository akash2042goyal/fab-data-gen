# fab-data-gen

Synthetic semiconductor wafer maps where every defect pattern has a known process cause.

![Sample wafer maps](samples.png)

## Why this exists

Real fab data is rarely shared, and the public wafer-map datasets label only the defect *pattern* (for example "edge-ring"), not the process step that caused it. This project generates wafer maps where each pattern is tied to a cause, such as etch non-uniformity, spin-coat non-uniformity or a CMP scratch. That makes it possible to practice and benchmark root-cause analysis, not just pattern classification, without needing confidential fab data.

Every wafer is randomized (ring width, cluster size, scratch angle, position and thickness), so a model has to learn the pattern rather than memorize one fixed picture. The parameters used for each wafer are saved too.

## What it generates

By default, 400 wafers (100 per defect class), each a 40x40 die grid inside a circular wafer.

| Label | Pattern | Process cause modeled |
|---|---|---|
| `random_particles` | Scattered failures, no structure | Random particle contamination |
| `etch_nonuniformity` | Failures concentrated at the edge | Etch non-uniformity |
| `spin_coat_nonuniformity` | Failures clustered at the center | Spin-coat non-uniformity |
| `cmp_scratch` | Thin line of failures across the wafer | CMP scratch |
| `none` | Low background failure rate, no pattern | No defect (clean wafer) |

The clean class `none` is not in the default set. Add it, or choose any class mix, with the `counts` option (see below). All patterns use seeded random numbers, so results are reproducible. The parameters of each wafer (for example ring width or scratch angle) are saved in `params.json`.

## Quick start

```bash
pip install numpy matplotlib scikit-learn pytest
python wafer.py          # generates wafers.npz and params.json
python traces.py         # generates traces.npz
python check_dataset.py  # prints a summary and shows sample wafers
```

Load the data in your own code:

```python
import json
import numpy as np

data = np.load("wafers.npz")
maps = data["maps"]      # shape (400, 40, 40), True = failed die
labels = data["labels"]  # cause label for each wafer
mask = data["mask"]      # True where a die exists on the wafer

params = json.load(open("params.json"))  # one dict of parameters per wafer
```

Or generate a different size or class mix directly:

```python
from wafer import generate_dataset

maps, labels, mask, params = generate_dataset(n_per_class=500)

# custom mix, including the clean class
maps, labels, mask, params = generate_dataset(
    counts={"none": 1800, "etch_nonuniformity": 120, "cmp_scratch": 20}
)
```

Valid class names for `counts`: `random_particles`, `etch_nonuniformity`, `spin_coat_nonuniformity`, `cmp_scratch`, `none`.

## Sensor traces

Each wafer also has a 200-sample sensor trace (think chamber pressure or motor current during the process step). The trace signature depends on the wafer's cause and is scaled by that wafer's own parameters, so a trace carries both the cause and its severity.

| Cause | Trace signature | Scaled by |
|---|---|---|
| `etch_nonuniformity` | Slow upward drift over the run | `p_ring` |
| `spin_coat_nonuniformity` | Periodic wobble (8 cycles) | `p_center` |
| `cmp_scratch` | Short sharp spike at a position set by the scratch offset | `offset` |
| `random_particles` | Extra noise | `defect_density` |
| `none` | Normal trace only | none |

Every trace, including clean ones, also has run-to-run variation: the setpoint varies by about 5%, the ramp-up speed varies, and about 30% of wafers have a small decoy glitch. So a scratch spike is not automatically distinguishable from a harmless glitch.

These signatures are modeling assumptions chosen to be plausible, not measurements from real tools, because public fab trace data does not exist. Mild faults (for example a weak etch drift) are deliberately hard to separate from a normal trace by eye.

Generate and load the traces:

```bash
python traces.py   # writes traces.npz for the default dataset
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
| Wafer map only | 0.948 ± 0.024 |
| Sensor trace only | 0.952 ± 0.027 |
| Map + trace | 0.962 ± 0.018 |

The three results are within about one standard deviation of each other, so the differences between feature sets are not conclusive. The map-only mistakes are few and scattered, mostly wafers at the weak end of their parameter range, such as small center clusters and low-density random wafers. The trace-only model occasionally confuses scratch and random-particle wafers, because some healthy-looking traces include small glitches.

These numbers show the causes are separable in this synthetic data, not that real wafers would be as easy: the patterns and trace signatures are simple models, the classes are balanced, and every wafer has exactly one cause. Harder variants (mixed causes, lot and tool effects) are future work.

## Imbalanced benchmark

`make_imbalanced.py` builds a more realistic class mix (about 90% clean wafers, and defect classes between 0.5% and 6%, roughly following the shares in WM-811K). Accuracy is misleading when 90% of wafers are clean, so `classify_imbalanced.py` reports per-class recall and balanced accuracy using 5-fold cross-validation on 2,000 wafers.

```bash
python make_imbalanced.py      # writes wafers_imbalanced.npz
python classify_imbalanced.py  # prints the per-class reports
```

| Model input | Balanced accuracy | Scratch recall |
|---|---|---|
| Raw pixels (1,600 values) | 0.665 | 0.00 |
| 10 hand-made features (`features.py`: overall failure rate, failure rate in 8 radial rings, elongation of the failed die) | 0.980 | 1.00 |

Scratches are invisible to a random forest on raw pixels because each one is a thin line in a different place, but an elongation feature separates them completely. The `random_particles` class has only 10 wafers, so its recall (0.90 with features) is very noisy. As with the other results, this shows the classes are separable in this synthetic data, not that real wafers would be as easy.

## Validation against real data

The generator was compared against a sample of 1,200 real wafers from the public WM-811K dataset (300 each of Edge-Ring, Center, Scratch and Random), resized to 40x40. Pattern parameters were tuned so that both the overall failure rate and the radial failure profile (failure rate by distance from the wafer center) land close to the real wafers.

![Real vs synthetic radial profiles](real_vs_synthetic.png)

| Class | Real failure rate, median (10th-90th percentile) | Synthetic mean |
|---|---|---|
| Random | 0.47 (0.33-0.62) | 0.47 |
| Edge ring | 0.15 (0.10-0.22) | 0.13 |
| Center | 0.25 (0.08-0.34) | 0.17 |
| Scratch | 0.10 (0.03-0.20) | 0.08 |

**What matches:** the edge-ring and center radial profiles follow the real curves closely, and the random class is flat at about the right level.

**Known differences:**
- Scratch: the synthetic failure rate falls off more slowly from the center than the real one (scratches are thin and random, so this comparison is weak evidence for that class).
- The real wafers show a rise in failure rate at the outermost ring in every class, including non-edge patterns. The synthetic data does not reproduce this.
- The synthetic center class has a lower average failure rate than the real median.
- Real maps come in many sizes and were stretched to 40x40, which affects the comparison near the wafer edge.
- Only four of the nine WM-811K defect classes are covered (not Edge-Loc, Loc, Donut or Near-full).

This is a calibration to overall failure rate and radial shape, not a proof that the data is realistic. The patterns are simple models, and the process causes are modeling assumptions.

## Tests

```bash
pytest
```

The tests check dataset shapes and counts, that no failures sit outside the wafer, that each class has the right parameter keys, that the class yields stay in range, and that the traces line up with the wafers.

## Files

- `wafer.py`: wafer grid, the five defect patterns and the dataset generator
- `traces.py`: sensor-trace generator
- `features.py`: radial and elongation features used by the imbalanced classifier
- `classify.py`: baseline classifier on maps, traces or both
- `make_imbalanced.py`: builds the imbalanced dataset
- `classify_imbalanced.py`: per-class evaluation on the imbalanced dataset
- `check_dataset.py`: loads the saved dataset and plots one wafer per class
- `sample_real.py`: samples WM-811K for the comparison (needs the dataset from Kaggle in `data/LSWMD.pkl`)
- `compare_real.py`: compares synthetic and real WM-811K wafers
- `test_wafer.py`: tests

## Status

Done: wafer maps, a clean class with a realistic imbalance, per-wafer parameters, sensor traces, baseline classifiers, and validation against WM-811K.

Planned next: lot, tool and chamber metadata with an injected excursion, and an export to the STDF test-data format.

## License

MIT (see `LICENSE`).

## Author

Akash ([@akash2042goyal](https://github.com/akash2042goyal))