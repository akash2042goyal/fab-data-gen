import numpy as np
from wafer import generate_dataset

def class_yield(maps, labels, mask, name):
    sel = np.array(labels) == name
    failed = maps[sel].sum()
    total = sel.sum() * mask.sum()
    return 1 - failed / total

def test_shape_and_counts():
    maps, labels, mask, params = generate_dataset(n_per_class=10)
    assert maps.shape == (40, 40, 40)
    assert len(labels) == 40

def test_no_failures_outside_wafer():
    maps, labels, mask, params = generate_dataset(n_per_class=10)
    outside = ~mask
    assert not maps[:, outside].any()

def test_edge_ring_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    labels = np.array(labels)
    sel = labels == "etch_nonuniformity"
    failed = maps[sel].sum()
    total = sel.sum() * mask.sum()
    yield_ = 1 - failed / total
    assert 0.8 < yield_ < 0.95

def test_params_match_wafers():
    maps, labels, mask, params = generate_dataset(n_per_class=10)
    assert len(params) == len(maps)

def test_random_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "random_particles")
    assert 0.45 < class_yield(maps, labels, mask, "random_particles") < 0.65

def test_center_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "spin_coat_nonuniformity")
    assert 0.65 < y < 0.90

def test_scratch_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "cmp_scratch")
    assert 0.90 < y < 0.99