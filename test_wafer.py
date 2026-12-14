import numpy as np
from traces import make_trace
from wafer import generate_dataset

def test_traces_match_wafers():
    maps, labels, mask, params = generate_dataset(n_per_class=5)
    traces = [make_trace(l, p, seed=i) for i, (l, p) in enumerate(zip(labels, params))]
    assert len(traces) == len(maps)
    assert all(t.shape == (200,) for t in traces)

def class_yield(maps, labels, mask, name):
    sel = np.array(labels) == name
    failed = maps[sel].sum()
    total = sel.sum() * mask.sum()
    return 1 - failed / total

EXPECTED_KEYS = {
    "random_particles": {"defect_density"},
    "etch_nonuniformity": {"inner", "p_ring", "bg"},
    "spin_coat_nonuniformity": {"rad", "p_center", "bg", "cx", "cy"},
    "cmp_scratch": {"slope", "offset", "width"},
    "none": {"bg"}
}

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
    y = class_yield(maps, labels, mask, "etch_nonuniformity")
    assert 0.8 < y < 0.95

def test_params_match_wafers():
    maps, labels, mask, params = generate_dataset(n_per_class=10)
    assert len(params) == len(maps)

def test_random_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "random_particles")
    assert 0.45 < y < 0.65

def test_center_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "spin_coat_nonuniformity")
    assert 0.65 < y < 0.90

def test_scratch_yield_range():
    maps, labels, mask, params = generate_dataset(n_per_class=50)
    y = class_yield(maps, labels, mask, "cmp_scratch")
    assert 0.90 < y < 0.99

def test_params_keys_match_class():
    maps, labels, mask, params = generate_dataset(n_per_class=10)
    for label, p in zip(labels, params):
        assert set(p.keys()) == EXPECTED_KEYS[label]

def test_scratch_trace_has_spike():
    maps, labels, mask, params = generate_dataset(n_per_class=5)
    i = labels.index("cmp_scratch")
    trace = make_trace(labels[i], params[i], seed=i)
    assert trace.max() > trace.mean() + 2 * trace.std()

def test_counts_option():
    maps, labels, mask, params = generate_dataset(counts={"none": 20, "cmp_scratch": 3})
    assert len(labels) == 23
    assert labels.count("none") == 20
    assert labels.count("cmp_scratch") == 3

def test_clean_yield_range():
    maps, labels, mask, params = generate_dataset(counts={"none": 50})
    y = class_yield(maps, labels, mask, "none")
    assert 0.95 < y < 0.995