import json
import numpy as np
from fab import make_fab_log, assign_causes
from wafer import (make_wafer, random_defects, edge_ring_defects,
                   center_defects, scratch_defects, clean_defects)

PATTERNS = {
    "random_particles": random_defects,
    "etch_nonuniformity": edge_ring_defects,
    "spin_coat_nonuniformity": center_defects,
    "cmp_scratch": scratch_defects,
    "none": clean_defects,
}


def build_fab_dataset():
    log = make_fab_log()
    causes = assign_causes(log)
    x, y, mask = make_wafer()
    maps, params = [], []
    for i, cause in enumerate(causes):
        fails, label, p = PATTERNS[cause](x, y, mask, seed=100_000 + i)
        maps.append(fails)
        params.append(p)
    return np.stack(maps), log, causes, mask, params


if __name__ == "__main__":
    maps, log, causes, mask, params = build_fab_dataset()
    print(maps.shape)
    np.savez_compressed("wafers_fab.npz", maps=maps, labels=causes, mask=mask)
    with open("fab_log.json", "w") as f:
        json.dump({"log": log, "params": params}, f)