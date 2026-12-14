import json
import numpy as np
from wafer import generate_dataset

counts = {"none": 1800, "etch_nonuniformity": 120, "spin_coat_nonuniformity": 50,
          "cmp_scratch": 20, "random_particles": 10}

maps, labels, mask, params = generate_dataset(counts=counts)
np.savez_compressed("wafers_imbalanced.npz", maps=maps, labels=labels, mask=mask)
with open("params_imbalanced.json", "w") as f:
    json.dump(params, f)
print(maps.shape)