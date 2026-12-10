import sys
import pandas as pd

sys.modules["pandas.indexes"] = pd.core.indexes
sys.modules["pandas.indexes.base"] = pd.core.indexes.base
sys.modules["pandas.indexes.range"] = pd.core.indexes.range

from pandas.compat.pickle_compat import Unpickler

with open("data/LSWMD.pkl", "rb") as f:
    df = Unpickler(f, encoding="latin1").load()
df["label"] = df["failureType"].apply(lambda v: v[0][0] if len(v) else "unlabeled")
print(df["label"].value_counts())

import numpy as np
from skimage.transform import resize

rng = np.random.default_rng(0)
keep = ["Edge-Ring", "Center", "Scratch", "Random"]
maps, labels = [], []
for name in keep:
    sub = df[df["label"] == name]
    print(name, np.unique(sub.iloc[0]["waferMap"]))
    idx = rng.choice(len(sub), size=300, replace=False)
    for j in idx:
        m = sub.iloc[j]["waferMap"]
        small = resize(m, (40, 40), order=0, preserve_range=True, anti_aliasing=False)
        maps.append(small.astype(np.int8))
        labels.append(name)

np.savez_compressed("data/real_samples.npz", maps=np.stack(maps), labels=labels)
print(np.stack(maps).shape)