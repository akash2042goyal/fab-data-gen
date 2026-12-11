import numpy as np

data = np.load("wafers.npz")
maps = data["maps"]
labels = data["labels"]
mask = data["mask"]

print(maps.shape, labels.shape, mask.shape)
print(np.unique(labels, return_counts=True))

import matplotlib.pyplot as plt

names = np.unique(labels)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, name in zip(axes, names):
    i = np.where(labels == name)[0][0]
    img = np.full(mask.shape, np.nan)
    img[mask] = 1
    img[maps[i]] = 2
    ax.imshow(img, cmap="coolwarm", vmin=1, vmax=2)
    ax.set_title(name, fontsize=8)
    ax.axis("off")
plt.savefig("samples.png", dpi=150, bbox_inches="tight")
plt.show()