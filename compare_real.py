import numpy as np
import matplotlib.pyplot as plt
from wafer import make_wafer

real = np.load("data/real_samples.npz")
rmaps, rlabels = real["maps"], real["labels"]

syn = np.load("wafers.npz")
smaps, slabels = syn["maps"], syn["labels"]

x, y, smask = make_wafer()
r = np.sqrt(x**2 + y**2)
edges = np.linspace(0, 1.05, 9)


def radial_profile(fail, valid):
    """fail, valid: 40x40 boolean arrays. Returns failure rate per ring."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ring = (r >= lo) & (r < hi) & valid
        out.append(np.nan if ring.sum() == 0 else fail[ring].mean())
    return np.array(out)


# Sanity check: look at one real edge-ring wafer
#i = np.where(rlabels == "Edge-Ring")[0][0]
#plt.imshow(rmaps[i], cmap="coolwarm")
#plt.title("Real Edge-Ring")
#plt.show()

def mean_real_profile(label):
    profiles = []
    for m in rmaps[rlabels == label]:
        valid = m > 0
        fail = m == 2            # failed die in this real wafer
        profiles.append(radial_profile(fail, valid))
    return np.nanmean(profiles, axis=0)


def mean_syn_profile(label):
    profiles = []
    for f in smaps[slabels == label]:
        profiles.append(radial_profile( f, smask))   # fail map, then valid die
    return np.nanmean(profiles, axis=0)

print(np.round(mean_real_profile("Edge-Ring"), 2))
print(np.round(mean_syn_profile("etch_nonuniformity"), 2))

pairs = [("Edge-Ring", "etch_nonuniformity"), ("Center", "spin_coat_nonuniformity"),
         ("Scratch", "cmp_scratch"), ("Random", "random_particles")]

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, (rl, sl) in zip(axes.ravel(), pairs):
    ax.plot(mean_real_profile(rl), marker="o", label="real")
    ax.plot(mean_syn_profile(sl), marker="s", label="synthetic")
    ax.set_title(f"{rl} vs {sl}", fontsize=9)
    ax.set_xlabel("ring (0 = center)")
    ax.set_ylabel("failure rate")
    ax.legend()
plt.tight_layout()
plt.savefig("real_vs_synthetic.png", dpi=150)
plt.show()

def wafer_fail_rate(m):
    valid = m > 0
    return (m[valid] == 2).mean()

for label in ["Random", "Edge-Ring", "Center", "Scratch"]:
    rates = [wafer_fail_rate(m) for m in rmaps[rlabels == label]]
    print(label, np.round(np.percentile(rates, [10, 50, 90]), 2))