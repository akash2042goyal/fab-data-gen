import numpy as np
import matplotlib.pyplot as plt
import json

def make_wafer(n=40):
    """Square grid of die positions with a circular wafer mask."""
    ax = np.linspace(-1, 1, n)
    x, y = np.meshgrid(ax, ax)
    mask = (x**2 + y**2) <= 1.0
    return x, y, mask


def random_defects(x, y, mask, seed=42):
    """Mark die as failed at random, with a wafer-to-wafer failure rate."""
    rng = np.random.default_rng(seed)
    defect_density = rng.uniform(0.25, 0.65)
    fails = sample_fails(defect_density, mask, seed)
    return fails, "random_particles", {"defect_density": defect_density}

def plot_wafer(mask, fails, title="Random defects"):
    img = np.full(mask.shape, np.nan)
    img[mask] = 1          # good die
    img[fails] = 2         # failed die
    plt.imshow(img, cmap="coolwarm", vmin=1, vmax=2)
    plt.title(title)
    plt.axis("off")
    plt.show()

def sample_fails(prob, mask, seed):
    rng = np.random.default_rng(seed)
    return (rng.random(mask.shape) < prob) & mask

def edge_ring_defects(x, y, mask, seed=42):
    rng = np.random.default_rng(seed)
    inner = rng.uniform(0.88, 0.95)
    p_ring = rng.uniform(0.35, 0.75)
    bg = rng.uniform(0.03, 0.08)
    r = np.sqrt(x**2 + y**2)
    edge_mask = (r > inner) & mask
    prob = np.where(edge_mask, p_ring, bg)
    fails = sample_fails(prob, mask, seed)
    return fails, "etch_nonuniformity", {"inner": inner, "p_ring": p_ring, "bg": bg}

def center_defects(x, y, mask, seed=42):
    rng = np.random.default_rng(seed)
    rad = rng.uniform(0.18, 0.40)
    p_center = rng.uniform(0.5, 0.95)
    bg = rng.uniform(0.05, 0.2)
    cx, cy = rng.uniform(-0.2, 0.2, size=2)
    d = np.sqrt((x - cx)**2 + (y - cy)**2)
    center_mask = (d < rad) & mask
    prob = np.where(center_mask, p_center, bg)
    fails = sample_fails(prob, mask, seed)
    return fails, "spin_coat_nonuniformity", {"rad": rad, "p_center": p_center, "bg": bg, "cx": cx, "cy": cy}

def scratch_defects(x, y, mask, seed=42):
    rng = np.random.default_rng(seed)
    slope = rng.uniform(-2, 2)
    offset = rng.uniform(-0.5, 0.5)
    width = rng.uniform(0.03, 0.08)
    dist = np.abs(y - slope * x - offset) / np.sqrt(1 + slope**2)
    scratch_mask = dist < width
    prob = np.where(scratch_mask, 0.9, 0.02)
    fails = sample_fails(prob, mask, seed)
    return fails, "cmp_scratch", {"slope": slope, "offset": offset, "width": width}

def generate_dataset(n_per_class=100, counts=None):
    x, y, mask = make_wafer()
    patterns = {
        "random_particles": random_defects,
        "etch_nonuniformity": edge_ring_defects,
        "spin_coat_nonuniformity": center_defects,
        "cmp_scratch": scratch_defects,
        "none": clean_defects,
    }
    if counts is None:   
        counts = {name: n_per_class for name in list(patterns)[:4]}
    maps, labels, params_list = [], [], []
    for name, n in counts.items():
        k = list(patterns).index(name)       
        for i in range(n):
            fails, label, params = patterns[name](x, y, mask, seed=k * 10_000 + i)
            maps.append(fails)
            labels.append(label)
            params_list.append(params)
    return np.stack(maps), labels, mask, params_list

def clean_defects(x, y, mask, seed=42):
    rng = np.random.default_rng(seed)
    bg = rng.uniform(0.005, 0.04)                    
    fails = sample_fails(bg, mask, seed)
    return fails, "none", {"bg": bg}

if __name__ == "__main__":
    maps, labels, mask, params_list = generate_dataset()
    print(maps.shape, len(labels))
    for name in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == name]
        print(name, "mean yield:", 1 - maps[idx].sum() / (len(idx) * mask.sum()))
    np.savez_compressed("wafers.npz", maps=maps, labels=labels, mask=mask)
    with open("params.json", "w") as f:
        json.dump(params_list, f)   