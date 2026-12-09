import numpy as np
import matplotlib.pyplot as plt


def make_wafer(n=40):
    """Square grid of die positions with a circular wafer mask."""
    ax = np.linspace(-1, 1, n)
    x, y = np.meshgrid(ax, ax)
    mask = (x**2 + y**2) <= 1.0
    return x, y, mask


def random_defects(x, y, mask, defect_density=0.05, seed=42):
    """Mark die as failed at random (Poisson-like, no clustering)."""
    rng = np.random.default_rng(seed)
    fails = rng.random(mask.shape) < defect_density
    return fails & mask, "random_particles"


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
    r = np.sqrt(x**2 + y**2)
    # Create a ring of defects near the edge of the wafer
    edge_mask = (r > 0.85) & mask
    prob = np.where(edge_mask, 0.4, 0.02)
    fails = sample_fails(prob, mask, seed)
    return fails, "etch_nonuniformity"
    
def center_defects(x, y, mask, seed=42):
    r = np.sqrt(x**2 + y**2)
    # Concentrate defects in the center of the wafer
    center_mask = (r < 0.3) & mask
    prob = np.where(center_mask, 0.4, 0.02)
    fails = sample_fails(prob, mask, seed)
    return fails, "spin_coat_nonuniformity"

def scratch_defects(x, y, mask, seed=42):
    scratch_mask = np.abs(y - 0.5 * x) < 0.05
    prob = np.where(scratch_mask, 0.9, 0.02)
    fails = sample_fails(prob, mask, seed)
    return fails, "cmp_scratch"

if __name__ == "__main__":
    x, y, mask = make_wafer()
    fails, cause = random_defects(x, y, mask)
    print("Cause:", cause, "| Yield:", 1 - fails.sum() / mask.sum())
    plot_wafer(mask, fails, title=f"Center ({cause})")