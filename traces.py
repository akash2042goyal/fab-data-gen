import numpy as np
import matplotlib.pyplot as plt

T = 200  # samples per trace


def baseline_trace(seed, noise=0.03):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    ramp = np.minimum(t / 20, 1.0)   # rises to 1.0 over 20 samples, then stays flat
    return ramp + rng.normal(0, noise, T)  # add Gaussian noise: mean 0, std = noise, T samples


if __name__ == "__main__":
    for s in range(3):
        plt.plot(baseline_trace(s), label=f"seed {s}")
    plt.legend()
    plt.title("Baseline sensor trace")
    plt.show()