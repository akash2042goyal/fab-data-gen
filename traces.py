import numpy as np
import matplotlib.pyplot as plt

T = 200  # samples per trace


def baseline_trace(seed, noise=0.03):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    ramp = np.minimum(t / 20, 1.0)   # rises to 1.0 over 20 samples, then stays flat
    return ramp + rng.normal(0, noise, T)  

def etch_trace(seed, p_ring):
    base = baseline_trace(seed)
    t = np.arange(T)
    drift = 0.3 * p_ring * t / T    # grows from 0 at t=0 to 0.3*p_ring at the end
    return base + drift                    

if __name__ == "__main__":
    for p in [0.35, 0.55, 0.75]:
        plt.plot(etch_trace(0, p), label=f"p_ring {p}")
    plt.plot(baseline_trace(0), "k--", label="normal")
    plt.legend()
    plt.title("Etch drift vs normal")
    plt.show()