import numpy as np
import matplotlib.pyplot as plt

T = 200  # samples per trace


def baseline_trace(seed, noise=0.03):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    ramp = np.minimum(t / 20, 1.0)  
    return ramp + rng.normal(0, noise, T)  

def etch_trace(seed, p_ring):
    base = baseline_trace(seed)
    t = np.arange(T)
    drift = 0.3 * p_ring * t / T    
    return base + drift                    

def spin_trace(seed, p_center):
    base = baseline_trace(seed)
    t = np.arange(T)
    wobble = 0.15 * p_center * np.sin(8 * 2 * np.pi * t / T)    
    return base + wobble

if __name__ == "__main__":
    for p in [0.5, 0.75, 0.95]:
        plt.plot(spin_trace(0, p), label=f"p_center {p}")
    plt.plot(baseline_trace(0), "k--", label="normal")
    plt.legend()
    plt.title("Spin-coat wobble vs normal")
    plt.show()