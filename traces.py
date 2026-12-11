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

def scratch_trace(seed, offset):
    trace = baseline_trace(seed)
    pos = int(100 + 80 * offset)         
    trace[pos:pos + 5] += 0.5   
    return trace

def random_trace(seed, defect_density):
    rng = np.random.default_rng(seed + 10_000)
    extra = rng.normal(0, 0.3 * defect_density, T)
    return baseline_trace(seed) + extra

if __name__ == "__main__":
    for d in [0.25, 0.45, 0.65]:
        plt.plot(random_trace(0, d), label=f"density {d}")
    plt.plot(baseline_trace(0), "k--", label="normal")
    plt.legend()
    plt.title("Random noise bursts vs normal")
    plt.show()