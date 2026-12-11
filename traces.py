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

if __name__ == "__main__":
    for off in [-0.4, 0.0, 0.4]:
        plt.plot(scratch_trace(0, off), label=f"offset {off}")
    plt.plot(baseline_trace(0), "k--", label="normal")
    plt.legend()
    plt.title("Scratch spike vs normal")
    plt.show()