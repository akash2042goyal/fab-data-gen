import numpy as np
import matplotlib.pyplot as plt

T = 200  # samples per trace


def baseline_trace(seed, noise=0.03):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    level = rng.normal(1.0, 0.05)                  
    ramp_len = rng.uniform(15, 30)                 
    trace = np.minimum(t / ramp_len, 1.0) * level + rng.normal(0, noise, T)
    if rng.random() < 0.3:                        
        p = rng.integers(40, 160)
        trace[p:p + 3] += rng.uniform(0.2, 0.4)     
    return trace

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

def make_trace(label, params, seed):
    if label == "etch_nonuniformity":
        return etch_trace(seed, params["p_ring"])
    if label == "spin_coat_nonuniformity":
        return spin_trace(seed, params["p_center"])
    if label == "cmp_scratch":
        return scratch_trace(seed, params["offset"])
    if label == "random_particles":
        return random_trace(seed, params["defect_density"])
    if label == "none":
        return baseline_trace(seed)
    raise ValueError(f"unknown label: {label}")

if __name__ == "__main__":
    from wafer import generate_dataset
    maps, labels, mask, params = generate_dataset()
    traces = np.stack([make_trace(l, p, seed=i) for i, (l, p) in enumerate(zip(labels, params))])
    print(traces.shape)
    np.savez_compressed("traces.npz", traces=traces, labels=labels)