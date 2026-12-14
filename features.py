import numpy as np
from wafer import make_wafer

x, y, mask = make_wafer()
r = np.sqrt(x**2 + y**2)
edges = np.linspace(0, 1.0001, 9)      


def features(f):
    f = f.astype(bool)
    out = [f[mask].mean()]              
    for lo, hi in zip(edges[:-1], edges[1:]):
        ring = (r >= lo) & (r < hi) & mask
        out.append(f[ring].mean())       
    ys, xs = np.nonzero(f)
    if len(xs) > 5:
        ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))  
        out.append(ev[-1] / (ev[0] + 1e-9))                    
    else:
        out.append(1.0)
    return out