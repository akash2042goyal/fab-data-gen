import numpy as np

CHAMBERS = ["T1-C1", "T1-C2", "T2-C1", "T2-C2"]
BACKGROUND = ["none", "random_particles", "spin_coat_nonuniformity", "cmp_scratch"]
BG_PROBS = [0.95, 0.03, 0.01, 0.01]

def make_fab_log(n_lots=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lot in range(n_lots):
        chamber = str(rng.choice(CHAMBERS))    
        for slot in range(1, 26):
            minutes = lot * 120 + slot * 4
            rows.append({"lot": f"LOT{lot:03d}", "slot": slot,
                         "chamber": chamber, "minutes": minutes})
    return rows

def assign_causes(log, chamber="T1-C2", start=3000, end=6000, seed=1):
    rng = np.random.default_rng(seed)
    causes = []
    for row in log:
        in_excursion = row["chamber"] == chamber and start <= row["minutes"] < end
        if in_excursion and rng.random() < 0.8:     
            causes.append("etch_nonuniformity")
        elif in_excursion:
            causes.append("none")
        else:
            causes.append(str(rng.choice(BACKGROUND, p=BG_PROBS)))   
    return causes

if __name__ == "__main__":
    log = make_fab_log()
    print(len(log), log[0])
    causes = assign_causes(log)
    from collections import Counter
    print(Counter(causes))