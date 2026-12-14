import numpy as np

CHAMBERS = ["T1-C1", "T1-C2", "T2-C1", "T2-C2"]


def make_fab_log(n_lots=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lot in range(n_lots):
        chamber = rng.choice(CHAMBERS)    
        for slot in range(1, 26):
            minutes = lot * 120 + slot * 4
            rows.append({"lot": f"LOT{lot:03d}", "slot": slot,
                         "chamber": chamber, "minutes": minutes})
    return rows


if __name__ == "__main__":
    log = make_fab_log()
    print(len(log), log[0])