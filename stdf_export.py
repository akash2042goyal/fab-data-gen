import csv
import json
import os
import numpy as np
from pystdf4 import Stdf4Writer

BASE_T = 1767225600      

d = np.load("wafers_fab.npz")
maps, mask = d["maps"], d["mask"]
log = json.load(open("fab_log.json"))["log"]
ys, xs = np.nonzero(mask)                      # the die positions on a wafer

def _write_wafer_records(stdf, idx):
    row = log[idx]
    t = BASE_T + row["minutes"] * 60
    wafer_id = f'{row["lot"]}-W{row["slot"]:02d}'
    failed = maps[idx]
    stdf.WIR(HEAD_NUM=1, START_T=t, WAFER_ID=wafer_id)
    good = 0
    for y, x in zip(ys, xs):
        stdf.PIR(HEAD_NUM=1, SITE_NUM=1)
        fail = bool(failed[y, x])
        good += not fail
        stdf.PRR(HEAD_NUM=1, SITE_NUM=1,
                 PART_FLG=b"\x08" if fail else b"\x00",
                 NUM_TEST=1,
                 HARD_BIN=2 if fail else 1,
                 X_COORD=int(x), Y_COORD=int(y))
    stdf.WRR(HEAD_NUM=1, FINISH_T=t + 240, PART_CNT=len(xs), GOOD_CNT=good, WAFER_ID=wafer_id)

def write_wafer(path, idx):
    row = log[idx]
    t = BASE_T + row["minutes"] * 60
    with Stdf4Writer(path) as stdf:
        stdf.FAR(CPU_TYPE=2, STDF_VER=4)
        stdf.MIR(SETUP_T=t, START_T=t, STAT_NUM=1, LOT_ID=row["lot"], PART_TYP="SYNTH",
                 NODE_NAM="SIM", TSTR_TYP="SIM", JOB_NAM="fab-data-gen")
        _write_wafer_records(stdf, idx)
        stdf.MRR(FINISH_T=t + 240)

def write_lot(path, lot_id):
    idxs = [i for i, r in enumerate(log) if r["lot"] == lot_id]
    t = BASE_T + log[idxs[0]]["minutes"] * 60
    with Stdf4Writer(path) as stdf:
        stdf.FAR(CPU_TYPE=2, STDF_VER=4)
        stdf.MIR(SETUP_T=t, START_T=t, STAT_NUM=1, LOT_ID=lot_id, PART_TYP="SYNTH",
                 NODE_NAM="SIM", TSTR_TYP="SIM", JOB_NAM="fab-data-gen")
        for idx in idxs:
            _write_wafer_records(stdf, idx)
        stdf.MRR(FINISH_T=BASE_T + log[idxs[-1]]["minutes"] * 60 + 240)

def write_fab_log_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lot", "wafer_id", "chamber", "start_time_utc_s"])
        for r in log:
            w.writerow([r["lot"], f'{r["lot"]}-W{r["slot"]:02d}', r["chamber"],
                        BASE_T + r["minutes"] * 60])

def write_ground_truth_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lot", "wafer_id", "true_cause"])
        for r, cause in zip(log, d["labels"]):
            w.writerow([r["lot"], f'{r["lot"]}-W{r["slot"]:02d}', str(cause)])

if __name__ == "__main__":
    import time
    t0 = time.time()
    write_wafer("one_wafer.stdf", 0)
    print("one wafer seconds:", round(time.time() - t0, 2))

    t0 = time.time()
    write_lot("LOT000.stdf", "LOT000")
    print("one lot seconds:", round(time.time() - t0, 2))
    print("LOT000.stdf bytes:", os.path.getsize("LOT000.stdf"))

    write_fab_log_csv("fab_log.csv")
    print("wrote fab_log.csv")

    write_ground_truth_csv("ground_truth.csv")