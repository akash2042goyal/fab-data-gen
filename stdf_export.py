import json
import numpy as np
from pystdf4 import Stdf4Writer

BASE_T = 1767225600      # 2026-01-01 00:00:00 UTC (my own arithmetic)

d = np.load("wafers_fab.npz")
maps, mask = d["maps"], d["mask"]
log = json.load(open("fab_log.json"))["log"]
ys, xs = np.nonzero(mask)                      # the die positions on a wafer


def write_wafer(path, idx):
    row = log[idx]
    t = BASE_T + row["minutes"] * 60
    wafer_id = f'{row["lot"]}-W{row["slot"]:02d}'
    failed = maps[idx]
    with Stdf4Writer(path) as stdf:
        stdf.FAR(CPU_TYPE=2, STDF_VER=4)
        stdf.MIR(SETUP_T=t, START_T=t, STAT_NUM=1, LOT_ID=row["lot"], PART_TYP="SYNTH",
                 NODE_NAM="SIM", TSTR_TYP="SIM", JOB_NAM="fab-data-gen")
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
        stdf.MRR(FINISH_T=t + 240)


if __name__ == "__main__":
    import time
    t0 = time.time()
    write_wafer("one_wafer.stdf", 0)
    print("seconds:", round(time.time() - t0, 2))
    print(open("one_wafer.stdf", "rb").read(4).hex())