import os
from stdf_export import log, write_lot, write_fab_log_csv, write_ground_truth_csv

os.makedirs("stdf_out", exist_ok=True)
for lot in sorted({r["lot"] for r in log}):
    write_lot(f"stdf_out/{lot}.stdf", lot)
write_fab_log_csv("stdf_out/fab_log.csv")
write_ground_truth_csv("stdf_out/ground_truth.csv")
print("done")