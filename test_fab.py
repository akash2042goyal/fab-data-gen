import numpy as np
from fab import make_fab_log, assign_causes
from fab_dataset import build_fab_dataset
from commonality import find_excursion
from fab import make_fab_log, assign_causes

def test_row_count():
    log = make_fab_log()
    assert len(log) == 80 * 25         

def test_each_lot_has_all_slots():
    log = make_fab_log()
    slots = sorted(r["slot"] for r in log if r["lot"] == "LOT000")
    assert slots == list(range(1, 26))

def test_each_lot_uses_one_chamber():
    log = make_fab_log()
    chambers = {r["chamber"] for r in log if r["lot"] == "LOT000"}
    assert len(chambers) == 1       

def test_etch_only_in_excursion():
    log = make_fab_log()
    causes = assign_causes(log)
    assert "etch_nonuniformity" in causes       
    for row, cause in zip(log, causes):
        if cause == "etch_nonuniformity":
            assert row["chamber"] == "T1-C2"
            assert 3000 <= row["minutes"] < 6000    

def test_wafers_align_with_log():
    maps, log, causes, mask, params = build_fab_dataset()
    assert maps.shape[0] == len(log) == len(causes) == len(params)

def test_find_excursion():
    log = make_fab_log()
    pred = np.array(assign_causes(log))
    chamber = np.array([r["chamber"] for r in log])
    minutes = np.array([r["minutes"] for r in log])
    flagged, start, end = find_excursion(pred, chamber, minutes)
    assert flagged == "T1-C2"