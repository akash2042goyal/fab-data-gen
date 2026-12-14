from fab import make_fab_log


def test_row_count():
    log = make_fab_log()
    assert len(log) == 40 * 25         


def test_each_lot_has_all_slots():
    log = make_fab_log()
    slots = sorted(r["slot"] for r in log if r["lot"] == "LOT000")
    assert slots == list(range(1, 26))


def test_each_lot_uses_one_chamber():
    log = make_fab_log()
    chambers = {r["chamber"] for r in log if r["lot"] == "LOT000"}
    assert len(chambers) == 1       