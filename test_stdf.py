import numpy as np
from collections import Counter
from stdf_export import write_wafer, ys
from stdf_export import write_lot

def count_records(path):
    data = open(path, "rb").read()
    counts = Counter()
    i = 0
    while i < len(data):
        rec_len = int.from_bytes(data[i:i + 2], "little")
        counts[(data[i + 2], data[i + 3])] += 1
        i += 4 + rec_len
    return counts


def test_one_wafer_roundtrip(tmp_path):
    path = tmp_path / "w.stdf"
    write_wafer(str(path), 0)
    c = count_records(path)
    assert c[(0, 10)] == 1             
    assert c[(5, 20)] == len(ys)
    assert c[(5, 10)] == c[(5, 20)]    

def read_prr(path):
    """Return (x, y, hard_bin) for every PRR record in the file."""
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        rec_len = int.from_bytes(data[i:i + 2], "little")
        if (data[i + 2], data[i + 3]) == (5, 20):
            p = data[i + 4:i + 4 + rec_len]
            bin_ = int.from_bytes(p[5:7], "little")
            x = int.from_bytes(p[9:11], "little", signed=True)
            y = int.from_bytes(p[11:13], "little", signed=True)
            out.append((x, y, bin_))
        i += 4 + rec_len
    return out


def test_failed_dies_survive_roundtrip(tmp_path):
    from stdf_export import maps
    path = tmp_path / "w.stdf"
    write_wafer(str(path), 0)
    failed_in_file = {(x, y) for x, y, b in read_prr(path) if b == 2}   
    failed_in_map = {(int(x), int(y)) for y, x in zip(*np.nonzero(maps[0]))}
    assert failed_in_file == failed_in_map

def test_lot_roundtrip(tmp_path):
    path = tmp_path / "lot.stdf"
    write_lot(str(path), "LOT000")
    c = count_records(path)
    assert c[(1, 10)] == 1                # one MIR
    assert c[(1, 20)] == 1                # one MRR
    assert c[(2, 10)] == 25               # one WIR per wafer
    assert c[(2, 20)] == 25               # one WRR per wafer
    assert c[(5, 20)] == 25 * len(ys)     # one PRR per die in the lot

def test_part_flag_matches_bin(tmp_path):
    path = tmp_path / "w.stdf"
    write_wafer(str(path), 0)
    data = open(path, "rb").read()
    i = 0
    seen = 0
    while i < len(data):
        rec_len = int.from_bytes(data[i:i + 2], "little")
        if (data[i + 2], data[i + 3]) == (5, 20):
            p = data[i + 4:i + 4 + rec_len]
            hard_bin = int.from_bytes(p[5:7], "little")
            assert (p[2] == 8) == (hard_bin == 2)   
            seen += 1
        i += 4 + rec_len
    assert seen > 0