import numpy as np

def find_excursion(pred, chamber, minutes):
    is_etch = pred == "etch_nonuniformity"
    rates = {c: is_etch[chamber == c].mean() for c in set(chamber)}
    flagged = max(rates, key=rates.get)           
    sel = (chamber == flagged) & is_etch
    return flagged, minutes[sel].min(), minutes[sel].max()