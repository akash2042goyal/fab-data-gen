import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from features import features

d = np.load("wafers_imbalanced.npz")
Xtr = np.array([features(m) for m in d["maps"]])
model = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
model.fit(Xtr, d["labels"])

f = np.load("wafers_fab.npz")
Xf = np.array([features(m) for m in f["maps"]])
pred = model.predict(Xf)          
true = f["labels"]
print(classification_report(true, pred, zero_division=0))

log = json.load(open("fab_log.json"))["log"]
chamber = np.array([r["chamber"] for r in log])
minutes = np.array([r["minutes"] for r in log])
is_etch = pred == "etch_nonuniformity"

for c in sorted(set(chamber)):
    sel = chamber == c
    print(c, "wafers:", sel.sum(), "predicted etch:", is_etch[sel].sum(),
          "rate:", round(is_etch[sel].mean(), 3))

sel = chamber == "T1-C2"
bins = minutes[sel] // 720                 
for b in sorted(set(bins)):
    rate = is_etch[sel][bins==b].mean()       
    print(b * 720, "-", (b + 1) * 720, "min:", round(rate, 2))