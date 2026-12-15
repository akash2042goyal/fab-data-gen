import numpy as np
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
