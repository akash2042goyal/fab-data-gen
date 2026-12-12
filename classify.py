import json
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

w = np.load("wafers.npz")
t = np.load("traces.npz")

maps = w["maps"].reshape(len(w["maps"]), -1).astype(float)   # 400 wafers x 1600 pixels
traces = t["traces"]                                         # 400 wafers x 200 samples
labels = w["labels"]

assert (labels == t["labels"]).all()    # wafer i and trace i must be the same wafer

idx = np.arange(len(labels))
train_idx, test_idx = train_test_split(idx, test_size=0.25, stratify=labels, random_state=0)
print(maps.shape, traces.shape, len(train_idx), len(test_idx))

model = RandomForestClassifier(n_estimators=200, random_state=0)
model.fit(maps[train_idx], labels[train_idx])       
pred = model.predict(maps[test_idx])               
print("maps only:", accuracy_score(labels[test_idx], pred))

classes = sorted(set(labels))
cm = confusion_matrix(labels[test_idx], pred, labels=classes)   
print(classes)
print(cm)

params = json.load(open("params.json"))

wrong = test_idx[pred != labels[test_idx]]
for i in wrong:
    print(i, labels[i], {k: round(v, 2) for k, v in params[i].items()})

model_t = RandomForestClassifier(n_estimators=200, random_state=0)
model_t.fit(traces[train_idx], labels[train_idx])
pred_t = model_t.predict(traces[test_idx])
print("traces only:", accuracy_score(labels[test_idx], pred_t))
print(confusion_matrix(labels[test_idx], pred_t, labels=classes))

both = np.hstack([maps, traces])
for name, X in [("maps", maps), ("traces", traces), ("both", both)]:
    scores = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=0), X, labels, cv=5)
    print(name, np.round(scores.mean(), 3), "+/-", np.round(scores.std(), 3))
model_b = RandomForestClassifier(n_estimators=200, random_state=0)
model_b.fit(both[train_idx], labels[train_idx])
pred_b = model_b.predict(both[test_idx])
print("maps + traces:", accuracy_score(labels[test_idx], pred_b))
print(confusion_matrix(labels[test_idx], pred_b, labels=classes))
