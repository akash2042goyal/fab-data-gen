import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, balanced_accuracy_score

d = np.load("wafers_imbalanced.npz")
X = d["maps"].reshape(len(d["maps"]), -1).astype(float)
y = d["labels"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print(classification_report(y_te, pred))
print("balanced accuracy:", balanced_accuracy_score(y_te, pred))