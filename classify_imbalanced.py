import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from features import features

d = np.load("wafers_imbalanced.npz")
X = d["maps"].reshape(len(d["maps"]), -1).astype(float)
y = d["labels"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print(classification_report(y_te, pred))
print("balanced accuracy:", balanced_accuracy_score(y_te, pred))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
pred_cv = cross_val_predict(
    RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced"),
    X, y, cv=cv)
print(classification_report(y, pred_cv, zero_division=0))
print("balanced accuracy:", balanced_accuracy_score(y, pred_cv))

F = np.array([features(m) for m in d["maps"]])
pred_f = cross_val_predict(
    RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced"),
    F, y, cv=cv)
print(classification_report(y, pred_f, zero_division=0))
print("balanced accuracy:", balanced_accuracy_score(y, pred_f))