"""Week 7 - Phan 1: k-NN tren bo du lieu Iris.

- Cai dat k-NN "tu dau" bang NumPy (khoang cach Euclid + bo phieu da so)
- So sanh voi KNeighborsClassifier cua scikit-learn
- Chon k bang kiem tra cheo (CV) tren tap train, KHONG nhin vao tap test
Chay:  python code/01_knn_iris.py
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)   # 105 train / 45 test
print("So mau train/test:", len(X_tr), "/", len(X_te))


# ---------- 1) k-NN viet tu dau (giong slide 28) ----------
def knn_predict(x, k=5):
    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))   # khoang cach Euclid toi moi mau train
    idx = np.argsort(d)[:k]                      # k lang gieng gan nhat
    return np.bincount(y_tr[idx]).argmax()       # bo phieu da so

pred_scratch = np.array([knn_predict(x, k=5) for x in X_te])
print("\n[1] k-NN tu dau (k=5, khong chuan hoa) accuracy:",
      round(accuracy_score(y_te, pred_scratch), 3))

# ---------- 2) k-NN cua scikit-learn (co chuan hoa) ----------
# Pipeline: scaler chi hoc tham so tren train, tranh ro ri du lieu
knn_sk = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn_sk.fit(X_tr, y_tr)
pred_sk = knn_sk.predict(X_te)
print("[2] k-NN sklearn (k=5, co chuan hoa) accuracy:",
      round(accuracy_score(y_te, pred_sk), 3))

# ---------- 3) Chon k bang CV 5 phan tren tap train ----------
print("\n[3] Chon k bang CV 5 phan tren tap train (co chuan hoa):")
best_k, best_s = None, -1
for k in range(1, 16):
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    s = cross_val_score(m, X_tr, y_tr, cv=5).mean()
    print(f"   k={k:2d}  CV acc = {s:.3f}")
    if s > best_s:
        best_k, best_s = k, s
print(f"-> k tot nhat theo CV: k={best_k} (CV acc = {best_s:.3f})")

knn_best = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
knn_best.fit(X_tr, y_tr)
pred_best = knn_best.predict(X_te)
print(f"   Test accuracy voi k={best_k}:", round(accuracy_score(y_te, pred_best), 3))
print("   Ma tran nham lan (hang = thuc te, cot = du doan):")
print(confusion_matrix(y_te, pred_best))
