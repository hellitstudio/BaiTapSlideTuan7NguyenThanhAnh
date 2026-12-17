"""Week 7 - Phan 3: So sanh k-NN va MLP tren Iris.

1) Cach chia cua slide (70/30, random_state=42): accuracy + ma tran nham lan
2) Kiem tra cheo 5 phan tren toan bo du lieu
3) Lap lai 30 lan chia train/test ngau nhien -> xem chenh lech co that hay chi la nhieu
Chay:  python code/03_so_sanh_knn_mlp.py
Anh luu vao results/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     StratifiedShuffleSplit, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

iris = load_iris()
X, y = iris.data, iris.target
names = list(iris.target_names)
os.makedirs("results", exist_ok=True)


def make_models():
    """3 mo hinh: scaler luon nam trong pipeline -> chi hoc tren tap train."""
    return {
        "k-NN (k=5)":            KNeighborsClassifier(n_neighbors=5),
        "k-NN (k=5, chuan hoa)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "MLP (16,8)":            make_pipeline(StandardScaler(),
                                  MLPClassifier((16, 8), max_iter=2000, random_state=0)),
    }


# ---------- 1) Cach chia cua slide ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print("=== 1) Chia 70/30 (random_state=42): 105 train / 45 test ===")
cms = {}
for name, m in make_models().items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    acc = (pred == y_te).mean()
    cms[name] = confusion_matrix(y_te, pred)
    print(f"{name:24s} train={m.score(X_tr, y_tr):.3f}  test={acc:.3f}"
          f"  (sai {int((pred != y_te).sum())}/45 mau)")

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, name in zip(axes, ["k-NN (k=5)", "MLP (16,8)"]):
    ax.imshow(cms[name], cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cms[name][i, j], ha="center", va="center",
                    color="white" if cms[name][i, j] > 7 else "black", fontsize=14)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.set_title(f"{name}: {np.trace(cms[name])}/45 đúng")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150); plt.close()

# ---------- 2) Kiem tra cheo 5 phan ----------
print("\n=== 2) Kiem tra cheo 5 phan tren toan bo 150 mau ===")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, m in make_models().items():
    s = cross_val_score(m, X, y, cv=cv)
    print(f"{name:24s} {s.mean():.3f} +/- {s.std():.3f}   cac phan: {np.round(s, 3)}")

# ---------- 3) Lap lai 30 lan chia ngau nhien ----------
print("\n=== 3) Lap lai 30 lan chia 70/30 ngau nhien ===")
res = {n: [] for n in make_models()}
for tr, te in StratifiedShuffleSplit(30, test_size=0.3, random_state=0).split(X, y):
    for name, m in make_models().items():
        res[name].append(m.fit(X[tr], y[tr]).score(X[te], y[te]))
for name, a in res.items():
    print(f"{name:24s} TB={np.mean(a):.3f}  lech chuan={np.std(a):.3f}"
          f"  min={np.min(a):.3f}  max={np.max(a):.3f}")

a, b = np.array(res["k-NN (k=5)"]), np.array(res["MLP (16,8)"])
print(f"\nMLP so voi k-NN (k=5) tren 30 lan chia: "
      f"MLP tot hon {int((b > a).sum())}, bang {int((b == a).sum())}, kem hon {int((b < a).sum())}"
      f"; chenh lech TB (MLP - kNN) = {np.mean(b - a):+.3f}")
print("Luu y: tap test chi co 45 mau, sai them 1 mau = giam 0.022 accuracy.")

plt.figure(figsize=(7, 4))
plt.boxplot(list(res.values()), tick_labels=list(res.keys()), showmeans=True)
plt.ylabel("Accuracy trên tập kiểm tra")
plt.title("30 lần chia ngẫu nhiên 70/30 trên Iris")
plt.xticks(fontsize=8); plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("results/so_sanh_30_lan_chia.png", dpi=150)
print("\nDa luu results/confusion_matrix.png va results/so_sanh_30_lan_chia.png")
