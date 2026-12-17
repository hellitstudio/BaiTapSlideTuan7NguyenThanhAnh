"""Week 7 - Phan 2: Mang no-ron nhieu lop (MLP) tren Iris.

- MLP 2 lop an (16, 8), chuan hoa dac trung (scaler chi hoc tren train)
- Ve duong mat mat (loss) theo epoch -> results/mlp_loss_curve.png
- Thu nhieu random_state de thay ket qua phu thuoc khoi tao trong so
Chay:  python code/02_mlp_iris.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

sc = StandardScaler().fit(X_tr)                  # chi hoc tham so tren tap train
Xtr_s, Xte_s = sc.transform(X_tr), sc.transform(X_te)

# ---------- 1) MLP (16, 8), random_state=0 (giong slide 62) ----------
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(Xtr_s, y_tr)
pred = mlp.predict(Xte_s)
print("[1] MLP (16, 8) test accuracy:", round(accuracy_score(y_te, pred), 3))
print("    Train accuracy:", round(mlp.score(Xtr_s, y_tr), 3),
      "| so epoch da chay:", mlp.n_iter_, "| loss cuoi:", round(mlp.loss_, 4))
print("    Ma tran nham lan (hang = thuc te, cot = du doan):")
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=iris.target_names, digits=3))

# ---------- 2) Duong mat mat theo epoch ----------
os.makedirs("results", exist_ok=True)
plt.figure(figsize=(6, 4))
plt.plot(mlp.loss_curve_, color="#3d85c6", lw=2)
plt.yscale("log")
plt.xlabel("Epoch"); plt.ylabel("Mất mát huấn luyện (thang log)")
plt.title("MLP (16, 8) trên Iris: mất mát giảm theo epoch")
plt.tight_layout(); plt.savefig("results/mlp_loss_curve.png", dpi=150)
print("Da luu results/mlp_loss_curve.png")

# ---------- 3) Anh huong cua khoi tao ngau nhien ----------
accs = []
for seed in range(10):
    m = MLPClassifier((16, 8), max_iter=2000, random_state=seed).fit(Xtr_s, y_tr)
    accs.append(m.score(Xte_s, y_te))
print("\n[3] MLP voi 10 random_state khac nhau (cung 1 cach chia train/test):")
print("   ", [round(a, 3) for a in accs])
print(f"    trung binh = {np.mean(accs):.3f}, do lech chuan = {np.std(accs):.3f},"
      f" min = {min(accs):.3f}, max = {max(accs):.3f}")
