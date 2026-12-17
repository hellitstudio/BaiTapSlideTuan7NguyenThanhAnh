# AI2010 – Bài tập Week 7: k-NN và MLP trên bộ dữ liệu Iris

Bài tập theo phần "Thảo luận và hoạt động" (slide Buổi 8: *AI hoạt động như thế nào? – Từ hệ chuyên gia đến học máy và học sâu*):
chạy code k-NN và MLP bằng scikit-learn trên hoa Iris, so sánh độ chính xác trên tập kiểm tra.

## Cấu trúc

```
code/
  01_knn_iris.py          k-NN tự viết (NumPy) + scikit-learn, chọn k bằng CV trên tập train
  02_mlp_iris.py          MLP 2 lớp ẩn (16, 8), đường mất mát, ảnh hưởng của khởi tạo ngẫu nhiên
  03_so_sanh_knn_mlp.py   So sánh k-NN và MLP: tập test, CV 5 phần, 30 lần chia ngẫu nhiên
results/                  Kết quả chạy thật (ket_qua_0X.txt) và hình minh họa (.png)
requirements.txt
```

## Cách chạy

```bash
pip install -r requirements.txt
python code/01_knn_iris.py
python code/02_mlp_iris.py
python code/03_so_sanh_knn_mlp.py
```

Chạy từ thư mục gốc của repo. Dữ liệu Iris lấy từ `sklearn.datasets.load_iris`, không cần tải thêm.

## Thiết lập

- Chia 70/30 có phân tầng (`stratify=y`, `random_state=42`): 105 mẫu train, 45 mẫu test.
- k-NN: k = 5, khoảng cách Euclid, bỏ phiếu đa số.
- MLP: 2 lớp ẩn (16, 8), `max_iter=2000`, `random_state=0`; `StandardScaler` chỉ học tham số trên tập train.

## Kết quả chính (tập test 45 mẫu)

| Mô hình | Train | Test | Số mẫu sai |
|---|---|---|---|
| k-NN (k=5) | 0,971 | **0,978** | 1 |
| k-NN (k=5, chuẩn hóa) | 0,981 | 0,911 | 4 |
| MLP (16, 8) | 0,990 | 0,956 | 2 |

Kiểm tra độ tin cậy (đầy đủ trong `results/`):

| Mô hình | CV 5 phần | Trung bình 30 lần chia 70/30 |
|---|---|---|
| k-NN (k=5) | 0,953 ± 0,016 | 0,965 ± 0,025 |
| k-NN (k=5, chuẩn hóa) | 0,953 ± 0,034 | 0,947 ± 0,029 |
| MLP (16, 8) | 0,960 ± 0,025 | 0,958 ± 0,031 |

**Nhận xét:** trên một lần chia, k-NN hơn MLP đúng 1 mẫu (44/45 so với 43/45). Khi lặp lại nhiều lần chia, hai mô hình
gần như ngang nhau, nên không thể kết luận mô hình nào tốt hơn trên Iris. Kết quả của MLP cũng thay đổi theo
`random_state` (10 lần thử: 0,911 – 0,956).
