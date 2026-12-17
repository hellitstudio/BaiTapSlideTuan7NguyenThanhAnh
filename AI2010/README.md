# AI2010 – Week 7: K-Nearest Neighbors và Multi-Layer Perceptron

## 1. Giới thiệu
Dự án thực hành phân loại dữ liệu hoa Iris bằng hai thuật toán Machine Learning:
- K-Nearest Neighbors (KNN)
- Multi-Layer Perceptron (MLP)

Mục tiêu là tìm hiểu cách hoạt động, đánh giá và so sánh hiệu suất của hai mô hình.

## 2. Dataset
Sử dụng bộ dữ liệu Iris gồm:
- 150 mẫu dữ liệu.
- 4 đặc trưng đầu vào.
- 3 lớp phân loại: Setosa, Versicolor và Virginica.

## 3. Công nghệ sử dụng
- Python
- NumPy
- Scikit-learn
- Matplotlib

## 4. Cấu trúc dự án

```text
AI2010/
├── ai2010-week7/
│   ├── code/
│   │   ├── 01_knn_iris.py
│   │   ├── 02_mlp_iris.py
│   │   └── 03_so_sanh_knn_mlp.py
│   ├── results/
│   ├── README.md
│   └── requirements.txt
├── README.md
└── files.zip
```

## 5. Cài đặt

Cài đặt các thư viện cần thiết:

```bash
cd ai2010-week7
pip install -r requirements.txt
```

## 6. Cách chạy chương trình

```bash
python code/01_knn_iris.py
python code/02_mlp_iris.py
python code/03_so_sanh_knn_mlp.py
```

## 7. Kết quả
Dự án thực hiện:
- Huấn luyện mô hình KNN.
- Huấn luyện mô hình MLP.
- Đánh giá độ chính xác trên tập kiểm tra.
- So sánh hiệu suất giữa hai mô hình.
- Trực quan hóa kết quả bằng biểu đồ và ma trận nhầm lẫn.

## 8. Kết luận
Thông qua bài thực hành, dự án giúp hiểu rõ hơn về hai phương pháp phân loại KNN và MLP, cách đánh giá mô hình Machine Learning và vai trò của tiền xử lý dữ liệu.
