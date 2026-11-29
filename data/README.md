# Data

Dataset: **Optical Recognition of Handwritten Digits** (UCI Machine Learning Repository), 1 797 ảnh 8×8 (64 đặc trưng, 10 lớp).
Không cần tải thủ công: dữ liệu đi kèm `scikit-learn` và được nạp bằng `sklearn.datasets.load_digits()` (không cần mạng).

- Nguồn gốc: E. Alpaydin, C. Kaynak (1998), UCI ML Repository – https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- Tiền xử lý: không biến đổi đặc trưng (Random Forest không cần chuẩn hóa); chỉ chia phân tầng 60/20/20 (train/validation/test), `random_state=0`.
- Giấy phép/quyền dùng: dataset công khai dùng cho nghiên cứu/giáo dục; repo này không chứa dữ liệu thô.
