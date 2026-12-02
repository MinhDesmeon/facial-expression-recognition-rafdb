# Hệ thống Nhận diện Biểu cảm Khuôn mặt Thời gian thực (FER) — BTL Thị giác Máy tính

Dự án huấn luyện, đối chiếu 3 kiến trúc mạng tích chập trên bộ dữ liệu chuẩn **RAF-DB** (7 cảm xúc cơ bản theo mô hình Paul Ekman: `Surprise`, `Fear`, `Disgust`, `Happy`, `Sad`, `Angry`, `Neutral`) và triển khai sản phẩm **Web App Demo 4 Tab** chạy thời gian thực trên CPU bằng **MediaPipe + ONNX Runtime + Grad-CAM (XAI) + Temporal Smoothing**.

---

## 1. Cấu trúc Thư mục Nộp bài & Chia sẻ Nhóm

```text
fer-rafdb/
├── notebooks/
│   ├── 01_eda_and_train.ipynb       # Huấn luyện 3 mô hình trên Google Colab (GPU T4)
│   └── 02_eval_gradcam_onnx.ipynb   # Đánh giá Test, vẽ biểu đồ, Grad-CAM & xuất ONNX
├── outputs/
│   └── figures/                     # Toàn bộ 7 hình ảnh (.png) & 2 bảng (.csv) chèn Báo cáo
│       ├── eda_distribution.png
│       ├── eda_samples.png
│       ├── augmentation_preview.png
│       ├── training_curves_comparison.png
│       ├── confusion_matrix_rafdb.png
│       ├── gradcam_correct_cases.png
│       ├── gradcam_error_cases.png
│       ├── table1_model_comparison.csv
│       └── classification_report_efficientnet_b0.csv
├── local_app/
│   ├── app.py                       # Ứng dụng Web Demo (Streamlit — 4 Tab)
│   ├── requirements.txt             # Danh sách thư viện Python
│   └── weights/                     # Trọng số đã huấn luyện (.onnx & .pth)
│       ├── mobilenetv3_fer.onnx
│       ├── best_mobilenet_v3_large.pth
│       ├── best_efficientnet_b0.pth
│       └── best_custom_cnn.pth
└── README.md
```

---

## 2. Kết quả Thực nghiệm Chính thức trên Tập kiểm tra RAF-DB Test (3.068 ảnh)

| Mô hình | Params (M) | Accuracy (%) | Macro-F1 (%) | Tốc độ CPU (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline - 5 khối Conv)** | 1.57 | 67.99% | 56.27% | 11.27 |
| **EfficientNet-B0 (Tối ưu độ chính xác)** | 4.02 | **83.25%** | **76.09%** | 19.81 |
| **MobileNetV3-Large (Triển khai Real-time)** | 4.21 | 81.75% | 75.01% | **41.52** *(ONNX: **85.10 FPS — x3.00**)* |
| **Ensemble (MobileNetV3 + EfficientNet-B0) + TTA** | 8.23 | **84.88%** | **78.28%** | — |

---

## 3. Hướng dẫn Cài đặt & Chạy Web App Demo trên Máy cá nhân (Windows)

> **Khuyến nghị:** Sử dụng **Python 3.10 hoặc Python 3.11** để tương thích đầy đủ với `mediapipe` (`mp.solutions.face_detection`).

Mở **PowerShell** tại thư mục `BTL_CV_FER_Submission` và chạy lần lượt 3 lệnh:

```powershell
# Bước 1: Tạo môi trường ảo riêng (ưu tiên Python 3.11)
py -3.11 -m venv .venv

# Bước 2: Cài đặt thư viện
.\.venv\Scripts\python.exe -m pip install -r local_app/requirements.txt "mediapipe<0.10.21"

# Bước 3: Khởi chạy giao diện Web App Demo
.\.venv\Scripts\streamlit.exe run local_app/app.py
```

*(Nếu máy chỉ cài 1 bản Python duy nhất, thay dòng 1 bằng `python -m venv .venv` và bỏ `"mediapipe<0.10.21"` ở dòng 2 — hệ thống tự động dùng fallback OpenCV nếu thiếu `mp.solutions`.)*

Sau khi chạy lệnh Bước 3, trình duyệt tự mở tại địa chỉ `http://localhost:8501` gồm **4 Tab**:
- **Tab 1 (Ảnh tĩnh & Grad-CAM):** Nhận diện một hoặc nhiều khuôn mặt (tự quét lưới phóng đại nếu ảnh tập thể đứng xa), TTA 4-view chống nhảy nhãn, biểu đồ xác suất 7 lớp và bản đồ nhiệt Grad-CAM.
- **Tab 2 (Phân tích Video):** Gắn nhãn cảm xúc theo thời gian, xuất video `.mp4`, biểu đồ tròn tỷ lệ cảm xúc (Pie Chart) và biểu đồ đường diễn biến (Timeline) kèm xuất `.csv`.
- **Tab 3 (Live Webcam):** Nhận diện thời gian thực trên CPU với ONNX Runtime + làm mượt chuỗi thời gian `Deque(N=7)` (tự xóa vết cũ khi mất mặt > 15 khung hình) và nút chụp ảnh màn hình làm báo cáo.
- **Tab 4 (Kết quả Thực nghiệm):** Bảng tổng hợp số liệu và sơ đồ kiến trúc hệ thống.


## Dữ liệu (không kèm trong repo)
Dự án dùng bộ **RAF-DB** (không đưa lên GitHub vì dung lượng và điều khoản sử dụng).
Để huấn luyện lại, tải RAF-DB từ nguồn chính thức/Kaggle: [link nguồn bạn đã dùng],
nén thành `raf-db-dataset.zip` (gồm `train/1..7` và `test/1..7`) rồi đặt vào
`BTL_CV_FER/data_zip/` trên Google Drive.

## Huấn luyện lại (tùy chọn)
- Notebook chạy trên **Google Colab (GPU)**, đường dẫn mặc định là
  `/content/drive/MyDrive/BTL_CV_FER`; đổi `DRIVE_ROOT` ở cell đầu nếu cần.
- Chỉ muốn chạy demo thì **không cần train lại**: trọng số đã có sẵn trong `local_app/weights/`.