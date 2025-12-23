# Bean Leaf Disease Classification

## Mục tiêu
Xây dựng mô hình phân loại bệnh trên lá đậu từ ảnh số, hỗ trợ nông dân và chuyên gia nông nghiệp nhận diện bệnh nhanh chóng.

- Phân loại 3 lớp:
  - `Healthy` – Lá khỏe
  - `Angular Leaf Spot` – Bệnh đốm lá góc
  - `Bean Rust` – Bệnh rỉ sắt
- Ứng dụng CNN cơ bản và Transfer Learning với các backbone nổi tiếng.
- Triển khai mô hình trên web thông qua Gradio.

---

## Dataset
- **Nguồn:** Kaggle – [Bean Leaf Lesions Classification]( https://www.kaggle.com/datasets/marquis03/bean-leaf-lesions-classification  )
- **Định dạng:** Ảnh RGB, kích thước gốc 500×500.
- **Số lượng ảnh:**

| Lớp               | Train | Validation |
|------------------|-------|------------|
| Healthy          | 341   | 44         |
| Angular Leaf Spot| 345   | 44         |
| Bean Rust        | 348   | 45         |

- **Tỷ lệ Train/Validation:** ~88,6% / 11,4%
- Dataset đã được chuẩn hóa kích thước và cân bằng giữa các lớp.

---

## Tiền xử lý dữ liệu
- Kiểm tra và loại bỏ ảnh lỗi hoặc không phải ảnh.
- Resize ảnh về 224×224.
- Chuẩn hóa giá trị pixel `[0,1]` hoặc theo preprocessing của backbone.
- Data augmentation: xoay, dịch ngang/dọc, shear, zoom, flip.

---

## Mô hình

### CNN cơ bản (Baseline)
- 4 block Conv2D + MaxPooling2D
- Flatten → Dense(512) → Dropout → Dense(3, softmax)
- Optimizer: Adam(LR=1e-3), loss: `categorical_crossentropy`
- Callback: EarlyStopping + ReduceLROnPlateau

### Transfer Learning
- Backbone: MobileNetV2, EfficientNetB0, ResNet50, Xception
- Giai đoạn:
  1. Feature Extraction: freeze toàn bộ backbone
  2. Fine-tuning: mở `N` layer cuối, LR nhỏ (`1e-5`)
- Output: GlobalAveragePooling → Dropout → Dense(3, softmax)
- Generator sử dụng preprocessing của backbone + augmentation

---

## Cài đặt

```bash
# Clone repo
git clone <repo_url>
cd <repo_folder>

# Cài đặt dependencies
pip install -r requirements.txt
```

## Chạy

- Notebook:
  - Mở và chạy file `v7_VipPro_ChuaMD.ipynb` theo thứ tự các cell.

- Gradio demo:
  - Chạy cell có phần `import gradio as gr` và `launch()` trong notebook.
  - Hoặc nếu bạn đã tách ra file chạy riêng, hãy chạy file đó bằng Python.
