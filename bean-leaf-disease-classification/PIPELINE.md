# Pipeline hoạt động — Bean Leaf Disease Classification (v7)

Tài liệu này mô tả **pipeline end-to-end** của notebook `v7_VipPro_ChuaMD.ipynb` theo đúng luồng chạy: từ kiểm tra dữ liệu → tạo generator → huấn luyện baseline CNN → Transfer Learning (Feature Extraction + Fine-tuning) → đánh giá → chọn mô hình tốt nhất → lưu model → chạy demo Gradio.

---

## Mục lục
1. Tổng quan (Input/Output)
2. Thiết lập môi trường (Seed/Log)
3. Cấu hình dữ liệu & hyperparameters
4. Kiểm tra dữ liệu (data sanity check)
5. Trực quan dữ liệu + ảnh mẫu + thống kê ảnh
6. Pipeline huấn luyện Baseline CNN
7. Pipeline Transfer Learning (FE + FT)
8. Đánh giá mô hình (Confusion Matrix, Classification Report)
9. Tổng hợp kết quả + chọn model tốt nhất + lưu `.keras`
10. Pipeline suy luận (Inference) + Gradio UI
11. Checklist chạy lại dự án (những điểm dễ sai)

---

## 1) Tổng quan (Input/Output)

### Input chính
- **Dataset** theo chuẩn `flow_from_directory`:

```text
train/
  angular_leaf_spot/
  bean_rust/
  healthy/

val/
  angular_leaf_spot/
  bean_rust/
  healthy/
```

- **Siêu tham số cốt lõi**
  - `IMG_SIZE = (224, 224)`
  - `BATCH_SIZE = 32`
  - `EPOCHS = 150`
  - `NUM_CLASSES = 3`
  - `LR_BASE = 1e-3` (baseline + feature extraction)
  - `LR_FT = 1e-5` (fine-tuning)

### Output chính
- Các biểu đồ loss/accuracy theo epoch
- Confusion matrix + classification report
- Bảng tổng hợp kết quả (`pandas.DataFrame`)
- File model tốt nhất: **`best_model_v7.keras`**
- Web demo Gradio (local)

---

## 2) Thiết lập môi trường (Seed/Log)

### Mục tiêu
- Tái lập kết quả train (reproducible) giữa các lần chạy
- Giảm cảnh báo/log không cần thiết

### Thực hiện
- Set seed cho:
  - Python: `random.seed(SEED)`
  - NumPy: `np.random.seed(SEED)`
  - TensorFlow: `tf.random.set_seed(SEED)`
- Giảm warning:
  - `warnings.filterwarnings('ignore', category=UserWarning/FutureWarning)`
- Giảm log TF:
  - `os.environ['TF_CPP_MIN_LOG_LEVEL']='2'`
  - `tf.get_logger().setLevel('ERROR')`

### Output
- In thông báo đã setup.

---

## 3) Cấu hình dữ liệu & hyperparameters

### Mục tiêu
Định nghĩa tập trung đường dẫn dữ liệu và các tham số để các bước phía sau dùng lại.

### Biến cấu hình quan trọng
- `TRAIN_DIR = 'train'`
- `VAL_DIR = 'val'`
- `DUOI_ANH_HOP_LE = ('.jpg', '.jpeg', '.png')`
- `IMG_SIZE`, `BATCH_SIZE`, `EPOCHS`, `NUM_CLASSES`
- `LR_BASE`, `LR_FT`

---

## 4) Kiểm tra dữ liệu (data sanity check)

### Mục tiêu
Phát hiện sớm:
- File không phải ảnh nằm trong thư mục dataset
- Ảnh hỏng/không đọc được
- Phân bố dữ liệu theo lớp

### Các hàm chính
- `kiem_tra_anh(thu_muc)`
  - Duyệt file bằng `Path(thu_muc).rglob('*')`
  - Lọc theo `suffix` ∈ `DUOI_ANH_HOP_LE`
  - Dùng `Image.open(p).verify()` để kiểm tra ảnh hỏng
  - Trả về 3 danh sách: `ok`, `not_img`, `err`

- `dem_anh_theo_lop(thu_muc)`
  - Đếm số ảnh hợp lệ trong từng folder lớp

- `bao_cao(ten, thu_muc)`
  - In số lượng `ok/not_img/err`

### Output
- Thống kê train/val
- Đếm ảnh theo lớp (giúp kiểm tra cân bằng dữ liệu)

---

## 5) EDA nhanh: trực quan + ảnh mẫu + thống kê ảnh

### 5.1. Biểu đồ phân bố số lượng ảnh
- Dùng `matplotlib` vẽ bar chart cho `train_counts` và `val_counts`.

### 5.2. Hiển thị ảnh mẫu
- Hàm `hien_thi_anh_mau()`:
  - Duyệt từng lớp
  - Random chọn ảnh (`random.choice`) và hiển thị bằng `load_img`.

### 5.3. Thống kê kích thước / định dạng / kênh màu
- Hàm `thong_ke_kich_thuoc_dinh_dang_kenh_mau()`:
  - Duyệt ảnh, mở bằng PIL
  - Ghi nhận min/max `(w,h)`, `format`, `mode`

---

## 6) Pipeline huấn luyện Baseline CNN

### 6.1. Generator cho baseline CNN
- `train_datagen = ImageDataGenerator(rescale=1./255, augmentation...)`
- `val_datagen = ImageDataGenerator(rescale=1./255)`
- `flow_from_directory(...)` tạo:
  - `train_gen_cnn` (shuffle=True)
  - `val_gen_cnn` (shuffle=False)

**Output:** generator và `class_indices`.

### 6.2. Xây dựng model baseline
- Hàm `tao_cnn_co_ban(...)` tạo `Sequential`:
  - 4 block: `Conv2D` → `MaxPooling2D`
  - `Flatten` → `Dense(512)` → `Dropout(0.5)` → `Dense(NUM_CLASSES, softmax)`

### 6.3. Compile + train
- Compile:
  - Optimizer `Adam(learning_rate=LR_BASE)`
  - Loss `categorical_crossentropy`
  - Metric `accuracy`

- Callbacks:
  - `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-7)`

- Train:
  - `model.fit(train_gen_cnn, validation_data=val_gen_cnn, epochs=EPOCHS, callbacks=cb)`

---

## 7) Pipeline Transfer Learning (Feature Extraction + Fine-tuning)

Notebook triển khai Transfer Learning theo 2 giai đoạn cho từng backbone:

### 7.1. Generator cho TL
- Hàm `tao_gen_tl(preprocess_input_fn)`:
  - `ImageDataGenerator(preprocessing_function=preprocess_input_fn, augmentation...)`
  - `flow_from_directory` tạo `train_gen`, `val_gen`

**Ý nghĩa:** mỗi backbone có `preprocess_input` khác nhau → cần đưa đúng hàm vào generator.

### 7.2. Feature Extraction (FE)
Với mỗi backbone (ví dụ MobileNetV2/EfficientNetB0/ResNet50/Xception):
- Tạo backbone: `base = cfg['ctor']()`
- Freeze: `base.trainable = False`
- Build head:
  - `base` → `GlobalAveragePooling2D()` → `Dropout(cfg['dropout'])` → `Dense(NUM_CLASSES, softmax)`
- Compile với `LR_BASE`
- Fit → vẽ lịch sử → đánh giá

### 7.3. Fine-tuning (FT)
- Mở một số layer cuối bằng `mo_layer_cuoi(model, so_layer_mo)`
  - Logic: lấy `backbone = model.layers[0]` và set `trainable` có chọn lọc
- Re-compile với `LR_FT` (nhỏ hơn)
- Fit → vẽ lịch sử → đánh giá
- Lưu model vào `models_ft[ten]`

**Output:** list `ket_qua` (mỗi phần tử là dict kết quả), và dict `models_ft`.

---

## 8) Đánh giá mô hình (Confusion Matrix, Classification Report)

### Hàm `danh_gia(model, val_gen, ten_mo_hinh)`
- `val_loss, val_acc = model.evaluate(val_gen)`
- Lấy nhãn thật: `y_true = val_gen.classes`
- Dự đoán xác suất: `y_prob = model.predict(val_gen)`
- Dự đoán nhãn: `y_pred = np.argmax(y_prob, axis=1)`
- Confusion matrix:
  - `confusion_matrix(y_true, y_pred)`
  - `ConfusionMatrixDisplay(...).plot(...)`
- Classification report:
  - `classification_report(y_true, y_pred, target_names=...)`

**Output:** dict kết quả cơ bản (`model_name`, `val_loss`, `val_accuracy`) để tổng hợp sau.

---

## 9) Tổng hợp kết quả + chọn model tốt nhất + lưu `.keras`

### Tổng hợp
- `df = pd.DataFrame(ket_qua).sort_values(by='val_accuracy', ascending=False)`
- `ten_tot_nhat = df.loc[0,'model_name']`

### Chọn object model tương ứng
- Nếu `ten_tot_nhat == 'CNN cơ bản'` → dùng `model_cnn`
- Ngược lại → tìm backbone trong `models_ft` mà `ten_tot_nhat.startswith(ten)`

### Lưu model
- `best_model.save('best_model_v7.keras')`

**Output:** file `best_model_v7.keras` nằm cùng thư mục chạy notebook.

---

## 10) Pipeline suy luận (Inference) + Gradio UI

### 10.1. Load model và chuẩn hoá input
- Load model: `model = load_model('best_model_v7.keras')`
- Chuẩn hoá ảnh:
  - `load_img(img, target_size=(224,224))`
  - `img_to_array`
  - `np.expand_dims(..., axis=0)`
  - `preprocess_input(x)` (**đang dùng preprocess của ResNet50 trong cell demo**)

### 10.2. Predict và trả về kết quả
- `pred = model.predict(x)`
- Trả về dict `{class_name: prob}` cho `gr.Label`

### 10.3. Gradio Interface
- `gr.Interface(fn=predict_image, inputs=gr.Image(type='filepath'), outputs=gr.Label(num_top_classes=3))`
- `demo.launch()`

---

## 11) Checklist chạy lại (những điểm dễ sai)

1. **Đúng cấu trúc thư mục dữ liệu**
   - Phải có `train/` và `val/` và mỗi cái chứa đúng 3 folder lớp.

2. **Nhất quán thứ tự lớp (`class_indices`)**
   - `flow_from_directory` sẽ gán index theo thứ tự tên folder (thường sort alphabet).
   - Khi demo Gradio, `class_names` phải khớp đúng thứ tự output của model.

3. **Preprocess cho Gradio phải khớp backbone của model tốt nhất**
   - Trong notebook demo đang ghi cứng: `from tensorflow.keras.applications.resnet50 import preprocess_input`.
   - Nếu model tốt nhất không phải ResNet50, preprocess này có thể không phù hợp.

4. **Lỗi `NameError: np is not defined` khi chạy Gradio**
   - Cell demo có `import numpy as np`. Nếu bạn vẫn gặp lỗi, thường là do kernel/cell chạy không theo thứ tự hoặc hàm đang dùng trong context khác.
   - Cách xử lý: chạy lại cell import và cell định nghĩa `predict_image` trước khi `launch()`.

---

## Sơ đồ luồng (tóm tắt 1 dòng)

```text
Data folders → Sanity check/EDA → (A) Baseline CNN generator → Train CNN → Eval
                         ↘ (B) TL generator (preprocess per backbone) → FE → FT → Eval
→ Compare metrics → Pick best → Save best_model_v7.keras → Gradio inference UI
```
