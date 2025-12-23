import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.applications.resnet50 import preprocess_input  # Chọn đúng preprocess theo backbone

# Load mô hình tốt nhất đã lưu
model = load_model('best_model_v7.keras')

# Danh sách tên lớp
class_names = ['Angular Leaf Spot', 'Bean Rust', 'Healthy']

def predict_image(img):
    """
    Dự đoán lớp của ảnh đầu vào
    img: đường dẫn ảnh từ Gradio (type="filepath")
    """
    # Load và resize ảnh về kích thước chuẩn
    x = load_img(img, target_size=(224, 224))  # 224x224 là IMG_SIZE của mô hình
    x = img_to_array(x)                         # Chuyển ảnh thành mảng numpy
    x = np.expand_dims(x, axis=0)              # Thêm batch dimension: (1, 224, 224, 3)
    x = preprocess_input(x)                     # Chuẩn hóa ảnh theo backbone model

    # Dự đoán xác suất từng lớp
    pred = model.predict(x)
    
    # Trả về dict {tên lớp: xác suất} cho Gradio hiển thị
    return {class_names[i]: float(pred[0][i]) for i in range(len(class_names))}

# Tạo giao diện Gradio
demo = gr.Interface(
    fn=predict_image,                # Hàm dự đoán
    inputs=gr.Image(type="filepath"), # Ảnh đầu vào, trả về đường dẫn file
    outputs=gr.Label(num_top_classes=3) # Hiển thị 3 lớp có xác suất cao nhất
)

# Chạy web app
demo.launch()
