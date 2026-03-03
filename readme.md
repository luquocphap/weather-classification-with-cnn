# Phân Loại Ảnh Thời Tiết (Weather Image Classification)

Repo này chứa mã nguồn và tài liệu cho bài toán **Phân loại ảnh các hiện tượng thời tiết** sử dụng Deep Learning và phương pháp Transfer Learning (Học chuyển giao) với các mô hình Pre-trained. 

Dữ liệu được sử dụng là **Weather Image Classification Dataset** lấy từ nền tảng Kaggle.

---

## Mục tiêu dự án
- Nắm bắt quy trình hoàn chỉnh của một bài toán Deep Learning trong Computer Vision (Thị giác máy tính).
- Thực hành xử lý dữ liệu hình ảnh trong thực tế (phức tạp hơn các tập dữ liệu cơ bản như MNIST).
- Ứng dụng các mô hình học sâu đã được huấn luyện trước (Pre-trained models) để tăng cường hiệu suất phân loại ảnh đa nhãn (11 lớp thời tiết).
- Đánh giá hiệu suất và phân tích lỗi của mô hình trực quan qua đồ thị.

---

## Tập dữ liệu (Dataset)
Tập dữ liệu bao gồm **6862 ảnh** chụp ngoài tự nhiên, phân bố vào **11 hiện tượng thời tiết khác nhau**:
1. `dew/` : Giọt sương
2. `fogsmog/` : Sương mù
3. `frost/` : Sương tuyết
4. `glaze/` : Đá băng
5. `hail/` : Mưa đá
6. `lightning/` : Sấm sét
7. `rain/` : Mưa
8. `rainbow/` : Cầu vồng
9. `rime/` : Sương giá
10. `sandstorm/` : Bão cát
11. `snow/` : Tuyết rơi

---

## Quá trình thực hiện & Kết quả

Notebook `Weather_Classification_on_Pretrained_Models.ipynb` được thực thi theo các tiến trình sau:

### 1. Tải & Giải nén dữ liệu
- **Tiến trình:** Sử dụng thư viện `kagglehub` để tải trực tiếp tập dữ liệu phiên bản mới nhất từ kho lưu trữ của Kaggle. 
- **Kết quả:** Dữ liệu tự động được tải xuống máy (hoặc Google Colab) và giải nén thành 11 thư mục con tương ứng với 11 nhãn lớp.

### 2. Tiền xử lý & Chia tập dữ liệu (Train/Val/Test Split)
- **Tiến trình:** Tiến hành xáo trộn (shuffle) dữ liệu ngẫu nhiên và phân tách tập dữ liệu thành 3 phần riêng biệt theo tỉ lệ **70% - 15% - 15%**.
- **Kết quả:** Quá trình phân tách tự động tạo thư mục `./weather_split/` với số lượng phân bổ như sau:
  - **Train:** 4798 ảnh (dùng để huấn luyện).
  - **Validation (Val):** 1023 ảnh (dùng để theo dõi và tinh chỉnh trong lúc huấn luyện).
  - **Test:** 1041 ảnh (dùng để đánh giá độ chính xác cuối cùng của mô hình).

### 3. Khám phá dữ liệu (EDA - Exploratory Data Analysis)
- **Tiến trình:** Phân tích sơ bộ dữ liệu thông qua hình ảnh. Sử dụng `matplotlib` và `PIL` để hiển thị ngẫu nhiên các lưới ảnh mẫu (4x4 grid) cho từng tập train/val/test, kèm theo nhãn hiển thị phía trên. Thư viện `plotly.express` cũng được đưa vào để phục vụ phân tích độ cân bằng nhãn.
- **Kết quả:** Giúp đánh giá bằng mắt thường độ khó của dữ liệu, sự đa dạng về góc chụp, ánh sáng và mức độ tương đồng giữa các lớp thời tiết để có chiến lược chuẩn bị đưa vào mô hình học sâu.

### 4. Xây dựng và Huấn luyện Mô hình Pre-trained
- **Tiến trình:** Xây dựng mô hình Convolutional Neural Network (CNN) dựa trên kiến trúc của các mô hình Pre-trained nổi tiếng (ví dụ: ResNet, VGG, MobileNet,...). Lớp phân loại cuối (classifier head) được thay thế để dự đoán chính xác 11 nhãn thời tiết. 
- **Kết quả:** Mô hình học được các đặc trưng hình ảnh với thời gian huấn luyện được rút ngắn đáng kể (so với huấn luyện từ đầu). Hàm Loss và Accuracy được lưu lại qua từng epoch.

### 5. Đánh giá Mô hình & Phân tích lỗi
- **Tiến trình:** Trực quan hóa quá trình huấn luyện bằng đồ thị Learning Curves (Đồ thị Loss/Accuracy) và đánh giá trên tập Test.
- **Kết quả:** Kết luận được năng lực dự đoán thực tế của mô hình (tránh overfitting/underfitting). Thông qua ma trận nhầm lẫn (Confusion Matrix), chỉ ra những lớp thời tiết nào hay bị dự đoán sai nhất (ví dụ dễ nhầm giữa *sương mù* và *sương giá*).

---

## 🛠 Hướng dẫn sử dụng
Để chạy trực tiếp mã nguồn trong Notebook này, hãy làm theo các bước sau:

1. Môi trường đề xuất: **Google Colab** hoặc Jupyter Notebook cục bộ có hỗ trợ GPU.
2. Cài đặt các thư viện cần thiết (nếu chưa có):
   ```bash
   pip install kagglehub matplotlib plotly pillow tqdm