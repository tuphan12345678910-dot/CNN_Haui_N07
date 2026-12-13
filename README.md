# NGHIÊN CỨU MÔ HÌNH CNN NHẬN DẠNG TRẠNG THÁI TÀI XẾ Ô TÔ

**Đồ án Mạng nơ-ron nhân tạo – Nhóm 07**  
**Trường Điện - Điện tử – Đại học Công nghiệp Hà Nội**  
**Năm thực hiện: 2026**

---

## 1. Thông tin đề tài

| Nội dung | Thông tin |
|---|---|
| Tên đề tài | Nghiên cứu mô hình CNN nhận dạng trạng thái tài xế ô tô |
| Môn học | Đồ án Mạng nơ-ron nhân tạo |
| Giảng viên hướng dẫn | ThS. Nguyễn Thị Thu |
| Nhóm thực hiện | Nhóm 07 |
| Lớp – Khóa | 20261FE6118001 |
| Đơn vị | Trường Điện - Điện tử, Đại học Công nghiệp Hà Nội |
| Năm thực hiện | 2026 |

### Thành viên nhóm

| STT | Họ và tên | Mã sinh viên |
|---:|---|---|
| 1 | Nguyễn Đức Đô | 2023607492 |
| 2 | Nguyễn Tiến Mạnh | 2023600955 |
| 3 | Trần Hoàng Long | 2023600564 |
| 4 | Ngô Công Vinh | 2023600451 |
| 5 | Phan Đình Tú | 20236004018 |

## 2. Giới thiệu đề tài

Đề tài nghiên cứu và xây dựng hệ thống nhận diện trạng thái mắt nhằm hỗ trợ phát hiện dấu hiệu buồn ngủ của tài xế. Hệ thống sử dụng hình ảnh thu được từ camera, phát hiện khuôn mặt và trích xuất vùng mắt, sau đó phân loại trạng thái mắt thành hai lớp:

- `open`: mắt mở.
- `closed`: mắt nhắm.

Mô hình học sâu được sử dụng là **mạng nơ-ron tích chập (CNN)**. Trong chương trình nhận diện, mô hình CNN được kết hợp với chỉ số **Eye Aspect Ratio (EAR)** tính từ các điểm landmark của mắt. Khi trạng thái nhắm mắt được duy trì liên tục đủ thời gian cài đặt, chương trình hiển thị cảnh báo buồn ngủ.

### Mục tiêu

- Tìm hiểu mạng nơ-ron nhân tạo và mạng nơ-ron tích chập CNN.
- Xây dựng mô hình CNN phân loại ảnh mắt mở và mắt nhắm.
- Tiền xử lý dữ liệu ảnh và huấn luyện mô hình.
- Kết hợp CNN, thư viện Dlib và chỉ số EAR để theo dõi trạng thái mắt.
- Thử nghiệm nhận diện qua webcam hoặc video và đưa ra cảnh báo khi phát hiện dấu hiệu nhắm mắt kéo dài.

### Phạm vi

Đề tài tập trung vào nhận diện trạng thái mắt từ hình ảnh và video trong môi trường mô phỏng. Theo báo cáo môn học, hệ thống chưa được triển khai trên phần cứng thực tế hoặc tích hợp trực tiếp vào phương tiện giao thông.

## 3. Nguyên lý hoạt động của hệ thống

Quy trình tổng quát:

1. Nhận hình ảnh từ webcam hoặc video đầu vào.
2. Điều chỉnh kích thước khung hình và chuyển sang ảnh xám.
3. Sử dụng bộ phát hiện khuôn mặt của Dlib để tìm khuôn mặt.
4. Sử dụng mô hình landmark 68 điểm để xác định vị trí hai mắt.
5. Cắt vùng mắt trái và mắt phải, đưa từng vùng ảnh về kích thước `64 × 64`.
6. Chuẩn hóa giá trị pixel và đưa ảnh vào mô hình CNN để dự đoán xác suất mắt mở.
7. Tính chỉ số EAR từ 6 điểm landmark của mỗi mắt.
8. Làm mượt kết quả CNN và EAR qua các khung hình gần nhất.
9. Xác định trạng thái nhắm mắt dựa trên ngưỡng CNN hoặc EAR.
10. Nếu trạng thái nhắm mắt kéo dài đủ thời gian thiết lập, hiển thị cảnh báo `CANH BAO: NGU GAT!`.

**Lưu ý:** CNN thực hiện phân loại ảnh mắt thành `open` hoặc `closed`. EAR là một tín hiệu bổ sung trong bước nhận diện thời gian thực; không phải là một lớp đầu ra của mô hình CNN.

## 4. Dataset

- **Tên bộ dữ liệu được sử dụng trong báo cáo:** MRL Eye Dataset.
- **Nội dung:** hình ảnh mắt ở hai trạng thái mắt mở (`Open Eye`) và mắt nhắm (`Closed Eye`).
- **Link dataset:** `[BỔ SUNG LINK DATASET TẠI ĐÂY]`
- **Thư mục dữ liệu mà mã nguồn huấn luyện đọc:** `data/train/`.

Sắp xếp dữ liệu theo cấu trúc:

```text
data/
└── train/
    ├── closed/
    │   ├── image_001.jpg
    │   └── ...
    └── open/
        ├── image_001.jpg
        └── ...
```

Tên thư mục có ý nghĩa quan trọng vì Keras tự gán nhãn theo thứ tự tên lớp. Mã nguồn `train.py` yêu cầu mapping:

```python
{'closed': 0, 'open': 1}
```

Chương trình `realtime.py` đang hiểu xác suất dự đoán lớn hơn `0.5` là mắt mở. Vì vậy cần kiểm tra dòng `Class indices` được in ra khi huấn luyện. Nếu mapping khác, phải điều chỉnh logic phân loại trong chương trình nhận diện.

## 5. Kiến trúc mô hình CNN

Ảnh đầu vào được chuyển về ảnh xám có kích thước **64 × 64 × 1**. Mạng CNN gồm ba khối tích chập, tiếp theo là các lớp kết nối đầy đủ và một nơ-ron đầu ra dùng hàm Sigmoid.

| Tầng | Cấu hình | Hàm kích hoạt / chức năng |
|---|---|---|
| Input | `64 × 64 × 1` | Ảnh xám |
| Conv2D 1 | 32 bộ lọc, kernel `3 × 3` | ReLU |
| BatchNormalization 1 | Chuẩn hóa theo batch | — |
| MaxPooling2D 1 | Pool `2 × 2` | Giảm kích thước đặc trưng |
| Conv2D 2 | 64 bộ lọc, kernel `3 × 3` | ReLU |
| BatchNormalization 2 | Chuẩn hóa theo batch | — |
| MaxPooling2D 2 | Pool `2 × 2` | Giảm kích thước đặc trưng |
| Conv2D 3 | 128 bộ lọc, kernel `3 × 3` | ReLU |
| BatchNormalization 3 | Chuẩn hóa theo batch | — |
| MaxPooling2D 3 | Pool `2 × 2` | Giảm kích thước đặc trưng |
| Flatten | Chuyển tensor thành vector | — |
| Dense | 256 nơ-ron | ReLU |
| Dropout | Tỷ lệ 0.5 | Hạn chế overfitting |
| Output Dense | 1 nơ-ron | Sigmoid |

Đầu ra Sigmoid biểu diễn xác suất dự đoán cho lớp `open` theo mapping nhãn mà mã nguồn yêu cầu. Giá trị dự đoán được so sánh với ngưỡng `THRESH` trong `realtime.py`.

## 6. Huấn luyện mô hình

### Tiền xử lý và chia dữ liệu

Theo mã nguồn `train.py`:

- Đọc ảnh từ `data/train/`.
- Resize ảnh về `64 × 64`.
- Chuyển ảnh sang thang xám (`grayscale`).
- Chuẩn hóa pixel bằng phép chia cho `255`.
- Chia dữ liệu thành 80% huấn luyện và 20% validation thông qua `validation_split=0.2`.
- Tập huấn luyện có tăng cường dữ liệu: lật ngang, thay đổi độ sáng, xoay nhẹ và zoom.
- Tập validation không áp dụng tăng cường dữ liệu.

### Tham số huấn luyện trong mã nguồn hiện tại

| Tham số | Giá trị trong `train.py` |
|---|---:|
| Kích thước ảnh | `64 × 64` |
| Batch size | `32` |
| Epoch tối đa | `5` |
| Patience của EarlyStopping | `4` |
| Optimizer | Adam |
| Loss function | Binary Crossentropy |
| Metric | Accuracy |
| ReduceLROnPlateau | Theo dõi `val_loss`, factor `0.5`, patience `2`, min_lr `1e-6` |
| ModelCheckpoint | Lưu `best_model.keras` theo `val_loss` |
| Mô hình cuối | Lưu thành `final_model.keras` |

Mã nguồn còn tính `class_weight` từ số lượng ảnh của từng lớp nhằm hỗ trợ trường hợp dữ liệu mất cân bằng.

### Lưu ý về khác biệt giữa báo cáo và mã nguồn

Trong bảng thông số của báo cáo Word, nhóm ghi:

- Epoch tối đa: `20`.
- EarlyStopping: `patience = 5`.
- ModelCheckpoint: theo dõi `val_accuracy`.

Tuy nhiên, mã nguồn `train.py` được cung cấp hiện tại đang đặt:

- `EPOCHS = 5`.
- `PATIENCE = 4`.
- ModelCheckpoint theo dõi `val_loss`.

Ngoài ra, báo cáo mô tả tăng cường dữ liệu bằng lật ngang, trong khi `train.py` còn có thay đổi độ sáng, xoay và zoom. README này ghi riêng thông số theo từng nguồn để tránh nhầm lẫn: **khi chạy chương trình, các giá trị thực tế được áp dụng là giá trị trong `train.py`**. Nếu nhóm muốn thông số trong báo cáo và chương trình trùng nhau, cần thống nhất và cập nhật một trong hai nguồn.

## 7. Cài đặt môi trường

Khuyến nghị sử dụng Python và môi trường ảo.

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

**Windows:**
```bash
.venv\Scripts\activate
```

Cài đặt các thư viện được sử dụng:

```bash
pip install numpy opencv-python dlib tensorflow
```

Nếu cài đặt `dlib` gặp lỗi, cần chuẩn bị môi trường build phù hợp với hệ điều hành và phiên bản Python.

### Tệp landmark Dlib

Chương trình nhận diện yêu cầu tệp:

```text
shape_predictor_68_face_landmarks.dat
```

Đặt tệp này cùng cấp với `realtime.py`. Tệp được dùng để xác định 68 điểm landmark trên khuôn mặt, từ đó lấy vị trí hai mắt và tính EAR.

## 8. Cấu trúc thư mục dự án

```text
project/
├── data/
│   └── train/
│       ├── closed/
│       └── open/
├── output/
├── train.py
├── realtime.py
├── best_model.keras
├── final_model.keras
└── shape_predictor_68_face_landmarks.dat
```

| Tệp / thư mục | Chức năng |
|---|---|
| `data/train/closed/` | Ảnh mắt nhắm dùng cho huấn luyện và validation |
| `data/train/open/` | Ảnh mắt mở dùng cho huấn luyện và validation |
| `train.py` | Tiền xử lý dữ liệu, xây dựng và huấn luyện CNN |
| `realtime.py` | Nhận diện trạng thái mắt từ webcam hoặc video |
| `best_model.keras` | Mô hình được lưu trong quá trình huấn luyện theo tiêu chí checkpoint |
| `final_model.keras` | Mô hình được lưu sau khi kết thúc huấn luyện |
| `shape_predictor_68_face_landmarks.dat` | Bộ dự đoán landmark 68 điểm của Dlib |
| `output/` | Nơi lưu video kết quả khi đầu vào là video có sẵn |

Khi chạy `realtime.py`, chương trình ưu tiên tải `best_model.keras`; nếu không tải được, chương trình thử tải `best_model.h5`. Vì vậy cần bảo đảm có tệp mô hình phù hợp trước khi chạy.

## 9. Hướng dẫn sử dụng

### 9.1. Chuẩn bị dữ liệu và huấn luyện

Đặt ảnh vào đúng hai thư mục `closed` và `open`, sau đó chạy:

```bash
python train.py
```

Theo dõi thông tin `Class indices` trong terminal. Kết quả mong muốn:

```text
{'closed': 0, 'open': 1}
```

Sau khi huấn luyện, chương trình lưu `best_model.keras` và `final_model.keras` tại thư mục chạy lệnh.

### 9.2. Nhận diện bằng webcam

Đặt `best_model.keras` (hoặc mô hình tương thích), `shape_predictor_68_face_landmarks.dat` và `realtime.py` trong thư mục làm việc, sau đó chạy:

```bash
python realtime.py
```

Chương trình mở webcam mặc định. Nhấn phím `q` trên cửa sổ hiển thị để thoát.

### 9.3. Nhận diện từ video

```bash
python realtime.py "videos/ten_video.mp4"
```

Thay đường dẫn ví dụ bằng video cần xử lý. Video kết quả được lưu trong thư mục `output/` theo dạng:

```text
output/ten_video_result.mp4
```

Nhấn `q` để dừng quá trình xử lý.

## 10. Các tham số nhận diện thời gian thực

Các giá trị dưới đây được lấy từ phần cấu hình trong `realtime.py`.

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---:|---|
| `IMG_SIZE` | `64` | Kích thước ảnh mắt đưa vào CNN |
| `PROC_WIDTH` | `640` | Chiều rộng khung hình sau khi resize |
| `THRESH` | `0.5` | Ngưỡng xác suất CNN để phân loại mắt mở |
| `EAR_THRESH` | `0.22` | Ngưỡng EAR; thấp hơn ngưỡng được xem là mắt nhắm |
| `SLEEP_SECONDS` | `0.5` giây | Thời gian nhắm mắt liên tục để kích hoạt cảnh báo |
| `SMOOTH` | `5` | Số kết quả gần nhất dùng để làm mượt |
| `SLEEP_FRAMES` | Tính theo FPS | Số frame tương ứng với thời gian cảnh báo |

Các ngưỡng này là giá trị mặc định trong mã nguồn, có thể cần hiệu chỉnh theo camera, điều kiện ánh sáng, góc quay và đặc điểm người được nhận diện.

## 11. Thử nghiệm và đánh giá

Báo cáo mô tả các tình huống kiểm tra trạng thái hai mắt như sau:

| Trạng thái thực tế | Kết quả nhận dạng | Hiển thị / phản hồi theo báo cáo |
|---|---|---|
| Mắt mở – mắt mở | `Open-Open` | Bình thường |
| Mắt nhắm – mắt mở | `Closed-Open` | Không hiển thị cảnh báo |
| Mắt mở – mắt nhắm | `Open-Closed` | Không hiển thị cảnh báo |
| Hai mắt nhắm liên tục | `Closed-Closed` | Cảnh báo buồn ngủ |

Báo cáo cũng trình bày thử nghiệm trong điều kiện ánh sáng tốt và kém. Phần kết luận báo cáo nhận định mô hình có khả năng phân loại mắt mở/mắt nhắm và hệ thống có thể theo dõi trạng thái mắt qua webcam để đưa ra cảnh báo khi mắt nhắm liên tục.

**Lưu ý về số liệu:** README này không tự thêm phần trăm Accuracy, Precision, Recall, F1-score hoặc số lượng ảnh của từng lớp vì các thông tin đó cần được lấy chính xác từ kết quả huấn luyện/thực nghiệm của nhóm. Nếu muốn công bố các chỉ số định lượng, hãy bổ sung số liệu thực tế vào đây.

## 12. Hạn chế và hướng phát triển

### Hạn chế

- Hệ thống hiện tập trung vào trạng thái mắt mở và mắt nhắm.
- Ánh sáng yếu hoặc thay đổi, góc nhìn lớn và việc che khuất mắt có thể ảnh hưởng đến kết quả.
- Chương trình hiện xử lý khuôn mặt có diện tích lớn nhất trong mỗi khung hình.
- Ngưỡng CNN và EAR có thể cần điều chỉnh theo người dùng và camera.
- Theo phạm vi báo cáo, hệ thống chưa triển khai trên phần cứng thực tế hoặc tích hợp trực tiếp vào xe.

### Hướng phát triển được đề xuất trong báo cáo

1. Mở rộng dữ liệu huấn luyện, đa dạng hơn về ánh sáng, góc nhìn và người đeo kính.
2. Thử nghiệm các kiến trúc như ResNet, MobileNet hoặc EfficientNet.
3. Kết hợp thêm tần suất chớp mắt, hành động ngáp, tư thế đầu và hướng nhìn.
4. Cải thiện xử lý ảnh trong điều kiện ánh sáng yếu hoặc thay đổi.
5. Tối ưu mô hình để triển khai trên thiết bị nhúng như Raspberry Pi hoặc Jetson Nano.
6. Nghiên cứu tích hợp hệ thống vào phương tiện giao thông và bổ sung cơ chế cảnh báo phù hợp.

## 13. Tài liệu tham khảo

Các tài liệu được liệt kê trong báo cáo:

1. Nguyễn Đình Thúc, *Giáo trình mạng Nơron: Phương pháp và ứng dụng*, NXB Giáo dục, 2000.
2. Trần Hùng Cường, Nguyễn Phương Nga, *Giáo trình trí tuệ nhân tạo*, GDVN, 2014.
3. Trần Hoài Linh, *Mạng Nơ-ron và ứng dụng trong xử lý tín hiệu*, 2019.
4. N. N. T. Anh, V. Q. Phước, P. H. Phong, “Đánh giá các tham số của mô hình mạng nơ-ron tích chập...,” *Tạp chí KH&CN, ĐH Khoa học, ĐH Huế*, tập 18, số 1, 2021.
5. Keras Documentation – Conv2D layer: https://keras.io/api/layers/convolution_layers/convolution2d/
6. Dlib C++ Library – Davis E. King: https://dlib.net/

---

## 14. Ghi chú

README được tổng hợp từ báo cáo `baocaonhom7.docx` và hai tệp mã nguồn `train.py`, `realtime.py`. Những chỗ cần bổ sung dữ liệu thực tế (đặc biệt là đường dẫn dataset và các chỉ số đánh giá định lượng) được giữ dưới dạng ghi chú, không tự suy đoán.
