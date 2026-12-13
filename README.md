# Nghiên cứu mô hình CNN nhận dạng trạng thái tài xế ô tô

**Đồ án Mạng nơ-ron nhân tạo – Trường Điện - Điện tử, Đại học Công nghiệp Hà Nội**

## 1. Giới thiệu

Đây là đồ án/báo cáo kết thúc môn học về xây dựng hệ thống phát hiện
trạng thái buồn ngủ của người lái xe hoặc người dùng thông qua hình ảnh
từ webcam hoặc video.

Hệ thống kết hợp hai phương pháp:

-   **CNN (Convolutional Neural Network):** phân loại ảnh mắt thành hai
    trạng thái `open` (mắt mở) và `closed` (mắt nhắm).
-   **EAR (Eye Aspect Ratio):** tính tỷ lệ chiều cao và chiều rộng của
    mắt dựa trên 6 điểm landmark. Giá trị EAR thấp có thể cho thấy mắt
    đang nhắm.

Kết quả từ CNN và EAR được kết hợp để xác định trạng thái mắt. Nếu mắt
nhắm liên tục trong khoảng thời gian thiết lập, chương trình hiển thị
cảnh báo buồn ngủ.

## 2. Chức năng chính

-   Huấn luyện mô hình CNN để nhận diện mắt mở/mắt nhắm.
-   Phát hiện khuôn mặt và các điểm landmark trên khuôn mặt.
-   Xác định trạng thái mắt bằng CNN kết hợp EAR.
-   Làm mượt kết quả dự đoán qua một số frame liên tiếp.
-   Chạy nhận diện trực tiếp bằng webcam.
-   Nhận diện từ video có sẵn và lưu video kết quả vào thư mục
    `output/`.

## 3. Cấu trúc thư mục

Cấu trúc tham khảo để chạy chương trình:

``` text
project/
├── data/
│   └── train/
│       ├── closed/
│       └── open/
├── output/
├── realtime.py
├── train.py
├── best_model.keras
├── final_model.keras
└── shape_predictor_68_face_landmarks.dat
```

Trong đó:

-   `data/train/closed/`: ảnh mắt nhắm dùng cho huấn luyện và
    validation.
-   `data/train/open/`: ảnh mắt mở dùng cho huấn luyện và validation.
-   `train.py`: tiền xử lý dữ liệu, xây dựng và huấn luyện mô hình CNN.
-   `realtime.py`: chạy nhận diện bằng webcam hoặc video.
-   `best_model.keras`: mô hình có `val_loss` tốt nhất trong quá trình
    huấn luyện.
-   `final_model.keras`: mô hình được lưu sau khi kết thúc huấn luyện.
-   `shape_predictor_68_face_landmarks.dat`: tệp landmark 68 điểm của
    dlib, cần có khi chạy nhận diện.

> Tên thư mục lớp cần đúng là `closed` và `open` để mapping nhãn tương
> ứng là `closed: 0`, `open: 1`.

## 4. Dataset

-   **Nguồn dataset:** \[BỔ SUNG LINK DATASET TẠI ĐÂY\]
-   **Nhãn dữ liệu:** `closed` (mắt nhắm) và `open` (mắt mở).
-   **Cách tổ chức:** đặt ảnh vào hai thư mục lớp tương ứng trong
    `data/train/`.

Khi chạy `train.py`, dữ liệu được chia thành: - 80% cho tập huấn
luyện. - 20% cho tập validation.

Tập huấn luyện có áp dụng augmentation gồm lật ngang, thay đổi độ sáng,
xoay nhẹ và zoom. Tập validation chỉ được chuẩn hóa giá trị pixel, không
áp dụng augmentation.

## 5. Cài đặt môi trường

Khuyến nghị sử dụng Python trong môi trường ảo.

Cài đặt các thư viện cần thiết:

``` bash
pip install numpy opencv-python dlib tensorflow
```

Nếu cài đặt `dlib` gặp lỗi, có thể cần chuẩn bị môi trường build phù hợp
với hệ điều hành và phiên bản Python đang sử dụng.

Ngoài các thư viện Python, cần chuẩn bị tệp:

``` text
shape_predictor_68_face_landmarks.dat
```

Đặt tệp này cùng cấp với `realtime.py`. Chương trình sử dụng tệp trên để
xác định 68 điểm landmark trên khuôn mặt.

## 6. Huấn luyện mô hình

### Bước 1: Chuẩn bị dữ liệu

Đảm bảo dữ liệu được sắp xếp đúng cấu trúc:

``` text
data/train/closed/
data/train/open/
```

### Bước 2: Chạy huấn luyện

``` bash
python train.py
```

Các tham số chính trong `train.py`:

  Tham số          Giá trị Ý nghĩa
  -------------- --------- --------------------------------
  `IMG_SIZE`            64 Kích thước ảnh đầu vào 64 × 64
  `BATCH_SIZE`          32 Số ảnh trong mỗi batch
  `EPOCHS`               5 Số epoch tối đa
  `PATIENCE`             4 Số epoch chờ của EarlyStopping

Mô hình CNN gồm 3 khối tích chập (Conv2D), Batch Normalization và Max
Pooling; sau đó là các lớp Flatten, Dense, Dropout và đầu ra Sigmoid để
phân loại nhị phân.

Trong quá trình huấn luyện, chương trình sử dụng: - Adam optimizer. -
Binary Crossentropy loss. - Accuracy để theo dõi độ chính xác. - Class
weight để hỗ trợ cân bằng khi số lượng ảnh giữa hai lớp chênh lệch. -
EarlyStopping, ModelCheckpoint và ReduceLROnPlateau để hỗ trợ quá trình
huấn luyện.

Sau khi chạy, chương trình lưu: - `best_model.keras`: trọng số mô hình
tốt nhất theo `val_loss`. - `final_model.keras`: mô hình tại thời điểm
kết thúc quá trình huấn luyện.

Đồng thời, hãy kiểm tra dòng `Class indices` trong kết quả chạy. Mapping
cần là:

``` text
{'closed': 0, 'open': 1}
```

Nếu mapping khác, cần điều chỉnh logic phân loại trong `realtime.py` cho
phù hợp.

## 7. Chạy chương trình nhận diện

### 7.1. Nhận diện bằng webcam

Đặt các tệp mô hình và landmark cần thiết cùng cấp với `realtime.py`,
sau đó chạy:

``` bash
python realtime.py
```

Chương trình mở webcam mặc định. Nhấn phím `q` trên cửa sổ hiển thị để
thoát.

### 7.2. Nhận diện từ video có sẵn

Chạy lệnh:

``` bash
python realtime.py "videos/ten_video.mp4"
```

Thay `videos/ten_video.mp4` bằng đường dẫn video cần xử lý.

Video kết quả được lưu tự động trong thư mục `output/` với tên dạng:

``` text
output/ten_video_result.mp4
```

Nhấn `q` để dừng quá trình xử lý.

## 8. Nguyên lý xử lý trong thời gian thực

Quy trình xử lý chính:

1.  Đọc frame từ webcam hoặc video.
2.  Đưa frame về chiều rộng xử lý chuẩn.
3.  Chuyển ảnh sang ảnh xám và phát hiện khuôn mặt bằng dlib.
4.  Chọn khuôn mặt có diện tích lớn nhất.
5.  Xác định landmark và cắt vùng mắt trái, mắt phải.
6.  Resize từng vùng mắt về 64 × 64, chuẩn hóa pixel và đưa vào CNN.
7.  Tính EAR cho từng mắt từ các điểm landmark.
8.  Làm mượt kết quả CNN và EAR bằng trung bình trên các frame gần nhất.
9.  Xác định mắt nhắm nếu kết quả CNN thấp hơn ngưỡng hoặc EAR thấp hơn
    ngưỡng.
10. Nếu trạng thái mắt nhắm kéo dài đủ thời gian cài đặt, hiển thị cảnh
    báo `CANH BAO: NGU GAT!`.

Các tham số có thể điều chỉnh trong `realtime.py`:

  Tham số             Giá trị mặc định Ý nghĩa
  ----------------- ------------------ -----------------------------------------
  `IMG_SIZE`                        64 Kích thước ảnh mắt đầu vào
  `PROC_WIDTH`                     640 Chiều rộng frame khi xử lý
  `THRESH`                         0.5 Ngưỡng xác suất CNN để phân loại mắt mở
  `EAR_THRESH`                    0.22 Ngưỡng EAR để xác định mắt nhắm
  `SLEEP_SECONDS`             0.5 giây Thời gian nhắm mắt liên tục để cảnh báo
  `SMOOTH`                           5 Số frame gần nhất dùng để làm mượt

Các ngưỡng trên là giá trị mặc định trong mã nguồn và có thể cần điều
chỉnh theo người dùng, camera, ánh sáng và dữ liệu thực tế.

## 9. Lưu ý và giới hạn

-   Cần có webcam hoạt động hoặc đường dẫn video hợp lệ.
-   Cần có một trong hai tệp mô hình `best_model.keras` hoặc
    `best_model.h5` để chạy `realtime.py`. Chương trình ưu tiên
    `best_model.keras` và chỉ chuyển sang `best_model.h5` nếu không tải
    được tệp `.keras`.
-   Cần có `shape_predictor_68_face_landmarks.dat` trong thư mục chạy
    chương trình.
-   Hệ thống hiện chỉ xử lý khuôn mặt có diện tích lớn nhất trong frame.
-   Điều kiện ánh sáng, góc quay, chất lượng camera và việc che khuất
    mắt có thể ảnh hưởng đến kết quả.
-   Ngưỡng CNN và EAR cần được đánh giá, hiệu chỉnh bằng dữ liệu thử
    nghiệm phù hợp.
-   Đây là sản phẩm phục vụ mục đích học tập và thử nghiệm; không nên
    xem cảnh báo của hệ thống là căn cứ duy nhất để đánh giá mức độ tỉnh
    táo hoặc bảo đảm an toàn khi lái xe.

## 10. Tác giả và thông tin báo cáo

-   **Tên đề tài:** Hệ thống phát hiện trạng thái buồn ngủ thông qua
    hình ảnh mắt.
-   **Môn học:** \[BỔ SUNG TÊN MÔN HỌC\]
-   **Giảng viên hướng dẫn:** \[BỔ SUNG\]
-   **Sinh viên thực hiện:** \[BỔ SUNG\]
-   **Lớp:** \[BỔ SUNG\]
-   **Trường:** \[BỔ SUNG\]

------------------------------------------------------------------------

*README được xây dựng dựa trên hai tệp mã nguồn `train.py` và
`realtime.py`. Các thông tin chưa có trong mã nguồn, như link dataset,
thông tin môn học và tác giả, được để dưới dạng chỗ trống để bổ sung
sau.*
