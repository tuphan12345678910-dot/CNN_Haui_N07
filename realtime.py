import os
import sys
from collections import deque
from math import dist

import cv2
import dlib
import numpy as np
from tensorflow.keras.models import load_model

# =====================
# LOAD MODEL
# =======
# ==============
try:
    model = load_model("best_model.keras")
    print("[INFO] Loaded best_model.keras")
except (OSError, IOError):
    model = load_model("best_model.h5")
    print("[INFO] Loaded best_model.h5 (legacy)")

detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# =====================
# CAU HINH (chinh o day)
# =====================
IMG_SIZE      = 64      # kich thuoc anh mat khi train
PROC_WIDTH    = 640     # chieu rong chuan khi xu ly (moi video duoc dua ve co nay)
THRESH        = 0.5     # CNN: prob > THRESH -> open. Mat nham ma van bao open -> tang len 0.6-0.7
EAR_THRESH    = 0.22    # EAR < nguong -> mat nham. Chinh 0.20-0.25 tuy nguoi/video
SLEEP_SECONDS = 0.5     # nham lien tuc bao nhieu giay thi canh bao
SMOOTH        = 5       # so frame lay trung binh de on dinh ket qua

counter = 0
pred_hist = deque(maxlen=SMOOTH)
ear_hist  = deque(maxlen=SMOOTH)


def resize_frame(frame):
    """Phong to/thu nho frame ve PROC_WIDTH, giu nguyen ti le."""
    h, w = frame.shape[:2]
    if w == PROC_WIDTH:
        return frame
    scale  = PROC_WIDTH / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (PROC_WIDTH, int(h * scale)), interpolation=interp)


def get_eye(img, lm, points):
    """Cat vung mat HINH VUONG quanh tam mat (tranh bi meo khi resize ve 64x64)."""
    coords = np.array([(lm.part(p).x, lm.part(p).y) for p in points])
    x, y, w, h = cv2.boundingRect(coords)

    cx, cy = x + w // 2, y + h // 2
    half   = int(max(w, h) * 0.75)

    img_h, img_w = img.shape[:2]
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(img_w, cx + half), min(img_h, cy + half)

    eye = img[y1:y2, x1:x2]
    return eye, (x1, y1, x2 - x1, y2 - y1)


def eye_aspect_ratio(lm, points):
    """EAR tu 6 diem landmark cua mat. Nho -> mat nham."""
    p = [(lm.part(i).x, lm.part(i).y) for i in points]
    horizontal = dist(p[0], p[3])
    if horizontal == 0:
        return 0.0
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * horizontal)


def preprocess_eye(eye):
    interp = cv2.INTER_AREA if min(eye.shape[:2]) > IMG_SIZE else cv2.INTER_LINEAR
    eye = cv2.resize(eye, (IMG_SIZE, IMG_SIZE), interpolation=interp)
    return eye.astype("float32") / 255.0


def predict_eyes(eyes):
    """Du doan 1 lan cho ca hai mat. Tra ve list prob(open) hoac None neu vung mat rong."""
    if any(e is None or e.size == 0 for e in eyes):
        return None
    batch = np.stack([preprocess_eye(e) for e in eyes]).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    preds = model.predict(batch, verbose=0).flatten()
    return [float(p) for p in preds]


# =====================
# CHON NGUON: WEBCAM HOAC VIDEO
#   python realtime.py                -> webcam
#   python realtime.py videos/a.mp4   -> video co san
# =====================
if len(sys.argv) > 1:
    SOURCE    = sys.argv[1]
    IS_WEBCAM = False
else:
    SOURCE    = 0
    IS_WEBCAM = True

cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print(f"[ERROR] Không thể mở nguồn: {SOURCE}")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or fps > 120:
    fps = 30

# So frame nham lien tuc de canh bao, tinh theo giay nen khong phu thuoc fps video
SLEEP_FRAMES = max(1, int(round(fps * SLEEP_SECONDS)))

writer   = None
out_path = None

if IS_WEBCAM:
    delay = 1
    print("[INFO] Đang chạy webcam. Nhấn 'q' để thoát.")
else:
    delay = int(1000 / fps)
    print(f"[INFO] Đang chạy video: {SOURCE}. Nhấn 'q' để thoát.")

    # Tao file luu ket qua: output/<ten_video>_result.mp4
    os.makedirs("output", exist_ok=True)
    name     = os.path.splitext(os.path.basename(SOURCE))[0]
    out_path = f"output/{name}_result.mp4"

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w      = PROC_WIDTH
    h      = int(orig_h * (PROC_WIDTH / orig_w))
    print(f"[INFO] Video gốc {orig_w}x{orig_h} -> xử lý ở {w}x{h}")

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"[INFO] Kết quả sẽ lưu tại: {out_path}")

print(f"[INFO] FPS={fps:.1f} | SLEEP_FRAMES={SLEEP_FRAMES} (~{SLEEP_SECONDS}s)")

# =====================
# VONG LAP CHINH
# =====================
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Không đọc được frame." if IS_WEBCAM else "[INFO] Hết video.")
            break

        frame = resize_frame(frame)          # dua moi kich thuoc ve co chuan

        if IS_WEBCAM:
            frame = cv2.flip(frame, 1)       # chi lat guong voi webcam

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        if len(faces) == 0:
            cv2.putText(frame, "Khong thay mat", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        else:
            # Chi xu ly khuon mat lon nhat (tranh dung chung counter cho nhieu mat)
            face      = max(faces, key=lambda f: f.width() * f.height())
            landmarks = predictor(gray, face)

            left_eye,  (lx, ly, lw, lh) = get_eye(gray, landmarks, range(36, 42))
            right_eye, (rx, ry, rw, rh) = get_eye(gray, landmarks, range(42, 48))

            preds = predict_eyes([left_eye, right_eye])

            if preds is not None:
                l_pred, r_pred = preds
                ear_l = eye_aspect_ratio(landmarks, range(36, 42))
                ear_r = eye_aspect_ratio(landmarks, range(42, 48))

                # Lam muot bang trung binh vai frame gan nhat
                pred_hist.append((l_pred + r_pred) / 2)
                ear_hist.append((ear_l + ear_r) / 2)
                avg_pred = sum(pred_hist) / len(pred_hist)
                avg_ear  = sum(ear_hist) / len(ear_hist)

                # Mat nham neu CNN bao closed HOAC EAR thap
                eyes_closed = (avg_pred < THRESH) or (avg_ear < EAR_THRESH)

                if eyes_closed:
                    counter += 1
                else:
                    counter = 0

                l_color = (0, 255, 0) if l_pred > THRESH else (0, 0, 255)
                r_color = (0, 255, 0) if r_pred > THRESH else (0, 0, 255)

                cv2.rectangle(frame, (lx, ly), (lx + lw, ly + lh), l_color, 2)
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), r_color, 2)

                cv2.putText(frame, f"L {l_pred:.2f}", (max(0, lx - 20), max(15, ly - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, l_color, 2)
                cv2.putText(frame, f"R {r_pred:.2f}", (rx, max(15, ry - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, r_color, 2)

                cv2.putText(frame, f"CNN:{avg_pred:.2f}  EAR:{avg_ear:.2f}",
                            (10, frame.shape[0] - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                if counter >= SLEEP_FRAMES:
                    cv2.putText(frame, "CANH BAO: NGU GAT!", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.rectangle(frame, (0, 0),
                                  (frame.shape[1] - 1, frame.shape[0] - 1),
                                  (0, 0, 255), 6)
                elif not eyes_closed:
                    cv2.putText(frame, "Binh thuong", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(frame, f"Counter: {counter}/{SLEEP_FRAMES}",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Ghi frame ra file (chi khi chay video)
        if writer is not None:
            writer.write(frame)

        cv2.imshow("Drowsiness Detection", frame)

        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    if writer is not None:
        writer.release()
        print(f"[INFO] Đã lưu kết quả: {out_path}")
    cv2.destroyAllWindows()
    print("[INFO] Đã đóng nguồn video/webcam.")
