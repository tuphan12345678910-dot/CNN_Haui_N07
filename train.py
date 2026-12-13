import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE   = 64
BATCH_SIZE = 32
EPOCHS     = 5
PATIENCE   = 4

train_dir = "data/train"

# =====================
# DATA
# - Train: có augmentation (lật, độ sáng, xoay nhẹ, zoom) để model chịu được điều kiện thực tế
# - Validation: KHÔNG augmentation, để đánh giá đúng
# Cả hai dùng chung validation_split=0.2 nên chia tập giống nhau
# =====================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    rotation_range=10,
    zoom_range=0.1
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# =====================
# IN RA MAPPING NHÃN — QUAN TRỌNG!
# Cần là {'closed': 0, 'open': 1} để logic "pred > 0.5 -> open" trong realtime.py đúng
# =====================
print("[INFO] Class indices:", train_generator.class_indices)
if train_generator.class_indices != {'closed': 0, 'open': 1}:
    print("[WARNING] Mapping nhãn KHÁC {'closed': 0, 'open': 1}! Phải sửa logic trong realtime.py.")

# =====================
# CÂN BẰNG LỚP (nếu số ảnh closed và open lệch nhau)
# =====================
counts = np.bincount(train_generator.classes)
print(f"[INFO] Số ảnh train: closed={counts[0]}, open={counts[1]}")
total = counts.sum()
class_weight = {0: total / (2.0 * counts[0]), 1: total / (2.0 * counts[1])}
print("[INFO] Class weight:", class_weight)

# =====================
# MODEL
# 3 Block: Conv + BN + Pool
# =====================
model = Sequential()

model.add(Input(shape=(IMG_SIZE, IMG_SIZE, 1)))
# Block 1
model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
# Block 2
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
# Block 3
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
# Fully Connected
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))

# =====================
# COMPILE
# =====================
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# =====================
# CALLBACKS — cùng theo dõi val_loss
# =====================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=PATIENCE,
    restore_best_weights=True
)
checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# =====================
# SAVE FINAL MODEL
# =====================
model.save("final_model.keras")
print("[INFO] Training done. Model saved.")
print("[INFO] Class indices:", train_generator.class_indices)
print("[INFO] Dùng thông tin này để đặt logic đúng trong realtime.py")