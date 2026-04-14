import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# ==============================
# 📁 LOAD DATA
# ==============================

def load_data(data_dir, img_size=224):
    data = []
    labels = []

    categories = ["normal", "disease"]  # 0 = Normal, 1 = Pneumonia

    for category in categories:
        path = os.path.join(data_dir, category)
        label = categories.index(category)

        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)
                img = cv2.resize(img, (img_size, img_size))

                data.append(img)
                labels.append(label)
            except:
                pass

    data = np.array(data) / 255.0
    labels = np.array(labels)

    return data, labels


# ==============================
# 🚀 MAIN TRAINING
# ==============================

data_dir = "data/train"

X, y = load_data(data_dir)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 🧠 MODEL (CNN)
# ==============================

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==============================
# 🏋️ TRAIN MODEL
# ==============================

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5
)

# ==============================
# 📊 PLOT ACCURACY & LOSS
# ==============================

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(10,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.legend()

plt.savefig("outputs/training_results.png")
plt.show()

# ==============================
# 📊 CONFUSION MATRIX
# ==============================

y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred_classes)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Normal','Pneumonia'],
    yticklabels=['Normal','Pneumonia']
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# ==============================
# 💾 SAVE MODEL
# ==============================

os.makedirs("models", exist_ok=True)
model.save("models/my_model.keras")

print("✅ Model trained and saved!")