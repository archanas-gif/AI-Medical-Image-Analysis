import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

IMG_SIZE = 224

model = load_model("models/model.h5")

test_dir = "data/test"

for img_name in os.listdir(test_dir):
    img_path = os.path.join(test_dir, img_name)

    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        print(f"{img_name} → Normal")
    else:
        print(f"{img_name} → Pneumonia")