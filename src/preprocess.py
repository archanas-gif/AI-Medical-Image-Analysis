import cv2
import os
import numpy as np

IMG_SIZE = 224

def load_data(data_dir):
    data = []
    labels = []

    for category in os.listdir(data_dir):
        path = os.path.join(data_dir, category)
        class_num = os.listdir(data_dir).index(category)

        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                image = cv2.imread(img_path)
                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                data.append(image)
                labels.append(class_num)
            except:
                pass

    data = np.array(data) / 255.0
    labels = np.array(labels)

    return data, labels