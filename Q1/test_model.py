import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("best_model.h5")

images = ["cat1.png", "cat2.png", "dog1.png", "dog2.png", "weird.png"]

for img_path in images:
    img = cv2.imread(img_path)

    if img is None:
        print(img_path, "not found")
        continue

    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.reshape(img, (1,128,128,3))

    pred = model.predict(img)

    result = "Dog" if pred[0][0] > 0.5 else "Cat"
    print(img_path, "->", result, "(", pred[0][0], ")")