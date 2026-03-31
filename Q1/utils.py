import cv2
import os
import numpy as np

IMG_SIZE = 128

def load_data(path):
    data = []
    labels = []
    
    for label in ["Cat", "Dog"]:
        folder = os.path.join(path, label)
        
        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
                
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img)
            labels.append(0 if label == "Cat" else 1)
    
    return np.array(data), np.array(labels)