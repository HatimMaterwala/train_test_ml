import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

train_data = pd.read_csv("mnist_train.csv", header=None)
X_train = train_data.iloc[:, 1:].values
y_train = train_data.iloc[:, 0].values
test_data = pd.read_csv("mnist_test.csv", header=None)
X_test = test_data.iloc[:, 1:].values
y_test = test_data.iloc[:, 0].values

X_train = X_train / 255.0
X_test = X_test / 255.0

# MODEL 1: LOGISTIC REGRESSION
# -----------------------------
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, y_pred_lr)

print("Logistic Regression Accuracy:", lr_accuracy)

# MODEL 2: NEURAL NETWORK

nn_model = Sequential()

nn_model.add(Dense(128, activation='relu', input_shape=(784,)))
nn_model.add(Dense(64, activation='relu'))
nn_model.add(Dense(10, activation='softmax'))

nn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

nn_model.fit(X_train, y_train, epochs=5, batch_size=32)

loss, nn_accuracy = nn_model.evaluate(X_test, y_test)

print("Neural Network Accuracy:", nn_accuracy)

# sample predictions
for i in range(5):
    plt.imshow(X_test[i].reshape(28, 28), cmap='gray')
    pred = nn_model.predict(X_test[i].reshape(1, 784))
    predicted_label = np.argmax(pred)

    plt.title(f"Actual: {y_test[i]} | Predicted: {predicted_label}")
    plt.axis('off')
    plt.show()

# CONFUSION MATRIX (LR MODEL)
cm = confusion_matrix(y_test, y_pred_lr)

print("Confusion Matrix:")
print(cm)