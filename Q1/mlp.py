from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from utils import load_data

X_train, y_train = load_data("train")
X_test, y_test = load_data("test")

X_train = X_train.reshape(len(X_train), -1) / 255.0
X_test = X_test.reshape(len(X_test), -1) / 255.0

model = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=50)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MLP Accuracy:", accuracy_score(y_test, pred))