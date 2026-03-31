from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from utils import load_data

X_train, y_train = load_data("train")
X_test, y_test = load_data("test")

X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Logistic Accuracy:", accuracy_score(y_test, pred))