import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Load and split data
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Scratch Implementation
class CustomLogisticRegression:
    def __init__(self, lr=0.1, epochs=1000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        for _ in range(self.epochs):
            z = X @ self.w + self.b
            y_hat = sigmoid(z)
            dw = (1 / m) * (X.T @ (y_hat - y))
            db = (1 / m) * np.sum(y_hat - y)
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return (sigmoid(X @ self.w + self.b) >= 0.5).astype(int)

custom_lr = CustomLogisticRegression(lr=0.1, epochs=1000)
custom_lr.fit(X_train_s, y_train)
y_pred_custom = custom_lr.predict(X_test_s)

# Library Implementation (penalty=None for pure comparison)
lib_lr = LogisticRegression(penalty=None, max_iter=1000)
lib_lr.fit(X_train_s, y_train)
y_pred_lib = lib_lr.predict(X_test_s)

for name, preds in [("Scratch", y_pred_custom), ("Sklearn", y_pred_lib)]:
    print(f"{name:8s} -> Acc: {accuracy_score(y_test, preds):.4f}, "
          f"Recall: {recall_score(y_test, preds):.4f}, F1: {f1_score(y_test, preds):.4f}")
