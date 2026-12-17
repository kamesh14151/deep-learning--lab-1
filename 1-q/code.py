import numpy as np

def sigmoid(z):
    # Clip z to prevent overflow in exp(-z) for very negative numbers
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    # Subtract max along the last axis for numerical stability
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

# Verification
test_vec = np.array([1000.0, 1001.0])
print("Softmax([1000, 1001]):", softmax(test_vec)) # Output: [0.26894142, 0.73105858]
