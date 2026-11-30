import numpy as np
import sys
import os
import ast

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(z):
    t = np.tanh(z)
    return 1.0 - t * t

def relu(x):
    return np.maximum(0.0, x)

def relu_derivative(z):
    return (z > 0.0).astype(np.float64)

def softmax(z):
    z_max = np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z - z_max)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def activate(z, activation):
    if activation == 0:
        return sigmoid(z)
    elif activation == 1:
        return tanh(z)
    else:
        return relu(z)

def activation_derivative(z, activation):
    if activation == 0:
        return sigmoid_derivative(z)
    elif activation == 1:
        return tanh_derivative(z)
    else:
        return relu_derivative(z)

def to_one_hot(y, num_classes):
    if num_classes == 1:
        return y.reshape(-1, 1)
    y_one_hot = np.zeros((y.shape[0], num_classes), dtype=np.float64)
    y_one_hot[np.arange(y.shape[0]), y] = 1.0
    return y_one_hot

def read_params(param_path):
    with open(param_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    epochs = int(lines[0])
    batch_size = int(lines[1])
    architecture = ast.literal_eval(lines[2])
    lr_type = int(lines[3])
    learning_rate = float(lines[4])
    activation = int(lines[5])
    loss_function = int(lines[6])
    seed = int(lines[7])
    return (epochs, batch_size, architecture, lr_type, learning_rate, activation, loss_function, seed)

def initialize_weights(architecture, seed):
    np.random.seed(seed)
    weights = []
    for l in range(len(architecture) - 1):
        m = architecture[l]
        n = architecture[l + 1]
        W = np.float32(np.random.normal(0.0, 1.0, (m + 1, n)) * np.sqrt(2.0 / (m + 1 + n)))
        weights.append(W)
    return weights

def forward_pass(X, weights, activation, loss_function):
    activations = [X]
    pre_activations = []
    A = X
    for l in range(len(weights)):
        A_bias = np.concatenate((np.ones((A.shape[0], 1), dtype=np.float64), A), axis=1)
        Z = A_bias @ weights[l]
        pre_activations.append(Z)
        if l == len(weights) - 1:
            if loss_function == 0:
                A = sigmoid(Z)
            elif loss_function == 1:
                A = softmax(Z)
            elif loss_function == 2:
                A = activate(Z, activation)
        else:
            A = activate(Z, activation)
        activations.append(A)
    return (activations, pre_activations)

def backward_pass(X, y, weights, activations, pre_activations, activation, loss_function):
    batch_size = X.shape[0]
    number_of_layers = len(weights)
    grads = [None] * number_of_layers
    output = activations[-1]
    if loss_function == 0 or loss_function == 1:
        delta = output - y
    elif loss_function == 2:
        delta = (output - y) * activation_derivative(pre_activations[-1], activation)
    for l in range(number_of_layers - 1, -1, -1):
        previous_activation = activations[l]
        previous_bias = np.concatenate((np.ones((previous_activation.shape[0], 1), dtype=np.float64), previous_activation), axis=1)
        grads[l] = previous_bias.T @ delta / batch_size
        if l > 0:
            delta = delta @ weights[l][1:, :].T * activation_derivative(pre_activations[l - 1], activation)
    return grads

def train(X, y, weights, epochs, batch_size, learning_rate, lr_type, activation, loss_function, num_classes):
    N = X.shape[0]
    y_encoded = to_one_hot(y, num_classes)
    for epoch in range(1, epochs + 1):
        if lr_type == 0:
            eta = learning_rate
        else:
            eta = learning_rate / np.sqrt(epoch)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            X_batch = X[start:end]
            y_batch = y_encoded[start:end]
            activations, pre_activations = forward_pass(X_batch, weights, activation, loss_function)
            grads = backward_pass(X_batch, y_batch, weights, activations, pre_activations, activation, loss_function)
            for l in range(len(weights)):
                weights[l] -= eta * grads[l]
    return weights

def main():
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    param_path = sys.argv[3]
    epochs, batch_size, architecture, lr_type, learning_rate, activation, loss_function, seed = read_params(param_path)
    data = np.load(os.path.join(input_path, 'train.npz'))
    X_train = data['x']
    y_train = data['y']
    num_classes = architecture[-1]
    weights = initialize_weights(architecture, seed)
    weights = train(X_train, y_train, weights, epochs, batch_size, learning_rate, lr_type, activation, loss_function, num_classes)
    for l, W in enumerate(weights, start=1):
        np.save(os.path.join(output_path, f'w_{l}.npy'), W)
if __name__ == '__main__':
    main()