import numpy as np
import sys
import os
import ast

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0.0, x)

def activate(x, activation):
    if activation == 0:
        return sigmoid(x)
    elif activation == 1:
        return tanh(x)
    else:
        return relu(x)

def derivative(x, activation):
    if activation == 0:
        a = sigmoid(x)
        return a * (1.0 - a)
    elif activation == 1:
        a = np.tanh(x)
        return 1.0 - a * a
    else:
        return (x > 0.0).astype(np.float64)

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

def read_params(param_path):
    with open(param_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    epochs = int(lines[0])
    batch_size = int(lines[1])
    architecture = ast.literal_eval(lines[2])
    lr_type = int(lines[3])
    learning_rate = float(lines[4])
    activation = int(lines[5])
    loss = int(lines[6])
    seed = int(lines[7])
    optimizer = int(lines[8])
    beta1 = float(lines[9])
    beta2 = float(lines[10])
    epsilon = float(lines[11])
    return (epochs, batch_size, architecture, lr_type, learning_rate, activation, loss, seed, optimizer, beta1, beta2, epsilon)

def initialize_weights(architecture, seed):
    np.random.seed(seed)
    weights = []
    for l in range(len(architecture) - 1):
        m = architecture[l]
        n = architecture[l + 1]
        W = np.float32(np.random.normal(0.0, 1.0, (m + 1, n)) * np.sqrt(2.0 / (m + 1 + n)))
        weights.append(W)
    return weights

def forward(X, weights, activation, loss):
    activations = [X]
    z_values = []
    A = X
    for l in range(len(weights)):
        A_bias = np.concatenate((np.ones((A.shape[0], 1)), A), axis=1)
        Z = A_bias @ weights[l]
        z_values.append(Z)
        if l == len(weights) - 1:
            if loss == 1:
                A = softmax(Z)
            else:
                A = activate(Z, activation)
        else:
            A = activate(Z, activation)
        activations.append(A)
    return (activations, z_values)

def backward(X, y, weights, activations, z_values, activation, loss):
    batch_size = X.shape[0]
    grads = [None] * len(weights)
    output = activations[-1]
    if loss == 1:
        delta = output - y
    else:
        delta = (output - y) * derivative(z_values[-1], activation)
    for l in range(len(weights) - 1, -1, -1):
        previous_A = activations[l]
        previous_A_bias = np.concatenate((np.ones((previous_A.shape[0], 1)), previous_A), axis=1)
        grads[l] = previous_A_bias.T @ delta / batch_size
        if l > 0:
            delta = delta @ weights[l][1:, :].T
            delta *= derivative(z_values[l - 1], activation)
    return grads

def update_weights(weights, grads, optimizer, eta, beta1, beta2, epsilon, V, M, S, t):
    for l in range(len(weights)):
        G = grads[l]
        if optimizer == 0:
            weights[l] -= eta * G
        elif optimizer == 1:
            V[l] = beta1 * V[l] + eta * G
            weights[l] -= V[l]
        elif optimizer == 2:
            S[l] = beta1 * S[l] + (1.0 - beta1) * (G * G)
            weights[l] -= eta * G / np.sqrt(S[l] + epsilon)
        elif optimizer == 3:
            M[l] = beta1 * M[l] + (1.0 - beta1) * G
            S[l] = beta2 * S[l] + (1.0 - beta2) * (G * G)
            M_hat = M[l] / (1.0 - beta1 ** t)
            S_hat = S[l] / (1.0 - beta2 ** t)
            weights[l] -= eta * M_hat / (np.sqrt(S_hat) + epsilon)

def train(X, y, weights, epochs, batch_size, learning_rate, lr_type, activation, loss, optimizer, beta1, beta2, epsilon):
    N = X.shape[0]
    V = [np.zeros_like(W, dtype=np.float64) for W in weights]
    M = [np.zeros_like(W, dtype=np.float64) for W in weights]
    S = [np.zeros_like(W, dtype=np.float64) for W in weights]
    t = 0
    for epoch in range(1, epochs + 1):
        if lr_type == 0:
            eta = learning_rate
        else:
            eta = learning_rate / np.sqrt(epoch)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            X_batch = X[start:end]
            y_batch = y[start:end]
            y_onehot = np.zeros((y_batch.shape[0], weights[-1].shape[1]), dtype=np.float64)
            y_onehot[np.arange(y_batch.shape[0]), y_batch] = 1.0
            activations, z_values = forward(X_batch, weights, activation, loss)
            grads = backward(X_batch, y_onehot, weights, activations, z_values, activation, loss)
            if optimizer == 3:
                t += 1
            update_weights(weights, grads, optimizer, eta, beta1, beta2, epsilon, V, M, S, t)
    return weights

def main():
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    param_path = sys.argv[3]
    epochs, batch_size, architecture, lr_type, learning_rate, activation, loss, seed, optimizer, beta1, beta2, epsilon = read_params(param_path)
    data = np.load(os.path.join(input_path, 'train.npz'))
    X_train = data['x']
    y_train = data['y']
    weights = initialize_weights(architecture, seed)
    weights = train(X_train, y_train, weights, epochs, batch_size, learning_rate, lr_type, activation, loss, optimizer, beta1, beta2, epsilon)
    for l, W in enumerate(weights, start=1):
        np.save(os.path.join(output_path, 'w_' + str(l) + '.npy'), W)
if __name__ == '__main__':
    main()