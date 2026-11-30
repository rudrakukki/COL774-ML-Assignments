import numpy as np
import sys
import os
import ast
import time
BATCH_SIZE = 512
LEARNING_RATE = 0.001
OPTIMIZER = int(os.environ.get('SEARCH_OPT', 3))
BETA1 = float(os.environ.get('SEARCH_B1', 0.9))
BETA2 = float(os.environ.get('SEARCH_B2', 0.999))
EPSILON = float(os.environ.get('SEARCH_EPS', 1e-08))
SEED = 42
TIME_LIMIT = 285

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def activate(x, activation):
    if activation == 0:
        return sigmoid(x)
    elif activation == 1:
        return np.tanh(x)
    else:
        return np.maximum(0.0, x)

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

def read_params(path):
    with open(path, 'r') as f:
        lines = [x.strip() for x in f if x.strip()]
    architecture = ast.literal_eval(lines[2])
    env_arch = os.environ.get('SEARCH_ARCH', None)
    if env_arch:
        architecture = ast.literal_eval(env_arch)
    activation = int(lines[5])
    loss = int(lines[6])
    return (architecture, activation, loss)

def initialize_weights(architecture, seed):
    np.random.seed(seed)
    weights = []
    for l in range(len(architecture) - 1):
        m = architecture[l]
        n = architecture[l + 1]
        W = np.float32(np.random.normal(0.0, 1.0, (m + 1, n)) * np.sqrt(2.0 / (m + 1 + n)))
        weights.append(W)
    return weights

def forward(X, weights, activation):
    activations = [X]
    z_values = []
    A = X
    for l in range(len(weights)):
        A_bias = np.concatenate((np.ones((A.shape[0], 1), dtype=np.float64), A), axis=1)
        Z = A_bias @ weights[l]
        z_values.append(Z)
        if l == len(weights) - 1:
            A = softmax(Z)
        else:
            A = activate(Z, activation)
        activations.append(A)
    return (activations, z_values)

def backward(y, weights, activations, z_values, activation):
    batch_size = y.shape[0]
    grads = [None] * len(weights)
    delta = activations[-1] - y
    for l in range(len(weights) - 1, -1, -1):
        A = activations[l]
        A_bias = np.concatenate((np.ones((A.shape[0], 1), dtype=np.float64), A), axis=1)
        grads[l] = A_bias.T @ delta / batch_size
        if l > 0:
            delta = delta @ weights[l][1:, :].T
            delta *= derivative(z_values[l - 1], activation)
    return grads

def update_momentum(weights, grads, V, beta1, eta):
    for l in range(len(weights)):
        G = grads[l]
        V[l] = beta1 * V[l] + eta * G
        weights[l] -= V[l]

def update_rmsprop(weights, grads, S, beta1, epsilon, eta):
    for l in range(len(weights)):
        G = grads[l]
        S[l] = beta1 * S[l] + (1.0 - beta1) * (G * G)
        weights[l] -= eta * G / np.sqrt(S[l] + epsilon)

def update_adam(weights, grads, M, S, beta1, beta2, epsilon, eta, t):
    for l in range(len(weights)):
        G = grads[l]
        M[l] = beta1 * M[l] + (1.0 - beta1) * G
        S[l] = beta2 * S[l] + (1.0 - beta2) * (G * G)
        M_hat = M[l] / (1.0 - beta1 ** t)
        S_hat = S[l] / (1.0 - beta2 ** t)
        weights[l] -= eta * M_hat / (np.sqrt(S_hat) + epsilon)

def train(X, y, weights, activation, start_time):
    N = X.shape[0]
    M = [np.zeros_like(W, dtype=np.float64) for W in weights]
    S = [np.zeros_like(W, dtype=np.float64) for W in weights]
    V = [np.zeros_like(W, dtype=np.float64) for W in weights]
    t = 0
    epochs_completed = 0
    while time.time() - start_time < TIME_LIMIT:
        order = np.random.permutation(N)
        X = X[order]
        y = y[order]
        for start in range(0, N, BATCH_SIZE):
            if time.time() - start_time >= TIME_LIMIT - 3:
                return (weights, epochs_completed)
            end = min(start + BATCH_SIZE, N)
            X_batch = X[start:end]
            y_batch = y[start:end]
            y_onehot = np.zeros((y_batch.shape[0], weights[-1].shape[1]), dtype=np.float64)
            y_onehot[np.arange(y_batch.shape[0]), y_batch] = 1.0
            activations, z_values = forward(X_batch, weights, activation)
            grads = backward(y_onehot, weights, activations, z_values, activation)
            t += 1
            if OPTIMIZER == 1:
                update_momentum(weights, grads, V, BETA1, LEARNING_RATE)
            elif OPTIMIZER == 2:
                update_rmsprop(weights, grads, S, BETA1, EPSILON, LEARNING_RATE)
            else:
                update_adam(weights, grads, M, S, BETA1, BETA2, EPSILON, LEARNING_RATE, t)
        epochs_completed += 1
    return (weights, epochs_completed)

def write_params(path, epochs, architecture, activation, seed):
    with open(path, 'w') as f:
        f.write(str(epochs) + '\n')
        f.write(str(BATCH_SIZE) + '\n')
        f.write(str(architecture).replace(' ', '') + '\n')
        f.write('0\n')
        f.write(str(LEARNING_RATE) + '\n')
        f.write(str(activation) + '\n')
        f.write('1\n')
        f.write(str(seed) + '\n')
        f.write(str(OPTIMIZER) + '\n')
        f.write(str(BETA1) + '\n')
        f.write(str(BETA2) + '\n')
        f.write(str(EPSILON) + '\n')

def main():
    start_time = time.time()
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    param_path = sys.argv[3]
    architecture, activation, loss = read_params(param_path)
    data = np.load(os.path.join(input_path, 'train.npz'))
    X = data['x']
    y = data['y']
    weights = initialize_weights(architecture, SEED)
    weights, epochs = train(X, y, weights, activation, start_time)
    for l, W in enumerate(weights, start=1):
        np.save(os.path.join(output_path, 'w_' + str(l) + '.npy'), W)
    write_params(os.path.join(output_path, 'my_params.txt'), epochs, architecture, activation, SEED)
if __name__ == '__main__':
    main()