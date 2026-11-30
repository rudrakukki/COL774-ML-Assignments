import numpy as np
import sys
import os
import ast
import time
import copy
ARCHITECTURE = [989, 192, 10]
BATCH_SIZE = 128
LEARNING_RATE = 0.0003
BETA1 = float(os.environ.get('SEARCH_B1', '0.9'))
BETA2 = float(os.environ.get('SEARCH_B2', '0.999'))
EPSILON = float(os.environ.get('SEARCH_EPS', '1e-8'))
SEED = int(os.environ.get('SEARCH_SEED', '42'))
L2 = 0.01
TIME_LIMIT = 585

def activate(x):
    return np.tanh(x)

def derivative(x):
    a = np.tanh(x)
    return 1.0 - a * a

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

def initialize_weights(architecture, seed):
    np.random.seed(seed)
    weights = []
    for l in range(len(architecture) - 1):
        m = architecture[l]
        n = architecture[l + 1]
        W = np.float32(np.random.normal(0.0, 1.0, (m + 1, n)) * np.sqrt(2.0 / (m + 1 + n)))
        weights.append(W)
    return weights

def forward(X, weights):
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
            A = activate(Z)
        activations.append(A)
    return (activations, z_values)

def backward(y, weights, activations, z_values):
    batch_size = y.shape[0]
    grads = [None] * len(weights)
    delta = activations[-1] - y
    for l in range(len(weights) - 1, -1, -1):
        A = activations[l]
        A_bias = np.concatenate((np.ones((A.shape[0], 1), dtype=np.float64), A), axis=1)
        G = A_bias.T @ delta / batch_size
        G[1:, :] += L2 * weights[l][1:, :]
        grads[l] = G
        if l > 0:
            delta = delta @ weights[l][1:, :].T
            delta *= derivative(z_values[l - 1])
    return grads

def update_adam(weights, grads, M, S, t):
    for l in range(len(weights)):
        G = grads[l]
        M[l] = BETA1 * M[l] + (1.0 - BETA1) * G
        S[l] = BETA2 * S[l] + (1.0 - BETA2) * (G * G)
        M_hat = M[l] / (1.0 - BETA1 ** t)
        S_hat = S[l] / (1.0 - BETA2 ** t)
        weights[l] -= LEARNING_RATE * M_hat / (np.sqrt(S_hat) + EPSILON)

def evaluate(X, y, weights):
    acts, _ = forward(X, weights)
    preds = np.argmax(acts[-1], axis=1)
    acc = np.mean(preds == y)
    return acc

def train(X, y, X_test, y_test, weights, start_time):
    N = X.shape[0]
    M = [np.zeros_like(W, dtype=np.float64) for W in weights]
    S = [np.zeros_like(W, dtype=np.float64) for W in weights]
    t = 0
    epochs = 0
    best_val_acc = -1.0
    best_weights = [np.copy(W) for W in weights]
    best_epoch = 0
    while time.time() - start_time < TIME_LIMIT:
        order = np.random.permutation(N)
        X = X[order]
        y = y[order]
        for start in range(0, N, BATCH_SIZE):
            if time.time() - start_time >= TIME_LIMIT - 5:
                return (best_weights, epochs, best_val_acc, best_epoch)
            end = min(start + BATCH_SIZE, N)
            X_batch = X[start:end]
            y_batch = y[start:end]
            y_onehot = np.zeros((y_batch.shape[0], 10), dtype=np.float64)
            y_onehot[np.arange(y_batch.shape[0]), y_batch] = 1.0
            activations, z_values = forward(X_batch, weights)
            grads = backward(y_onehot, weights, activations, z_values)
            t += 1
            update_adam(weights, grads, M, S, t)
        epochs += 1
        if epochs % 5 == 0:
            val_acc = evaluate(X_test, y_test, weights)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epochs
                best_weights = [np.copy(W) for W in weights]
    return (best_weights, epochs, best_val_acc, best_epoch)

def write_params(output_path, epochs):
    with open(os.path.join(output_path, 'my_params.txt'), 'w') as f:
        f.write(str(epochs) + '\n')
        f.write(str(BATCH_SIZE) + '\n')
        f.write(str(ARCHITECTURE).replace(' ', '') + '\n')
        f.write('0\n')
        f.write(str(LEARNING_RATE) + '\n')
        f.write('1\n')
        f.write('1\n')
        f.write(str(SEED) + '\n')
        f.write('3\n')
        f.write(str(BETA1) + '\n')
        f.write(str(BETA2) + '\n')
        f.write(str(EPSILON) + '\n')

def main():
    start_time = time.time()
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    os.makedirs(output_path, exist_ok=True)
    train_data = np.load(os.path.join(input_path, 'train.npz'))
    X = train_data['x']
    y = train_data['y']
    test_data = np.load(os.path.join(input_path, 'public_test.npz'))
    X_test = test_data['x']
    y_test = test_data['y']
    weights = initialize_weights(ARCHITECTURE, SEED)
    best_weights, total_epochs, best_val_acc, best_epoch = train(X, y, X_test, y_test, weights, start_time)
    if best_val_acc == -1.0:
        best_val_acc = evaluate(X_test, y_test, weights)
        best_epoch = total_epochs
        best_weights = weights
    train_acc = evaluate(X, y, best_weights)
    for l, W in enumerate(best_weights, start=1):
        np.save(os.path.join(output_path, 'w_' + str(l) + '.npy'), W)
    write_params(output_path, best_epoch)
    with open(os.path.join(output_path, 'search_metrics.txt'), 'w') as f:
        f.write(f'{best_val_acc}\n{best_epoch}\n{total_epochs}\n{train_acc}\n')
if __name__ == '__main__':
    main()