import ast
import math
import os
import sys
import numpy as np


def load_params(param_path):
    with open(param_path, "r") as f:
        lines = [line.strip() for line in f if line.strip() != ""]

    epochs = int(lines[0])
    batch_size = int(lines[1])
    architecture = ast.literal_eval(lines[2])
    lr_type = int(lines[3])
    eta_0 = float(lines[4])
    activation = int(lines[5])
    seed = int(lines[6])
    lam_head = float(lines[7])
    lam_hidden = float(lines[8])
    E_w = int(lines[9])
    P = int(lines[10])

    return {
        "epochs": epochs,
        "batch_size": batch_size,
        "architecture": architecture,
        "lr_type": lr_type,
        "eta_0": eta_0,
        "activation": activation,
        "seed": seed,
        "lam_head": lam_head,
        "lam_hidden": lam_hidden,
        "E_w": E_w,
        "P": P,
    }


def init_weights(architecture, seed):
    np.random.seed(seed)
    W = []
    for l in range(len(architecture) - 1):
        m, n = architecture[l], architecture[l + 1]
        scale = np.sqrt(2.0 / (m + 1 + n))
        w = np.float32(np.random.normal(0.0, 1.0, (m + 1, n)) * scale)
        W.append(w)
    M = [np.ones_like(w) for w in W]
    return W, M


def forward_scores(X, W, chunk_size=8192):
    N = X.shape[0]
    L = len(W)
    scores = np.empty((N, 1), dtype=np.float64)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        a = X[start:end]
        ones = np.ones((end - start, 1), dtype=np.float64)
        for l in range(L - 1):
            z = np.hstack((ones, a)) @ W[l]
            a = np.tanh(z)
        scores[start:end] = np.hstack((ones, a)) @ W[L - 1]

    return scores


def train_mmnn(X_train, y_train, cfg):
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    architecture = cfg["architecture"]
    lr_type = cfg["lr_type"]
    eta_0 = cfg["eta_0"]
    seed = cfg["seed"]
    lam_head = cfg["lam_head"]
    lam_hidden = cfg["lam_hidden"]
    E_w = cfg["E_w"]
    P = cfg["P"]

    W, M = init_weights(architecture, seed)
    L = len(W)
    N = X_train.shape[0]
    y_col = y_train.reshape(-1, 1)
    W_tot = sum(w.size for w in W)

    e0 = None
    touched_mask = np.zeros(N, dtype=bool)
    touched_history = []
    frozen_history = []
    trace_lines = []

    for epoch in range(1, epochs + 1):
        eta = eta_0 if lr_type == 0 else eta_0 / math.sqrt(epoch)

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = X_train[start:end]
            yb = y_col[start:end]
            n = end - start

            ones = np.ones((n, 1), dtype=np.float64)
            activations = [xb]
            a = xb
            for l in range(L - 1):
                z = np.hstack((ones, a)) @ W[l]
                a = np.tanh(z)
                activations.append(a)
            f = np.hstack((ones, a)) @ W[L - 1]

            s = (yb * f < 1.0).astype(np.float64)
            delta = -(yb * s) / n

            grads = [None] * L
            for l in range(L - 1, -1, -1):
                a_aug = np.hstack((ones, activations[l]))
                grads[l] = a_aug.T @ delta
                if l > 0:
                    delta = (delta @ W[l][1:].T) * (1.0 - activations[l] ** 2)

            for l in range(L):
                W[l] -= eta * (grads[l] * M[l])
                if epoch >= E_w:
                    lam = lam_head if l == L - 1 else lam_hidden
                    c = np.float32(eta * lam)
                    V = W[l][1:]
                    W[l][1:] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))

        if epoch >= E_w:
            for l in range(L):
                M[l][1:][W[l][1:] == 0] = 0
            for l in range(L - 1, 0, -1):
                dead = np.all(M[l][1:] == 0, axis=1)
                W[l - 1][:, dead] = 0
                M[l - 1][:, dead] = 0

        scores = forward_scores(X_train, W)
        sv_mask = (y_col * scores < 1.0).ravel()
        num_sv = int(np.sum(sv_mask))

        if e0 is None and epoch >= E_w and 10 * num_sv < N:
            e0 = epoch

        if e0 is not None:
            touched_mask |= sv_mask
            num_touched = int(np.sum(touched_mask))
        else:
            num_touched = 0

        num_frozen = sum(int(np.sum(m == 0)) for m in M)
        touched_history.append(num_touched)
        frozen_history.append(num_frozen)

        stop = 0
        if e0 is not None and epoch >= e0 + P:
            idx_prev = epoch - 1 - P
            d_touched = num_touched - touched_history[idx_prev]
            d_frozen = num_frozen - frozen_history[idx_prev]
            if 200 * d_touched < N and 200 * d_frozen < W_tot:
                stop = 1

        trace_lines.append(f"{epoch} {num_sv} {num_touched} {num_frozen} {stop}\n")

    return W, trace_lines


def main():
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    param_path = sys.argv[3]

    cfg = load_params(param_path)

    with np.load(os.path.join(input_path, "train.npz")) as data:
        X_train = data["x"].astype(np.float64)
        y_train = data["y"].astype(np.float64)

    W, trace_lines = train_mmnn(X_train, y_train, cfg)

    os.makedirs(output_path, exist_ok=True)
    for l, w in enumerate(W):
        np.save(os.path.join(output_path, f"w_{l + 1}.npy"), w)

    with open(os.path.join(output_path, "trace.txt"), "w") as f:
        f.writelines(trace_lines)


if __name__ == "__main__":
    main()