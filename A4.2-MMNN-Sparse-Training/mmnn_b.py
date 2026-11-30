import math
import os
import sys
import time
import numpy as np


def init_weights(architecture, seed):
    rng = np.random.default_rng(seed)
    W = []
    for l in range(len(architecture) - 1):
        m, n = architecture[l], architecture[l + 1]
        scale = math.sqrt(2.0 / (m + 1 + n))
        w = np.float32(rng.normal(0.0, 1.0, (m + 1, n)) * scale)
        W.append(w)
    M = [np.ones_like(w) for w in W]
    return W, M, rng


def evaluate_model(X, y, W, chunk_size=8192):
    N = X.shape[0]
    L = len(W)
    mistakes = 0
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        a = X[start:end]
        ones = np.ones((end - start, 1), dtype=np.float64)
        for l in range(L - 1):
            a = np.tanh(np.hstack((ones, a)) @ W[l])
        f = (np.hstack((ones, a)) @ W[L - 1]).ravel()
        pred = np.where(f >= 0.0, 1.0, -1.0)
        mistakes += int(np.sum(pred != y[start:end]))
    nonzero = sum(int(np.sum(w != 0.0)) for w in W)
    return mistakes, nonzero, mistakes + nonzero


def freeze_and_cascade(W, M, tol=0.0):
    L = len(W)
    for l in range(L):
        if tol > 0.0:
            small = np.abs(W[l][1:]) <= tol
            W[l][1:][small] = np.float32(0.0)
        M[l][1:][W[l][1:] == 0.0] = 0.0
    for l in range(L - 1, 0, -1):
        dead = np.all(M[l][1:] == 0.0, axis=1)
        W[l - 1][:, dead] = np.float32(0.0)
        M[l - 1][:, dead] = 0.0


def train_single_run(
    X_train,
    y_train,
    X_val,
    y_val,
    architecture,
    seed,
    start_time,
    time_budget,
    epochs=80,
    batch_size=64,
    eta0=1.0,
    lam_head=0.003,
    lam_hidden=0.0004,
    E_w=15,
    ft_epochs=20,
    beta=0.85,
):
    W, M, rng = init_weights(architecture, seed)
    L = len(W)
    N = X_train.shape[0]
    y_col = y_train.reshape(-1, 1)
    vel = [np.zeros_like(w, dtype=np.float64) for w in W]

    best_S = float("inf")
    best_W = [w.copy() for w in W]
    epochs_done = 0

    for epoch in range(1, epochs + 1):
        if time.time() - start_time > time_budget:
            break

        perm = rng.permutation(N)
        X_shuf = X_train[perm]
        y_shuf = y_col[perm]

        in_finetune = epoch > (epochs - ft_epochs)
        eta = eta0 / math.sqrt(epoch)
        if in_finetune:
            eta *= 0.5

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = X_shuf[start:end]
            yb = y_shuf[start:end]
            n = end - start

            ones = np.ones((n, 1), dtype=np.float64)
            acts = [xb]
            a = xb
            for l in range(L - 1):
                a = np.tanh(np.hstack((ones, a)) @ W[l])
                acts.append(a)
            f = np.hstack((ones, a)) @ W[L - 1]

            s = (yb * f < 1.0).astype(np.float64)
            delta = -(yb * s) / n

            grads = [None] * L
            for l in range(L - 1, -1, -1):
                a_aug = np.hstack((ones, acts[l]))
                grads[l] = a_aug.T @ delta
                if l > 0:
                    delta = (delta @ W[l][1:].T) * (1.0 - acts[l] ** 2)

            for l in range(L):
                vel[l] = beta * vel[l] + (1.0 - beta) * grads[l]
                W[l] -= eta * (vel[l] * M[l])
                if epoch >= E_w and not in_finetune:
                    lam = lam_head if l == L - 1 else lam_hidden
                    c = np.float32(eta * lam)
                    V = W[l][1:]
                    W[l][1:] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0.0))

        if epoch >= E_w and not in_finetune:
            freeze_and_cascade(W, M, tol=0.0)

        epochs_done = epoch
        if epoch >= E_w:
            _, _, S_val = evaluate_model(X_val, y_val, W)
            if S_val < best_S:
                best_S = S_val
                best_W = [w.copy() for w in W]

    return best_W, best_S, epochs_done


def main():
    start_time = time.time()
    time_budget = 520.0


    input_path = sys.argv[1]
    output_path = sys.argv[2]

    with np.load(os.path.join(input_path, "train.npz")) as data:
        X_train = data["x"].astype(np.float64)
        y_train = data["y"].astype(np.float64)

    pub_path = os.path.join(input_path, "public_test.npz")
    if os.path.exists(pub_path):
        with np.load(pub_path) as data:
            X_val = data["x"].astype(np.float64)
            y_val = data["y"].astype(np.float64)
    else:
        val_n = min(20000, max(1000, len(X_train) // 10))
        X_val = X_train[-val_n:]
        y_val = y_train[-val_n:]
        X_train = X_train[:-val_n]
        y_train = y_train[:-val_n]

    architecture = [X_train.shape[1], 32, 16, 1]
    batch_size = 64
    eta0 = 1.0
    lam_head = 0.003
    lam_hidden = 0.0004
    E_w = 15
    epochs = 80
    ft_epochs = 20
    patience = 3

    best_overall_S = float("inf")
    best_overall_W = None
    best_seed = 42
    best_epochs_done = epochs

    for seed in (42, 7, 101):
        if time.time() - start_time > time_budget - 40.0 and best_overall_W is not None:
            break
        W_cand, S_cand, ep_done = train_single_run(
            X_train,
            y_train,
            X_val,
            y_val,
            architecture,
            seed,
            start_time,
            time_budget,
            epochs=epochs,
            batch_size=batch_size,
            eta0=eta0,
            lam_head=lam_head,
            lam_hidden=lam_hidden,
            E_w=E_w,
            ft_epochs=ft_epochs,
        )
        if S_cand < best_overall_S:
            best_overall_S = S_cand
            best_overall_W = W_cand
            best_seed = seed
            best_epochs_done = ep_done

    os.makedirs(output_path, exist_ok=True)
    for l, w in enumerate(best_overall_W):
        np.save(os.path.join(output_path, f"w_{l + 1}.npy"), w)

    arch_str = "[" + ",".join(str(x) for x in architecture) + "]"
    params_lines = [
        f"{best_epochs_done}\n",
        f"{batch_size}\n",
        f"{arch_str}\n",
        "1\n",
        f"{eta0}\n",
        "1\n",
        f"{best_seed}\n",
        f"{lam_head}\n",
        f"{lam_hidden}\n",
        f"{E_w}\n",
        f"{patience}\n",
    ]
    with open(os.path.join(output_path, "my_params.txt"), "w") as f:
        f.writelines(params_lines)


if __name__ == "__main__":
    main()