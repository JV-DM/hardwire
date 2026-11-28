"""Train small digit classifiers (sklearn 8x8 digits) and save them as .npz weights."""
import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def train_mlp(sizes, X, y, epochs=300, lr=0.05, l1=0.0, seed=0):
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0, np.sqrt(2 / a), (b, a)) for a, b in zip(sizes, sizes[1:])]
    bs = [np.zeros(b) for b in sizes[1:]]
    Y = np.eye(sizes[-1])[y]
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), 64):
            bi = idx[s:s + 64]
            a = [X[bi]]
            for i, (W, b) in enumerate(zip(Ws, bs)):
                z = a[-1] @ W.T + b
                a.append(np.maximum(z, 0) if i < len(Ws) - 1 else z)
            p = np.exp(a[-1] - a[-1].max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            g = (p - Y[bi]) / len(bi)
            for i in reversed(range(len(Ws))):
                gW = g.T @ a[i] + l1 * np.sign(Ws[i]); gb = g.sum(0)
                if i > 0:
                    g = (g @ Ws[i]) * (a[i] > 0)
                Ws[i] -= lr * gW; bs[i] -= lr * gb
    return Ws, bs

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    d = load_digits()
    X = d.data / 16.0; y = d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    np.save(f"{out}/digits_x_test.npy", Xte); np.save(f"{out}/digits_y_test.npy", yte)
    np.save(f"{out}/digits_x_calib.npy", Xtr[:300]); np.save(f"{out}/digits_x_train.npy", Xtr); np.save(f"{out}/digits_y_train.npy", ytr)
    for name, sizes in [("mlp_64_16_10", [64, 16, 10]), ("mlp_64_32_16_10", [64, 32, 16, 10])]:
        Ws, bs = train_mlp(sizes, Xtr, ytr, l1=1e-4)
        acc = np.mean(np.argmax(np.maximum(Xte @ Ws[0].T + bs[0], 0) @ Ws[1].T + bs[1], 1) == yte) if len(Ws) == 2 else None
        np.savez(f"{out}/{name}.npz", **{f"W{i}": W for i, W in enumerate(Ws)}, **{f"b{i}": b for i, b in enumerate(bs)})
        print(name, "saved", "acc" if acc is not None else "", acc if acc is not None else "")
    # tiny model for a 1-2 tile chip: 4x4 downsampled digits, classes 0-3
    m = y < 4
    X4 = d.images[m].reshape(-1, 4, 2, 4, 2).mean((2, 4)).reshape(-1, 16) / 16.0
    y4 = y[m]
    a, b, c, e = train_test_split(X4, y4, test_size=0.3, random_state=0)
    Ws, bs = train_mlp([16, 8, 4], a, c, epochs=600, l1=3e-4)
    np.savez(f"{out}/tiny_16_8_4.npz", W0=Ws[0], b0=bs[0], W1=Ws[1], b1=bs[1])
    np.save(f"{out}/tiny_x_test.npy", b); np.save(f"{out}/tiny_y_test.npy", e); np.save(f"{out}/tiny_x_calib.npy", a); np.save(f"{out}/tiny_y_train.npy", c)
    print("tiny saved")
