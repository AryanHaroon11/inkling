"""Train on MNIST with random rotate/scale/shift augmentation, then export weights."""
import base64, json, time
import numpy as np
from nn import build, forward, loss_and_backward, params


def load(name, offset):
    return np.fromfile(f"data/{name}", np.uint8, offset=offset)


def augment(x, rng):
    """Random affine warp per image (bilinear), so hand-drawn input is handled better."""
    n = len(x)
    a = rng.uniform(-0.25, 0.25, n)
    s = rng.uniform(0.85, 1.18, n)
    tx, ty = rng.uniform(-2.5, 2.5, (2, n))
    yy, xx = np.mgrid[0:28, 0:28] - 13.5
    cos, sin = (np.cos(a) / s)[:, None, None], (np.sin(a) / s)[:, None, None]
    u = cos * xx + sin * yy + 13.5 - tx[:, None, None]
    v = -sin * xx + cos * yy + 13.5 - ty[:, None, None]
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    u, v = np.clip(u + 1, 0, 28.999), np.clip(v + 1, 0, 28.999)
    i, j = v.astype(int), u.astype(int)
    fy, fx = v - i, u - j
    k = np.arange(n)[:, None, None]
    out = (pad[k, i, j] * (1 - fy) * (1 - fx) + pad[k, i, j + 1] * (1 - fy) * fx
           + pad[k, i + 1, j] * fy * (1 - fx) + pad[k, i + 1, j + 1] * fy * fx)
    return out.astype(np.float32)


def predict(net, x):
    return np.concatenate([forward(net, x[i:i + 500, None]) for i in range(0, len(x), 500)])


def main(epochs=12, batch=64):
    X = load("train-images-idx3-ubyte", 16).reshape(-1, 28, 28).astype(np.float32) / 255
    Y = load("train-labels-idx1-ubyte", 8)
    T = load("t10k-images-idx3-ubyte", 16).reshape(-1, 28, 28).astype(np.float32) / 255
    TY = load("t10k-labels-idx1-ubyte", 8)
    rng = np.random.default_rng(0)
    net = build()
    opt = [[np.zeros_like(getattr(l, p)), np.zeros_like(getattr(l, p))] for l, p, _ in params(net)]
    steps, t = epochs * (len(X) // batch), 0
    history = []
    for ep in range(epochs):
        start, total = time.time(), 0
        order = rng.permutation(len(X))
        for b in range(len(X) // batch):
            ids = order[b * batch:(b + 1) * batch]
            total += loss_and_backward(net, augment(X[ids], rng)[:, None], Y[ids])
            t += 1
            lr = 0.002 * 0.5 * (1 + np.cos(np.pi * t / steps))  # cosine decay
            for (l, p, dp), (m, v) in zip(params(net), opt):  # Adam
                g = getattr(l, dp)
                m += 0.1 * (g - m)
                v += 0.001 * (g * g - v)
                w = getattr(l, p)
                w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        acc = float((predict(net, T).argmax(1) == TY).mean())
        history.append(round(acc, 4))
        print(f"epoch {ep+1} loss {total/(len(X)//batch):.4f} test {acc:.4f} {time.time()-start:.0f}s", flush=True)

    pred = predict(net, T).argmax(1)
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (TY, pred), 1)
    model = {
        "weights": [base64.b64encode(getattr(l, p).astype("<f4").tobytes()).decode() for l, p, _ in params(net)],
        "accuracy": float((pred == TY).mean()),
        "history": history,
        "confusion": confusion.tolist(),
        "params": int(sum(getattr(l, p).size for l, p, _ in params(net))),
    }
    json.dump(model, open("model.json", "w"))
    # fixtures so the JavaScript port can be checked against NumPy
    json.dump({"x": T[:50].reshape(50, -1).round(6).tolist(),
               "logits": forward(net, T[:50].reshape(50, -1).round(6).reshape(50, 1, 28, 28).astype(np.float32)).tolist()},
              open("tests/fixtures.json", "w"))


if __name__ == "__main__":
    main()
