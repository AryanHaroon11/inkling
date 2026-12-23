"""A small convolutional network written from scratch with NumPy.

conv(8,5x5) -> ReLU -> pool -> conv(16,5x5) -> ReLU -> pool -> dense(64) -> ReLU -> dense(10)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv:
    def __init__(self, cin, cout, k, rng, dtype=np.float32):
        self.W = (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2 / (cin * k * k))).astype(dtype)
        self.b = np.zeros(cout, dtype)
        self.k = k

    def forward(self, x):
        self.shape = x.shape
        n, c, h, w = x.shape
        k = self.k
        win = sliding_window_view(x, (k, k), axis=(2, 3))  # n,c,oh,ow,k,k
        oh, ow = h - k + 1, w - k + 1
        self.cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, c * k * k)
        out = self.cols @ self.W.reshape(len(self.b), -1).T + self.b
        return out.reshape(n, oh, ow, -1).transpose(0, 3, 1, 2)

    def backward(self, g):
        n, c, h, w = self.shape
        k = self.k
        oh, ow = g.shape[2:]
        flat = g.transpose(0, 2, 3, 1).reshape(n * oh * ow, -1)
        self.dW = (flat.T @ self.cols).reshape(self.W.shape)
        self.db = flat.sum(0)
        dcols = (flat @ self.W.reshape(len(self.b), -1)).reshape(n, oh, ow, c, k, k)
        dx = np.zeros(self.shape, g.dtype)
        for i in range(k):
            for j in range(k):
                dx[:, :, i:i + oh, j:j + ow] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dx


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class Pool:
    """2x2 max pooling."""

    def forward(self, x):
        n, c, h, w = x.shape
        self.shape = x.shape
        blocks = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.idx = blocks.argmax(-1)[..., None]
        return np.take_along_axis(blocks, self.idx, -1)[..., 0]

    def backward(self, g):
        n, c, h, w = self.shape
        blocks = np.zeros((n, c, h // 2, w // 2, 4), g.dtype)
        np.put_along_axis(blocks, self.idx, g[..., None], -1)
        return blocks.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(self.shape)


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, g):
        return g.reshape(self.shape)


class Dense:
    def __init__(self, nin, nout, rng, dtype=np.float32):
        self.W = (rng.standard_normal((nin, nout)) * np.sqrt(2 / nin)).astype(dtype)
        self.b = np.zeros(nout, dtype)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(0)
        return g @ self.W.T


def build(seed=0, dtype=np.float32):
    r = np.random.default_rng(seed)
    return [Conv(1, 8, 5, r, dtype), ReLU(), Pool(),
            Conv(8, 16, 5, r, dtype), ReLU(), Pool(), Flatten(),
            Dense(256, 64, r, dtype), ReLU(), Dense(64, 10, r, dtype)]


def forward(net, x):
    for layer in net:
        x = layer.forward(x)
    return x


def loss_and_backward(net, x, y):
    """Softmax cross-entropy. Fills in every layer's gradients."""
    z = forward(net, x)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    g = p.copy()
    g[np.arange(len(y)), y] -= 1
    g /= len(y)
    for layer in reversed(net):
        g = layer.backward(g)
    return loss


def params(net):
    for layer in net:
        if hasattr(layer, "W"):
            yield layer, "W", "dW"
            yield layer, "b", "db"
