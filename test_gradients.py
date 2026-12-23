"""Compare hand-written backprop against numerical gradients."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nn import build, loss_and_backward, params

rng = np.random.default_rng(1)
net = build(dtype=np.float64)
x, y = rng.random((3, 1, 28, 28)), np.array([1, 4, 7])
loss_and_backward(net, x, y)
grads = [getattr(l, d).copy() for l, _, d in params(net)]
worst = 0
for (l, p, _), g in zip(params(net), grads):
    w = getattr(l, p)
    for _ in range(5):
        i = tuple(rng.integers(s) for s in w.shape)
        old = w[i]
        w[i] = old + 1e-6; a = loss_and_backward(net, x, y)
        w[i] = old - 1e-6; b = loss_and_backward(net, x, y)
        w[i] = old
        num = (a - b) / 2e-6
        worst = max(worst, abs(num - g[i]) / max(1e-6, abs(num) + abs(g[i])))
print("worst relative error:", worst)
assert worst < 1e-4
