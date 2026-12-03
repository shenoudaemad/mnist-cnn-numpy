"""A small CNN for MNIST built from the scratch layers."""
import numpy as np
from src.layers import Conv2D, MaxPool2D, ReLU, Flatten, Linear, SoftmaxCrossEntropy


class CNN:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.layers = [
            Conv2D(1, 16, 3, rng), ReLU(), MaxPool2D(),      # 28 -> 26 -> 13
            Conv2D(16, 32, 3, rng), ReLU(), MaxPool2D(),     # 13 -> 11 -> 5
            Flatten(),
            Linear(32 * 5 * 5, 128, rng), ReLU(),
            Linear(128, 10, rng),
        ]
        self.crit = SoftmaxCrossEntropy()
        self.vel = {}

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def step(self, x, y, lr, momentum=0.9):
        logits = self.forward(x)
        loss = self.crit.forward(logits, y)
        d = self.crit.backward()
        for l in reversed(self.layers):
            d = l.backward(d)
        i = 0
        for l in self.layers:
            if isinstance(l, (Conv2D, Linear)):
                for name in ("w", "b"):
                    g = getattr(l, "g" + name)
                    v = self.vel.get(i, 0.0)
                    v = momentum * v - lr * g
                    self.vel[i] = v
                    p = getattr(l, name)
                    setattr(l, name, p + v)
                    i += 1
        acc = (logits.argmax(axis=1) == y).mean()
        return loss, acc

    def predict(self, x):
        return self.forward(x).argmax(axis=1)

    def save(self, path):
        params = {}
        i = 0
        for l in self.layers:
            if isinstance(l, (Conv2D, Linear)):
                params[f"w{i}"] = l.w
                params[f"b{i}"] = l.b
                i += 1
        np.savez(path, **params)

    def load(self, path):
        d = np.load(path)
        i = 0
        for l in self.layers:
            if isinstance(l, (Conv2D, Linear)):
                l.w = d[f"w{i}"]
                l.b = d[f"b{i}"]
                i += 1
