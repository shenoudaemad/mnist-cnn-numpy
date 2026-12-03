"""Neural network layers implemented from scratch in NumPy."""
import numpy as np


def im2col(x, kh, kw):
    """(N,C,H,W) -> (N*out_h*out_w, C*kh*kw), stride=1, no padding."""
    N, C, H, W = x.shape
    out_h, out_w = H - kh + 1, W - kw + 1
    cols = np.empty((N, C, kh, kw, out_h, out_w), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x[:, :, i:i + out_h, j:j + out_w]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)


def col2im(cols, x_shape, kh, kw):
    """Inverse of im2col: accumulate gradients back into image layout."""
    N, C, H, W = x_shape
    out_h, out_w = H - kh + 1, W - kw + 1
    cols = cols.reshape(N, out_h, out_w, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    dx = np.zeros(x_shape, dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i + out_h, j:j + out_w] += cols[:, :, i, j]
    return dx


class Conv2D:
    def __init__(self, in_ch, out_ch, k, rng):
        self.w = rng.standard_normal((out_ch, in_ch, k, k)) * np.sqrt(2.0 / (in_ch * k * k))
        self.b = np.zeros(out_ch)
        self.gw = np.zeros_like(self.w)
        self.gb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        N, C, H, W = x.shape
        F, _, kh, kw = self.w.shape
        cols = im2col(x, kh, kw)
        self.cols = cols
        out = cols @ self.w.reshape(F, -1).T + self.b
        out_h, out_w = H - kh + 1, W - kw + 1
        return out.reshape(N, out_h, out_w, F).transpose(0, 3, 1, 2)

    def backward(self, dout):
        N, F, out_h, out_w = dout.shape
        d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
        self.gw = (d.T @ self.cols).reshape(self.w.shape)
        self.gb = d.sum(axis=0)
        dcols = d @ self.w.reshape(F, -1)
        return col2im(dcols, self.x.shape, *self.w.shape[2:])


class MaxPool2D:
    def __init__(self, size=2):
        self.size = size

    def forward(self, x):
        self.orig_shape = x.shape
        N, C, H, W = x.shape
        s = self.size
        H, W = H - H % s, W - W % s  # crop odd borders so pooling tiles exactly
        x = x[:, :, :H, :W]
        self.x_shape = x.shape
        r = x.reshape(N, C, H // s, s, W // s, s)
        self.out_shape = (N, C, H // s, W // s)
        m = r.max(axis=(3, 5))
        self.mask = (r == m[:, :, :, None, :, None])
        return m

    def backward(self, dout):
        N, C, H, W = self.x_shape
        s = self.size
        count = self.mask.sum(axis=(3, 5), keepdims=True)
        d = (self.mask / count) * dout[:, :, :, None, :, None]
        dx = np.zeros(self.orig_shape, dtype=d.dtype)
        dx[:, :, :H, :W] = d.reshape(N, C, H, W)
        return dx


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Linear:
    def __init__(self, n_in, n_out, rng):
        self.w = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        self.b = np.zeros(n_out)
        self.gw = np.zeros_like(self.w)
        self.gb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, dout):
        self.gw = self.x.T @ dout
        self.gb = dout.sum(axis=0)
        return dout @ self.w.T


class SoftmaxCrossEntropy:
    def forward(self, logits, y):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        self.p = e / e.sum(axis=1, keepdims=True)
        self.y = y
        n = len(y)
        return -np.log(self.p[np.arange(n), y] + 1e-12).mean()

    def backward(self):
        d = self.p.copy()
        d[np.arange(len(self.y)), self.y] -= 1
        return d / len(self.y)
