"""Load trained weights and save a grid of sample predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_mnist
from src.model import CNN

_, _, x_test, y_test = load_mnist()
x_test = x_test[:2000][:, None]
net = CNN()
net.load("results/weights.npz")

rng = np.random.default_rng(7)
idx = rng.choice(len(x_test), 16, replace=False)
preds = net.predict(x_test[idx])

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for ax, i, p in zip(axes.flat, idx, preds):
    ax.imshow(x_test[i][0], cmap="gray")
    ok = p == y_test[i]
    ax.set_title(f"pred={p} true={y_test[i]}", color="green" if ok else "red", fontsize=9)
    ax.axis("off")
fig.suptitle("Sample predictions")
fig.tight_layout(); fig.savefig("results/predictions_grid.png", dpi=120)
print("saved results/predictions_grid.png")
