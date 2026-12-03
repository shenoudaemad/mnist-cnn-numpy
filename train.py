"""Train the scratch CNN on MNIST and save metrics + plots to results/."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_mnist
from src.model import CNN

EPOCHS = int(os.environ.get("EPOCHS", 2))
TRAIN_SIZE = int(os.environ.get("TRAIN_SIZE", 20000))
TEST_SIZE = int(os.environ.get("TEST_SIZE", 2000))
BATCH = 64
LR = 0.01

rng = np.random.default_rng(0)
x_train, y_train, x_test, y_test = load_mnist()
idx = rng.permutation(len(x_train))[:TRAIN_SIZE]
x_train, y_train = x_train[idx][:, None], y_train[idx]
x_test, y_test = x_test[:TEST_SIZE][:, None], y_test[:TEST_SIZE]

net = CNN()
history = {"loss": [], "train_acc": [], "test_acc": []}
t0 = time.time()
for epoch in range(EPOCHS):
    perm = rng.permutation(len(x_train))
    losses, accs = [], []
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        loss, acc = net.step(x_train[b], y_train[b], LR)
        losses.append(loss)
        accs.append(acc)
    test_acc = (net.predict(x_test) == y_test).mean()
    history["loss"].append(float(np.mean(losses)))
    history["train_acc"].append(float(np.mean(accs)))
    history["test_acc"].append(float(test_acc))
    print(f"epoch {epoch + 1}/{EPOCHS}  loss={np.mean(losses):.4f}  "
          f"train_acc={np.mean(accs):.4f}  test_acc={test_acc:.4f}  ({time.time() - t0:.0f}s)")

final_acc = float((net.predict(x_test) == y_test).mean())
net.save("results/weights.npz")

preds = net.predict(x_test)
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(y_test, preds):
    cm[t, p] += 1

os.makedirs("results", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history["loss"], marker="o")
axes[0].set_title("Training loss"); axes[0].set_xlabel("epoch"); axes[0].grid(True)
axes[1].plot(history["train_acc"], marker="o", label="train")
axes[1].plot(history["test_acc"], marker="s", label="test")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(True)
fig.tight_layout(); fig.savefig("results/training_curve.png", dpi=120)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix (acc={final_acc:.4f})")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im); fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=120)

with open("results/metrics.json", "w") as f:
    json.dump({"epochs": EPOCHS, "train_size": TRAIN_SIZE, "test_size": TEST_SIZE,
               "batch_size": BATCH, "lr": LR, "final_test_accuracy": final_acc,
               "history": history, "train_seconds": round(time.time() - t0, 1)}, f, indent=2)
print(f"FINAL test accuracy: {final_acc:.4f}")
