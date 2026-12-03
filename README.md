# MNIST CNN from Scratch (pure NumPy)

A convolutional neural network implemented entirely from scratch in NumPy — no
deep-learning frameworks. It trains on MNIST and reaches **97.7% test accuracy**
(4 epochs, 20k training images, ~46 seconds on CPU).

Every piece is hand-written: 2D convolution (via `im2col`/`col2im`), max pooling,
ReLU, fully-connected layers, softmax cross-entropy loss, backpropagation, and
SGD with momentum.

## Results

| Metric | Value |
|---|---|
| Final test accuracy | **97.70%** (2,000 images) |
| Train accuracy (epoch 4) | 98.14% |
| Final loss | 0.0600 |
| Training time | ~46 s (CPU, 4 epochs, batch 64) |

![training curves](results/training_curve.png)
![confusion matrix](results/confusion_matrix.png)
![sample predictions](results/predictions_grid.png)

Full numbers in [results/metrics.json](results/metrics.json).

## Architecture

```
Input 1x28x28
  Conv2D 1->16 (3x3) + ReLU + MaxPool2x2   -> 16x13x13
  Conv2D 16->32 (3x3) + ReLU + MaxPool2x2  -> 32x5x5
  Flatten -> Linear 800->128 + ReLU
  Linear 128->10
  Softmax cross-entropy
```

## Usage

```bash
pip install -r requirements.txt
python train.py     # downloads MNIST, trains, saves weights + plots to results/
python predict.py   # loads results/weights.npz, saves a sample-prediction grid
```

Environment knobs: `EPOCHS` (default 2), `TRAIN_SIZE` (default 20000),
`TEST_SIZE` (default 2000).

## Layout

- `src/layers.py` — im2col/col2im, Conv2D, MaxPool2D, ReLU, Flatten, Linear, SoftmaxCrossEntropy
- `src/model.py` — the CNN: forward, training step (SGD + momentum), save/load
- `src/data.py` — downloads the MNIST IDX files and parses them with NumPy
- `train.py`, `predict.py` — entry points

## License

MIT — see [LICENSE](LICENSE).
