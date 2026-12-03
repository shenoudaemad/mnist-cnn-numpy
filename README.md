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

## Run the app (ready to use)

Draw a digit with your mouse or finger and the from-scratch CNN predicts it live (works offline, trained weights are in the repo).

```bash
git clone https://github.com/shenoudaemad/mnist-cnn-numpy
cd mnist-cnn-numpy
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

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
