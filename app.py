"""Gradio app: draw a digit and the from-scratch NumPy CNN predicts it."""
import numpy as np
import gradio as gr

from src.model import CNN

net = CNN()
net.load("results/weights.npz")


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def to_gray_ink(img):
    """Any Gradio image/sketch value -> float array, 0 = background, 1 = ink."""
    if img is None:
        return None
    if isinstance(img, dict):
        img = img.get("composite") if img.get("composite") is not None else img.get("background")
    if img is None:
        return None
    a = np.asarray(img).astype(np.float32)
    if a.ndim == 3:
        rgb = a[..., :3].mean(axis=2)
        if a.shape[2] == 4:  # composite over white
            al = a[..., 3] / 255.0
            rgb = rgb * al + 255.0 * (1 - al)
        a = rgb
    ink = 1.0 - a / 255.0
    return ink


def preprocess(ink):
    """Crop to the stroke, scale to 20x20, centre in 28x28 (MNIST style)."""
    ys, xs = np.where(ink > 0.2)
    if len(ys) == 0:
        return None
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    from PIL import Image
    small = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                       dtype=np.float32) / 255.0
    canvas = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - nh) // 2, (28 - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    # shift so the centre of mass sits at the middle, like MNIST
    yy, xx = np.mgrid[0:28, 0:28]
    m = canvas.sum() + 1e-9
    sy, sx = int(round(13.5 - (yy * canvas).sum() / m)), int(round(13.5 - (xx * canvas).sum() / m))
    return np.roll(np.roll(canvas, sy, axis=0), sx, axis=1)


def predict(img):
    ink = to_gray_ink(img)
    if ink is None:
        return {}, None
    x = preprocess(ink)
    if x is None:
        return {}, None
    p = _softmax(net.forward(x[None, None])[0])
    return {str(i): float(p[i]) for i in range(10)}, (x * 255).astype(np.uint8)


with gr.Blocks(title="MNIST CNN from scratch (NumPy)") as demo:
    gr.Markdown("# MNIST CNN from scratch (pure NumPy)\nDraw a digit (0-9) with a thick stroke, then press **Predict**. "
                "Every layer (conv, pooling, backprop) is hand-written; 97.7% test accuracy.")
    with gr.Row():
        with gr.Column():
            pad = gr.Sketchpad(label="Draw here", image_mode="RGBA", type="numpy",
                               canvas_size=(280, 280), brush=gr.Brush(default_size=14, colors=["#000000"],
                                                                      color_mode="fixed"))
            btn = gr.Button("Predict", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=5, label="Prediction")
            seen = gr.Image(label="What the network sees (28x28)", image_mode="L", height=160)
    btn.click(predict, pad, [label, seen])
    pad.change(predict, pad, [label, seen])

if __name__ == "__main__":
    demo.launch()
