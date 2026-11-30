"""
qualitative_gallery.py
======================================================================
Large-scale qualitative results: one panel per validation image, for N
images drawn from N different classes (default 60, one per class, fixed
seed). Each panel shows all three models (baseline, noise-augmented,
adversarially trained) under every test condition used in the report:

    Clean            (Grad-CAM)
    Clean            (Score-CAM)
    Gaussian noise   sigma = 0.10
    FGSM             eps = 8/255, white-box against each model
    PGD              eps = 8/255, 7 x 2/255, white-box against each model
    PGD + denoise    Gaussian blur (sigma = 1.0) applied after the attack

For every model the left cell is the input that model actually received
(for FGSM/PGD the perturbation itself is shown, amplified 10x, because the
attacked image looks identical to the clean one) and the right cell is the
explanation heatmap for the model's predicted class, titled with the
prediction and its confidence (green = correct, red = wrong).

Outputs (in results/qualitative_examples/):
    per_image/NN_<class>.png   one panel per image
    overview.png               correct / wrong matrix for all images
    predictions.csv            every prediction behind the panels
    README.md                  how to read the panels + summary counts

Usage:  python qualitative_gallery.py [--n 60] [--seed 42]
Requires the trained weights in models/ (see adversarial_robustness_pipeline.py).
======================================================================
"""
import argparse
import csv
import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

DATA_DIR = "./tiny-imagenet-200"
OUT_DIR = "results/qualitative_examples"
IMG_SIZE = 224
NUM_CLASSES = 200
EPS = 8 / 255.0
PGD_STEP_SIZE = 2 / 255.0
PGD_STEPS = 7
GAUSS_SIGMA = 0.10
DENOISE_SIGMA = 1.0
SCORECAM_TOP_K = 256
DELTA_GAIN = 10.0

MODELS = [("baseline", "Baseline"),
          ("noise_augmented", "Noise-augmented"),
          ("adversarial", "Adversarial (v3)")]
CONDITIONS = [("clean", "Clean\nGrad-CAM"),
              ("clean_score", "Clean\nScore-CAM"),
              ("gaussian", f"Gaussian\nσ={GAUSS_SIGMA:.2f}"),
              ("fgsm", "FGSM\nε=8/255"),
              ("pgd", "PGD\nε=8/255, 7 steps"),
              ("pgd_denoise", "PGD +\nGaussian denoise")]
GREEN, RED = "#15803d", "#b91c1c"


# ---------------------------------------------------------------- models
def build_model(fine_tune_at=140, dropout=0.5):
    """Same graph as the project (ImageNet preprocessing baked in, [0,1] input)."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(255.0)(inputs)
    x = tf.keras.applications.resnet50.preprocess_input(x)
    base = ResNet50(weights=None, include_top=False, input_tensor=x)
    base.trainable = True
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inputs, outputs)


def load(name):
    m = build_model()
    m.load_weights(f"models/resnet50_{name}.weights.h5")
    return m


def last_conv_name(model):
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("no 4D layer found")


# ---------------------------------------------------------------- attacks
@tf.function
def fgsm_attack(model, images, labels):
    with tf.GradientTape() as tape:
        tape.watch(images)
        loss = tf.keras.losses.categorical_crossentropy(labels, model(images, training=False))
    adv = images + EPS * tf.sign(tape.gradient(loss, images))
    return tf.clip_by_value(adv, 0.0, 1.0)


@tf.function
def pgd_attack(model, images, labels):
    adv = tf.clip_by_value(images + tf.random.uniform(tf.shape(images), -EPS, EPS), 0.0, 1.0)
    for _ in range(PGD_STEPS):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            loss = tf.keras.losses.categorical_crossentropy(labels, model(adv, training=False))
        adv = adv + PGD_STEP_SIZE * tf.sign(tape.gradient(loss, adv))
        adv = tf.clip_by_value(adv, images - EPS, images + EPS)
        adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv


def denoise(images):
    out = np.empty_like(images)
    for i in range(len(images)):
        for c in range(3):
            out[i, ..., c] = gaussian_filter(images[i, ..., c], sigma=DENOISE_SIGMA)
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------- explainers
class Explainer:
    def __init__(self, model):
        self.model = model
        lc = last_conv_name(model)
        self.grad_model = models.Model(model.inputs, [model.get_layer(lc).output, model.output])
        self.conv_model = models.Model(model.inputs, model.get_layer(lc).output)

    def gradcam(self, image, cls):
        with tf.GradientTape() as tape:
            conv, preds = self.grad_model(tf.convert_to_tensor(image[None]), training=False)
            score = preds[:, cls]
        grads = tape.gradient(score, conv)
        cam = tf.reduce_sum(conv[0] * tf.reduce_mean(grads, axis=(0, 1, 2)), -1)
        cam = tf.maximum(cam, 0)
        return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()

    def scorecam(self, image, cls, batch=64):
        acts = self.conv_model(tf.convert_to_tensor(image[None]), training=False).numpy()[0]
        up = tf.image.resize(acts[None], (IMG_SIZE, IMG_SIZE)).numpy()[0]
        chans = np.argsort(up.reshape(-1, up.shape[-1]).max(0))[-SCORECAM_TOP_K:]
        maps = []
        for c in chans:
            m = up[..., c]
            r = m.max() - m.min()
            if r > 1e-8:
                maps.append((m - m.min()) / r)
        if not maps:
            return np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
        maps = np.asarray(maps, np.float32)
        scores = []
        for i in range(0, len(maps), batch):
            masked = image[None] * maps[i:i + batch, ..., None]
            scores.append(self.model(tf.convert_to_tensor(masked), training=False).numpy()[:, cls])
        w = tf.nn.softmax(np.concatenate(scores)).numpy()
        cam = np.maximum(np.tensordot(w, maps, axes=(0, 0)), 0)
        return cam / (cam.max() + 1e-8)


def overlay(image, cam, alpha=0.45):
    cam = tf.image.resize(cam[..., None], image.shape[:2]).numpy().squeeze()
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heat, 0, 1)


# ---------------------------------------------------------------- data
def class_names():
    names = {}
    with open(os.path.join(DATA_DIR, "words.txt")) as f:
        for line in f:
            wnid, words = line.rstrip("\n").split("\t")
            names[wnid] = words.split(",")[0].strip()
    return names


def sample_images(n, seed):
    """n images from n distinct classes (one random image per class)."""
    val = os.path.join(DATA_DIR, "val")
    wnids = sorted(d for d in os.listdir(val) if os.path.isdir(os.path.join(val, d)))
    assert len(wnids) == NUM_CLASSES, f"expected {NUM_CLASSES} class folders in {val}"
    rng = random.Random(seed)
    picked = []
    for idx in sorted(rng.sample(range(NUM_CLASSES), n)):
        d = os.path.join(val, wnids[idx])
        img_dir = os.path.join(d, "images") if os.path.isdir(os.path.join(d, "images")) else d
        f = rng.choice(sorted(os.listdir(img_dir)))
        picked.append((os.path.join(img_dir, f), idx, wnids[idx]))
    # same loading as ImageDataGenerator.flow_from_directory (nearest resize, /255)
    imgs = np.stack([keras.utils.img_to_array(
        keras.utils.load_img(p, target_size=(IMG_SIZE, IMG_SIZE), interpolation="nearest")) / 255.0
        for p, _, _ in picked]).astype(np.float32)
    return picked, imgs, wnids


def plot_overview(mat, row_labels, conds):
    """Correct/wrong matrix: rows = images, columns = model x condition."""
    n = len(row_labels)
    fig, ax = plt.subplots(figsize=(9.5, 0.2 * n + 2.6))
    ax.imshow(mat, cmap=matplotlib.colors.ListedColormap(["#fca5a5", "#86efac"]), aspect="auto",
              vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(n))
    ax.set_yticklabels(row_labels, fontsize=7)
    acc = mat.mean(0)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([f"{l}  ({acc[k * len(conds) + j]:.0%})" for k in range(len(MODELS))
                        for j, (_, l) in enumerate(conds)], rotation=55, ha="right", fontsize=7.5)
    for k in range(1, len(MODELS)):
        ax.axvline(k * len(conds) - 0.5, color="#0f172a", lw=2)
    for k, (_, mlabel) in enumerate(MODELS):
        ax.text((k + 0.5) * len(conds) - 0.5, -1.2, mlabel, ha="center", fontsize=10, fontweight="bold")
    ax.set_title(f"Correct (green) / wrong (red) for {n} validation images, one per class "
                 "(accuracy in brackets)", pad=26, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "overview.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def predict(model, x, bs=32):
    return np.concatenate([model(tf.convert_to_tensor(x[i:i + bs]), training=False).numpy()
                           for i in range(0, len(x), bs)])


def attack(fn, model, x, y, bs=20):
    return np.concatenate([fn(model, tf.convert_to_tensor(x[i:i + bs]),
                              tf.convert_to_tensor(y[i:i + bs])).numpy()
                           for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    os.makedirs(os.path.join(OUT_DIR, "per_image"), exist_ok=True)

    names = class_names()
    picked, clean, wnids = sample_images(args.n, args.seed)
    nice = lambda i: names.get(wnids[i], wnids[i])
    y = keras.utils.to_categorical([c for _, c, _ in picked], NUM_CLASSES).astype(np.float32)
    true = np.argmax(y, 1)
    gauss = np.clip(clean + np.random.normal(0, GAUSS_SIGMA, clean.shape), 0, 1).astype(np.float32)

    inputs, probs, explainers = {}, {}, {}
    for key, label in MODELS:
        print(f"[{label}] loading + attacking ...")
        m = load(key)
        explainers[key] = Explainer(m)
        fg = attack(fgsm_attack, m, clean, y)
        pg = attack(pgd_attack, m, clean, y)
        inputs[key] = {"clean": clean, "clean_score": clean, "gaussian": gauss,
                       "fgsm": fg, "pgd": pg, "pgd_denoise": denoise(pg)}
        probs[key] = {c: predict(m, inputs[key][c]) for c, _ in CONDITIONS if c != "clean_score"}
        probs[key]["clean_score"] = probs[key]["clean"]

    # ---- predictions.csv + overview counts
    rows = []
    for i, (path, cls, wnid) in enumerate(picked):
        for key, _ in MODELS:
            for c, _ in CONDITIONS:
                if c == "clean_score":
                    continue
                p = probs[key][c][i]
                rows.append(dict(image=i + 1, file=os.path.relpath(path, DATA_DIR), true_class=nice(cls),
                                 model=key, condition=c, predicted=nice(int(p.argmax())),
                                 confidence=round(float(p.max()), 4),
                                 true_class_prob=round(float(p[cls]), 4),
                                 correct=int(p.argmax() == cls)))
    with open(os.path.join(OUT_DIR, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---- per-image panels
    for i in tqdm(range(args.n), desc="panels"):
        fig = plt.figure(figsize=(12.6, 13.6))
        grid = fig.subplots(len(CONDITIONS), 3 * len(MODELS) - 1,
                            gridspec_kw=dict(width_ratios=[1, 1, 0.18] * (len(MODELS) - 1) + [1, 1],
                                             wspace=0.04, hspace=0.34))
        for spacer in range(2, grid.shape[1], 3):
            for a in grid[:, spacer]:
                a.axis("off")
        axes = np.delete(grid, list(range(2, grid.shape[1], 3)), axis=1)
        for r, (c, clabel) in enumerate(CONDITIONS):
            for k, (key, mlabel) in enumerate(MODELS):
                x = inputs[key][c][i]
                p = probs[key][c][i]
                pred = int(p.argmax())
                ok = pred == true[i]
                if c in ("fgsm", "pgd"):
                    shown = np.clip(0.5 + DELTA_GAIN * (x - clean[i]), 0, 1)
                    in_title = f"perturbation ×{DELTA_GAIN:.0f}"
                else:
                    shown = x
                    in_title = {"clean": "input", "clean_score": "input", "gaussian": "noisy input",
                                "pgd_denoise": "attacked, then blurred"}[c]
                ex = explainers[key]
                cam = ex.scorecam(x, pred) if c == "clean_score" else ex.gradcam(x, pred)
                a_in, a_cam = axes[r, 2 * k], axes[r, 2 * k + 1]
                a_in.imshow(shown)
                a_in.set_title(in_title, fontsize=8.5, color="#475569")
                a_cam.imshow(overlay(x, cam))
                a_cam.set_title(f"{'✓' if ok else '✗'} {nice(pred)[:17]} ({p.max():.0%})",
                                fontsize=8.3, color=GREEN if ok else RED, fontweight="bold")
                for s in a_cam.spines.values():
                    s.set_color(GREEN if ok else RED); s.set_linewidth(2.4)
                for a in (a_in, a_cam):
                    a.set_xticks([]); a.set_yticks([])
                if k == 0:
                    a_in.set_ylabel(clabel, fontsize=10, rotation=0, ha="right", va="center", labelpad=10)
                if r == 0:
                    a_in.annotate(mlabel, xy=(1.02, 1.30), xycoords="axes fraction", ha="center",
                                  fontsize=12, fontweight="bold", color="#0f172a")
        fig.subplots_adjust(left=0.105, right=0.995, top=0.915, bottom=0.01)
        fig.suptitle(f"Image {i + 1}/{args.n} · true class: {nice(true[i])} "
                     f"({os.path.basename(picked[i][0])})", fontsize=14, y=0.985)
        safe = "".join(ch if ch.isalnum() else "_" for ch in nice(true[i]))[:30]
        fig.savefig(os.path.join(OUT_DIR, "per_image", f"{i + 1:02d}_{safe}.png"), dpi=110)
        plt.close(fig)

    # ---- overview matrix
    conds = [(c, l.replace("\n", " ").replace(" Grad-CAM", "")) for c, l in CONDITIONS if c != "clean_score"]
    mat = np.array([[probs[key][c][i].argmax() == true[i] for key, _ in MODELS for c, _ in conds]
                    for i in range(args.n)], float)
    plot_overview(mat, [f"{i + 1:02d} {nice(true[i])[:22]}" for i in range(args.n)], conds)

    # ---- README with summary
    lines = ["| Condition | " + " | ".join(l for _, l in MODELS) + " |",
             "|---|" + "---|" * len(MODELS)]
    for c, l in conds:
        cells = [f"{int(sum(probs[k][c][i].argmax() == true[i] for i in range(args.n)))}/{args.n}"
                 for k, _ in MODELS]
        lines.append(f"| {l} | " + " | ".join(cells) + " |")
    summary = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
        f.write(f"""# Qualitative examples ({args.n} images)

Generated by `qualitative_gallery.py --n {args.n} --seed {args.seed}`.

**Selection.** {args.n} of the 200 Tiny ImageNet classes were drawn at random (seed {args.seed}), and one
validation image was drawn at random from each. The images were not filtered on whether any model
gets them right, so successes and failures appear at their natural rates.

**Panels (`per_image/`).** Rows are test conditions; each model gets two columns:
the input that model received, and the heatmap for its *predicted* class titled with the prediction
and confidence (green ✓ correct, red ✗ wrong). FGSM and PGD are white-box attacks crafted against each model
separately, so the three models see different perturbations; these are shown amplified ×{DELTA_GAIN:.0f}
around mid-grey, since the attacked images look identical to the clean ones. The Gaussian-noise draw is shared
by all three models. "PGD + Gaussian denoise" blurs the PGD image (σ={DENOISE_SIGMA}) before classification,
with the attack not adapted to the blur. Row 2 uses Score-CAM (top {SCORECAM_TOP_K} channels); all other rows use Grad-CAM.

**Overview (`overview.png`).** One row per image, one column per model × condition; green = correct.

**Predictions (`predictions.csv`).** Every prediction behind the panels, with the true-class probability.

## Correct predictions on these {args.n} images

{summary}

These counts come from {args.n} images, so each percentage carries roughly ±{100 * 1.96 * (0.25 / args.n) ** 0.5:.0f}
points of sampling error (95%). The 960-image results in the report remain the reference accuracy numbers.
""")
    print(summary)
    print("written to", OUT_DIR)


if __name__ == "__main__":
    main()
