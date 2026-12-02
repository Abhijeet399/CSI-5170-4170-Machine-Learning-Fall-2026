"""Export data for the interactive noise demo (web_demo/index.html).

For a pool of held-out Tiny ImageNet validation images, this runs all three trained
ResNet-50 models on the image with Gaussian noise at every sigma in SIGMAS, then keeps the
10 images where the effect is clearest: the baseline is right on the clean image, loses it
as noise grows, and a defended model still gets it right.

The noise pattern z is fixed per image and quantised to 1/32 steps so that the browser can
rebuild exactly the input the models saw:   x = clip(clean + sigma * z, 0, 1).

Outputs (web_demo/):
  data/img_XX_clean.png   224x224 clean image (nearest upscale, as in training)
  data/img_XX_noise.png   z stored as uint8: z = (pixel - 128) / 32
  data/demo.json          names, sigmas, and top-5 predictions per model x sigma

Run:  python web_demo/export_demo_data.py      (from the repo root, csi5170 env)
"""
import json
import os
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from PIL import Image

DATA_DIR = "./tiny-imagenet-200"
OUT_DIR = "web_demo/data"
IMG_SIZE, NUM_CLASSES = 224, 200
SIGMAS = np.round(np.arange(0.0, 0.601, 0.01), 2)
POOL_PER_CLASS = 2          # candidate pool: 2 random val images from each class (400 images)
N_KEEP = 10
Z_SCALE = 32.0              # z quantisation step 1/32, range about +/-3.97
SEED = 7
MODELS = [("baseline", "Baseline"),
          ("noise_augmented", "Noise-augmented"),
          ("adversarial", "Adversarial (v3)")]

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)


def build_model():
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(255.0)(inputs)
    x = tf.keras.applications.resnet50.preprocess_input(x)
    base = ResNet50(weights=None, include_top=False, input_tensor=x)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.5)(x)
    return models.Model(inputs, layers.Dense(NUM_CLASSES, activation="softmax")(x))


def class_names():
    names = {}
    with open(os.path.join(DATA_DIR, "words.txt")) as f:
        for line in f:
            wnid, words = line.rstrip("\n").split("\t")
            names[wnid] = words.split(",")[0].strip()
    return names


def load_pool(rng):
    val = os.path.join(DATA_DIR, "val")
    wnids = sorted(d for d in os.listdir(val) if os.path.isdir(os.path.join(val, d)))
    assert len(wnids) == NUM_CLASSES
    items = []
    for idx, w in enumerate(wnids):
        d = os.path.join(val, w)
        d = os.path.join(d, "images") if os.path.isdir(os.path.join(d, "images")) else d
        for f in rng.sample(sorted(os.listdir(d)), POOL_PER_CLASS):
            items.append((os.path.join(d, f), idx))
    imgs = np.stack([keras.utils.img_to_array(keras.utils.load_img(
        p, target_size=(IMG_SIZE, IMG_SIZE), interpolation="nearest")) for p, _ in items])
    return items, imgs.astype(np.uint8), wnids


def predict_all(model, clean_u8, zq):
    """probs[n, s, c] for every image n and sigma s."""
    clean = clean_u8.astype(np.float32) / 255.0
    out = np.zeros((len(clean), len(SIGMAS), NUM_CLASSES), np.float32)
    for si, s in enumerate(SIGMAS):
        x = np.clip(clean + s * zq, 0, 1).astype(np.float32)
        for i in range(0, len(x), 64):
            out[i:i + 64, si] = model(tf.convert_to_tensor(x[i:i + 64]), training=False).numpy()
    return out


def main():
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    names = class_names()
    items, clean_u8, wnids = load_pool(rng)
    labels = np.array([c for _, c in items])
    z = np_rng.standard_normal(clean_u8.shape).astype(np.float32)
    zq_u8 = np.clip(np.round(z * Z_SCALE) + 128, 1, 255).astype(np.uint8)
    zq = (zq_u8.astype(np.float32) - 128.0) / Z_SCALE
    print(f"pool: {len(items)} images, {len(SIGMAS)} sigma levels")

    probs = {}
    for key, label in MODELS:
        m = build_model()
        m.load_weights(f"models/resnet50_{key}.weights.h5")
        probs[key] = predict_all(m, clean_u8, zq)
        acc = (probs[key].argmax(-1) == labels[:, None]).mean(0)
        print(f"{label:18s} acc@sigma 0/0.1/0.2/0.3: "
              f"{acc[0]:.3f} {acc[10]:.3f} {acc[20]:.3f} {acc[30]:.3f}")
        del m
        keras.backend.clear_session()

    # Score: baseline right when clean, wrong over a band of sigmas where a defended model is right.
    correct = {k: probs[k].argmax(-1) == labels[:, None] for k, _ in MODELS}
    band = (SIGMAS >= 0.08) & (SIGMAS <= 0.35)
    rescued = (~correct["baseline"]) & (correct["noise_augmented"] | correct["adversarial"])
    score = rescued[:, band].sum(1).astype(float)
    score[~(correct["baseline"][:, 0] & correct["noise_augmented"][:, 0])] = -1
    order = np.argsort(-score, kind="stable")
    keep, used = [], set()
    for i in order:                       # one image per class
        if score[i] <= 0 or labels[i] in used:
            continue
        keep.append(i); used.add(labels[i])
        if len(keep) == N_KEEP:
            break
    print(f"kept {len(keep)} images, scores: {[int(score[i]) for i in keep]}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"sigmas": SIGMAS.tolist(), "z_scale": Z_SCALE,
           "models": [{"key": k, "label": l} for k, l in MODELS],
           "pool_accuracy": {k: (probs[k].argmax(-1) == labels[:, None]).mean(0).round(4).tolist()
                             for k, _ in MODELS},
           "pool_size": len(items), "images": []}
    for n, i in enumerate(keep, 1):
        Image.fromarray(clean_u8[i]).save(f"{OUT_DIR}/img_{n:02d}_clean.png", optimize=True)
        Image.fromarray(zq_u8[i]).save(f"{OUT_DIR}/img_{n:02d}_noise.png", optimize=True)
        preds = {}
        for k, _ in MODELS:
            top = np.argsort(-probs[k][i], axis=-1)[:, :5]
            preds[k] = [[[int(c), round(float(probs[k][i, s, c]), 4)] for c in top[s]]
                        for s in range(len(SIGMAS))]
        out["images"].append({
            "id": n, "file": os.path.relpath(items[i][0], DATA_DIR),
            "true": int(labels[i]), "true_name": names[wnids[labels[i]]],
            "clean": f"data/img_{n:02d}_clean.png", "noise": f"data/img_{n:02d}_noise.png",
            "preds": preds})
    out["class_names"] = [names[w] for w in wnids]
    with open(f"{OUT_DIR}/demo.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT_DIR}/demo.json")


if __name__ == "__main__":
    main()
