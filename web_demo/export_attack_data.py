"""Export FGSM / PGD data for the interactive demo (web_demo/index.html).

Run AFTER export_demo_data.py: it reuses the same 10 images (from data/demo.json) and the
same 400-image candidate pool, and adds white-box attacks crafted separately against each
of the three models, at the project's settings:

    FGSM   eps = 8/255, one step
    PGD    eps = 8/255, 7 steps of 2/255, random start (seeded)

Each attacked image is rounded to 8-bit pixels before it is classified, so the PNG the page
shows is exactly the input that produced the prediction next to it.

Outputs (web_demo/):
  data/img_XX_<attack>_<model>.png   224x224 attacked image
  data/attacks.json                  top-5 predictions per image x model x attack,
                                     plus accuracy of each model on the whole pool

Run:  python web_demo/export_attack_data.py      (from the repo root, csi5170 env)
"""
import json
import os
import random
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_demo_data as ed  # noqa: E402  (same model graph, pool and seed)

OUT_DIR = ed.OUT_DIR
EPS = 8 / 255.0
PGD_STEP, PGD_STEPS = 2 / 255.0, 7
ATTACKS = [("fgsm", "FGSM", "ε = 8/255, one step"),
           ("pgd", "PGD", "ε = 8/255, 7 steps of 2/255")]


@tf.function
def fgsm(model, x, y):
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = keras.losses.categorical_crossentropy(y, model(x, training=False))
    return tf.clip_by_value(x + EPS * tf.sign(tape.gradient(loss, x)), 0.0, 1.0)


@tf.function
def pgd(model, x, y):
    adv = tf.clip_by_value(x + tf.random.uniform(tf.shape(x), -EPS, EPS), 0.0, 1.0)
    for _ in range(PGD_STEPS):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            loss = keras.losses.categorical_crossentropy(y, model(adv, training=False))
        adv = adv + PGD_STEP * tf.sign(tape.gradient(loss, adv))
        adv = tf.clip_by_value(tf.clip_by_value(adv, x - EPS, x + EPS), 0.0, 1.0)
    return adv


def attack_u8(fn, model, clean_u8, labels, bs=32):
    """Attacked images as uint8, so the stored PNG is the classified input."""
    out = np.empty_like(clean_u8)
    for i in range(0, len(clean_u8), bs):
        x = tf.convert_to_tensor(clean_u8[i:i + bs].astype(np.float32) / 255.0)
        y = tf.one_hot(labels[i:i + bs], ed.NUM_CLASSES)
        out[i:i + bs] = np.round(fn(model, x, y).numpy() * 255.0).astype(np.uint8)
    return out


def predict(model, x_u8, bs=64):
    x = x_u8.astype(np.float32) / 255.0
    return np.concatenate([model(tf.convert_to_tensor(x[i:i + bs]), training=False).numpy()
                           for i in range(0, len(x), bs)])


def main():
    tf.random.set_seed(ed.SEED)
    demo = json.load(open(f"{OUT_DIR}/demo.json"))
    items, pool_u8, _ = ed.load_pool(random.Random(ed.SEED))   # same pool as the noise demo
    pool_labels = np.array([c for _, c in items])
    files = [os.path.relpath(p, ed.DATA_DIR) for p, _ in items]
    keep = [files.index(im["file"]) for im in demo["images"]]
    print(f"pool: {len(items)} images; demo images at pool rows {keep}")

    out = {"eps": "8/255",
           "attacks": [{"key": k, "label": l, "note": n} for k, l, n in ATTACKS],
           "pool_accuracy": {}, "images": [{"id": im["id"], "files": {}, "preds": {}}
                                           for im in demo["images"]]}
    for mkey, mlabel in ed.MODELS:
        m = ed.build_model()
        m.load_weights(f"models/resnet50_{mkey}.weights.h5")
        acc = {"clean": float((predict(m, pool_u8).argmax(-1) == pool_labels).mean())}
        for akey, _, _ in ATTACKS:
            adv = attack_u8(fgsm if akey == "fgsm" else pgd, m, pool_u8, pool_labels)
            probs = predict(m, adv)
            acc[akey] = float((probs.argmax(-1) == pool_labels).mean())
            for n, i in enumerate(keep):
                name = f"data/img_{n + 1:02d}_{akey}_{mkey}.png"
                Image.fromarray(adv[i]).save(f"web_demo/{name}", optimize=True)
                top = np.argsort(-probs[i])[:5]
                rec = out["images"][n]
                rec["files"].setdefault(akey, {})[mkey] = name
                rec["preds"].setdefault(akey, {})[mkey] = [[int(c), round(float(probs[i, c]), 4)]
                                                          for c in top]
        out["pool_accuracy"][mkey] = {k: round(v, 4) for k, v in acc.items()}
        print(f"{mlabel:18s} pool acc  clean {acc['clean']:.3f}  FGSM {acc['fgsm']:.3f}  "
              f"PGD {acc['pgd']:.3f}")
        del m
        keras.backend.clear_session()

    with open(f"{OUT_DIR}/attacks.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT_DIR}/attacks.json")


if __name__ == "__main__":
    main()
