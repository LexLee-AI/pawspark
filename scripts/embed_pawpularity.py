"""Extract frozen image embeddings for the PetFinder Pawpularity train+test images.

Backbone: facebook/deit-tiny-distilled-patch16-224 (via transformers, PIL backend).
Output: fur_good/out/paw_emb_deit.npy  (N, 192) float32, rows follow pawpularity/train.csv order,
        plus paw_test_emb_deit.npy for test.csv order.
"""
import os, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoImageProcessor

ROOT = os.environ.get("PAWSPARK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PAWSPARK_DATA", os.path.join(ROOT, "data", "csv"))
OUT = os.environ.get("PAWSPARK_OUT", os.path.join(ROOT, "out"))
os.makedirs(OUT, exist_ok=True)
PAW_DIR = os.path.join(DATA, "petfinder-pawpularity-score")
NAME = "facebook/deit-tiny-distilled-patch16-224"

proc = AutoImageProcessor.from_pretrained(NAME)
model = AutoModel.from_pretrained(NAME)
model.eval()
torch.set_num_threads(2)

def run(df, img_dir, out_path, bs=32):
    imgs = [os.path.join(img_dir, i + ".jpg") for i in df["Id"]]
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(imgs), bs):
            batch = [Image.open(p).convert("RGB") for p in imgs[s:s + bs]]
            x = proc(images=batch, return_tensors="pt")["pixel_values"]
            o = model(pixel_values=x)
            feats.append(o.last_hidden_state[:, 0].numpy())
            if (s // bs) % 25 == 0:
                el = time.time() - t0
                print(f"{s + len(batch)}/{len(imgs)}  {el:.0f}s  {len(batch) * (s // bs + 1) / max(el, 1e-9):.1f} img/s", flush=True)
    arr = np.concatenate(feats).astype(np.float32)
    np.save(out_path, arr)
    print("saved", out_path, arr.shape, f"{time.time() - t0:.0f}s", flush=True)

tr = pd.read_csv(os.path.join(PAW_DIR, "train.csv"))
te = pd.read_csv(os.path.join(PAW_DIR, "test.csv"))
print("train", tr.shape, "test", te.shape)
run(tr, os.path.join(PAW_DIR, "train"), os.path.join(OUT, "paw_emb_deit.npy"))
run(te, os.path.join(PAW_DIR, "test"), os.path.join(OUT, "paw_test_emb_deit.npy"))
print("ALL DONE")