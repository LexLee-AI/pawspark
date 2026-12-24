"""Export the browser deployment model: DeIT-Tiny + ridge score head + 12-flag MLP -> one ONNX graph.

Input:  pixel_values [1,3,224,224] (ImageNet normalized, center-crop 224)
Output: score [1] (0-100), flags [1,12] (sigmoid probabilities)
"""
import os, json, time, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import onnxruntime as ort
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoImageProcessor

ROOT = os.environ.get("PAWSPARK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PAWSPARK_DATA", os.path.join(ROOT, "data", "csv"))
OUT = os.environ.get("PAWSPARK_OUT", os.path.join(ROOT, "out"))
SITE = os.environ.get("PAWSPARK_MODEL_OUT", os.path.join(ROOT, "assets", "model"))
os.makedirs(SITE, exist_ok=True)
NAME = "facebook/deit-tiny-distilled-patch16-224"
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
torch.set_num_threads(2)

df = pd.read_csv(os.path.join(DATA, "petfinder-pawpularity-score", "train.csv"))
y = df.Pawpularity.values.astype(np.float32)
E = np.load(os.path.join(OUT, "paw_emb_deit.npy")).astype(np.float32)
F = df[FLAGS].values.astype(np.float32)

# 1) Ridge score head on frozen embedding (full fit, alpha chosen by CV = 1000)
scaler = StandardScaler().fit(E)
ridge = Ridge(alpha=1000.0).fit(scaler.transform(E), y)
s_coef = torch.tensor(ridge.coef_.reshape(-1, 1), dtype=torch.float32)
s_intercept = torch.tensor([float(ridge.intercept_)], dtype=torch.float32)
s_mean = torch.tensor(scaler.mean_, dtype=torch.float32)
s_scale = torch.tensor(scaler.scale_, dtype=torch.float32)
print("ridge train RMSE:", float(np.sqrt(np.mean((ridge.predict(scaler.transform(E)) - y) ** 2))), flush=True)

# 2) Flag head: same architecture as train_flag_head.py; full fit at median CV best epoch
class FlagHead(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                                   nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1))
        self.flags = nn.Linear(128, 12)
    def forward(self, x): return self.flags(self.trunk(x))

flag_cv = json.load(open(os.path.join(OUT, "flag_head_cv.json")))
best_epochs = flag_cv.get("best_epochs", [9, 7, 10, 8, 9])
full_epochs = max(5, int(round(float(np.median(best_epochs)))))
print("flag CV best epochs:", best_epochs, "-> full fit epochs:", full_epochs, flush=True)

torch.manual_seed(123); np.random.seed(123)
flag_head = FlagHead()
mu = E.mean(0); sd = E.std(0) + 1e-6
Xf = torch.tensor((E - mu) / sd)
Ff = torch.tensor(F)
opt = torch.optim.AdamW(flag_head.parameters(), lr=1e-3, weight_decay=2e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, full_epochs)
bce = nn.BCEWithLogitsLoss()
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xf, Ff), batch_size=256, shuffle=True)
t0 = time.time()
for ep in range(1, full_epochs + 1):
    flag_head.train(); tot = 0.0
    for xb, fb in dl:
        opt.zero_grad(); loss = bce(flag_head(xb), fb); loss.backward(); opt.step(); tot += loss.item() * len(xb)
    sched.step()
    print(f"flag full ep {ep}/{full_epochs} loss {tot/len(Xf):.4f}", flush=True)
flag_head.eval()
print("trained flag head in %.1fs" % (time.time() - t0), flush=True)

# 3) Combined wrapper
class PetNet(nn.Module):
    def __init__(self, backbone, flag_head, s_mean, s_scale, s_coef, s_intercept, f_mu, f_sd):
        super().__init__()
        self.backbone = backbone
        self.flag_head = flag_head
        self.register_buffer("s_mean", s_mean)
        self.register_buffer("s_scale", s_scale)
        self.register_buffer("s_coef", s_coef)
        self.register_buffer("s_intercept", s_intercept)
        self.register_buffer("f_mu", torch.tensor(f_mu, dtype=torch.float32))
        self.register_buffer("f_sd", torch.tensor(f_sd, dtype=torch.float32))
    def forward(self, pixel_values):
        emb = self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]
        z = (emb - self.s_mean) / self.s_scale
        score = (z @ self.s_coef).squeeze(-1) + self.s_intercept
        score = score.clamp(0.0, 100.0)
        fz = (emb - self.f_mu) / self.f_sd
        flags = torch.sigmoid(self.flag_head(fz))
        return score, flags

print("loading backbone...", flush=True)
backbone = AutoModel.from_pretrained(NAME).eval()
net = PetNet(backbone, flag_head, s_mean, s_scale, s_coef, s_intercept, mu, sd).eval()
dummy = torch.randn(1, 3, 224, 224)
onnx_path = os.path.join(OUT, "pawspark_petnet.onnx")
t0 = time.time()
with torch.no_grad():
    torch.onnx.export(net, dummy, onnx_path, input_names=["pixel_values"], output_names=["score", "flags"],
                      opset_version=17, do_constant_folding=True)
print("exported", onnx_path, "%.1f MB in %.1fs" % (os.path.getsize(onnx_path) / 1e6, time.time() - t0), flush=True)

# 4) Verify parity + real samples
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
proc = AutoImageProcessor.from_pretrained(NAME)
sample_files = [
    ("e14a2b3505c036b96f80133889505d7b", 89),
    ("4b22a815aecff494a98e915b3ffbed2f", 100),
    ("03bf614bc238fdac0d612cdd149b14fa", 54),
    ("eabd6d70802942f789961c14c64de571", 15),
]
checks = []
for sid, true in sample_files:
    p = os.path.join(ROOT, "assets", "samples", f"{sid}.jpg")
    im = Image.open(p).convert("RGB")
    x = proc(images=im, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        ts, tf = net(x)
    os_, of = sess.run(["score", "flags"], {"pixel_values": x.numpy()})
    checks.append({
        "id": sid, "true": true,
        "torch_score": round(float(ts.item()), 4), "onnx_score": round(float(os_[0]), 4),
        "score_diff": float(abs(float(ts.item()) - float(os_[0]))),
        "flag_max_diff": float(np.max(np.abs(tf.numpy() - of))),
        "onnx_flags": [round(float(v), 3) for v in of[0].tolist()],
        "top_flag": FLAGS[int(np.argmax(of[0]))],
    })
    print(checks[-1], flush=True)

# 5) random input parity + output shape check
xr = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    tsr, tfr = net(xr)
osr, ofr = sess.run(["score", "flags"], {"pixel_values": xr.numpy()})
parity = {"score_diff": float(abs(float(tsr.item()) - float(osr[0]))), "flag_max_diff": float(np.max(np.abs(tfr.numpy() - ofr)))}
print("random parity:", parity, flush=True)
assert parity["score_diff"] < 1e-3 and parity["flag_max_diff"] < 1e-4, parity

# 6) Copy to site + write export metadata
import shutil
shutil.copyfile(onnx_path, os.path.join(SITE, "pawspark_petnet.onnx"))
meta = {
    "model": "DeIT-Tiny frozen CLS + ridge score head (alpha=1000, embedding-only) + 12-flag MLP head",
    "input": "pixel_values [1,3,224,224] float32, center-crop 224, ImageNet mean/std",
    "outputs": {"score": "[1] 0-100", "flags": "[1,12] sigmoid probabilities", "flag_order": FLAGS},
    "flag_cv": flag_cv,
    "ridge_cv": json.load(open(os.path.join(OUT, "paw_baseline.json")))["emb_ridge"],
    "full_fit_epochs": full_epochs,
    "size_mb": round(os.path.getsize(onnx_path) / 1e6, 2),
    "sample_checks": checks,
    "random_parity": parity,
}
json.dump(meta, open(os.path.join(OUT, "petnet_export.json"), "w"), indent=1)
json.dump(meta, open(os.path.join(SITE, "petnet_meta.json"), "w"), indent=1)
print("DONE")