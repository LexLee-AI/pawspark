"""Pawpularity baselines: frozen deit-tiny CLS embeddings (+ photo flags) -> Ridge, 5-fold CV.

Outputs:
  out/paw_baseline.json  - metrics for constant / embedding / embedding+flags
  out/paw_oof_ridge.npy  - out-of-fold predictions for best ridge
  out/paw_test_pred.npy  - test predictions from full-fit best ridge
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = os.environ.get("PAWSPARK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PAWSPARK_DATA", os.path.join(ROOT, "data", "csv"))
OUT = os.environ.get("PAWSPARK_OUT", os.path.join(ROOT, "out"))
CSV = os.path.join(DATA, "petfinder-pawpularity-score/train.csv")
TEST_CSV = os.path.join(DATA, "petfinder-pawpularity-score/test.csv")
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]

df = pd.read_csv(CSV)
te = pd.read_csv(TEST_CSV)
y = df.Pawpularity.values.astype(float)
F = df[FLAGS].astype(float).values
Fte = te[FLAGS].astype(float).values
E = np.load(os.path.join(OUT, "paw_emb_deit.npy")).astype(np.float64)
Ete = np.load(os.path.join(OUT, "paw_test_emb_deit.npy")).astype(np.float64)
assert len(E) == len(df), (E.shape, df.shape)
assert len(Ete) == len(te), (Ete.shape, te.shape)

kf = KFold(5, shuffle=True, random_state=42)
splits = list(kf.split(E))


def metrics(t, p):
    return dict(rmse=float(np.sqrt(mean_squared_error(t, p))), mae=float(mean_absolute_error(t, p)), r2=float(r2_score(t, p)))


def cv_ridge(X, alphas=(0.1, 1, 10, 100, 300, 1000, 3000)):
    res = {}
    best_a, best_oof, best_rmse = None, None, None
    for a in alphas:
        oof = np.zeros(len(y))
        for tr, va in splits:
            m = make_pipeline(StandardScaler(), Ridge(alpha=a))
            m.fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
        mtr = metrics(y, oof)
        res[str(a)] = round(mtr["rmse"], 4)
        if best_rmse is None or mtr["rmse"] < best_rmse:
            best_a, best_oof, best_rmse = a, oof.copy(), mtr["rmse"]
            best_metrics = mtr
    print("ridge alphas:", res, "-> best", best_a, best_metrics, flush=True)
    return best_a, best_oof, res, best_metrics


summary = {
    "n_train": int(len(df)),
    "n_test": int(len(te)),
    "target_std_constant_rmse": round(float(y.std(ddof=0)), 4),
    "target_mean": round(float(y.mean()), 4),
}

# constant baseline
oof_const = np.full(len(y), y.mean())
summary["constant"] = metrics(y, oof_const)

print("== embedding only ==", flush=True)
b1, oof1, r1, m1 = cv_ridge(E)
summary["emb_ridge"] = {"alpha": b1, "metrics": m1, "rmse_by_alpha": r1}

print("== embedding + flags ==", flush=True)
X2 = np.hstack([E, F])
b2, oof2, r2, m2 = cv_ridge(X2)
summary["emb_flags_ridge"] = {"alpha": b2, "metrics": m2, "rmse_by_alpha": r2}

# choose better by OOF rmse
if m2["rmse"] <= m1["rmse"]:
    X, Xte, best_a, best_oof, best_metrics = X2, np.hstack([Ete, Fte]), b2, oof2, m2
else:
    X, Xte, best_a, best_oof, best_metrics = E, Ete, b1, oof1, m1

model = make_pipeline(StandardScaler(), Ridge(alpha=best_a))
model.fit(X, y)
pred_te = model.predict(Xte)
summary["best"] = {"features": "emb+flags" if X.shape[1] > E.shape[1] else "emb", "alpha": best_a, "metrics": best_metrics}

np.save(os.path.join(OUT, "paw_oof_ridge.npy"), best_oof.astype(np.float32))
np.save(os.path.join(OUT, "paw_test_pred.npy"), pred_te.astype(np.float32))
with open(os.path.join(OUT, "paw_baseline.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
