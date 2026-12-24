"""Adoption Speed baselines: tabular (+ TF-IDF/SVD text) -> HistGradientBoosting.

5-fold stratified CV, metrics: accuracy, macro-F1, QWK, RMSE (class and regression).
Outputs out/adopt_baseline.json and out/adopt_oof_*.npy.
"""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, mean_squared_error

ROOT = os.environ.get("PAWSPARK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("PAWSPARK_DATA", os.path.join(ROOT, "data", "csv"))
OUT = os.environ.get("PAWSPARK_OUT", os.path.join(ROOT, "out"))
os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(DATA, "petfinder-adoption-prediction/train/train.csv")
df = pd.read_csv(CSV)
print("shape", df.shape, flush=True)

# ---- feature engineering ----
d = pd.DataFrame(index=df.index)
d["Age"] = df.Age
d["Quantity"] = df.Quantity
d["Fee"] = df.Fee
d["VideoAmt"] = df.VideoAmt
d["PhotoAmt"] = df.PhotoAmt
d["has_name"] = (df.Name.fillna("No Name Yet").str.strip() != "No Name Yet").astype(int)
d["name_len"] = df.Name.fillna("").str.len()
d["desc_len"] = df.Description.fillna("").str.len()
d["desc_words"] = df.Description.fillna("").str.split().str.len()
d["desc_excl"] = df.Description.fillna("").str.count("!")
d["breed_mix"] = (df.Breed2 > 0).astype(int)
d["n_colors"] = (df.Color1 > 0).astype(int) + (df.Color2 > 0).astype(int) + (df.Color3 > 0).astype(int)
d["rescuer_count"] = df.RescuerID.map(df.RescuerID.value_counts())
d["age_is_0"] = (df.Age == 0).astype(int)
d["free"] = (df.Fee == 0).astype(int)
cats = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"]
for c in cats:
    d[c] = df[c].astype("category")
cat_idx = [d.columns.get_loc(c) for c in cats]
y = df.AdoptionSpeed.values

# text: TF-IDF -> SVD 128
t0 = time.time()
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, sublinear_tf=True)
X_txt = tf.fit_transform(df.Description.fillna(""))
svd = TruncatedSVD(n_components=128, random_state=0)
X_svd = svd.fit_transform(X_txt)
print("tfidf", X_txt.shape, "svd evr", round(float(svd.explained_variance_ratio_.sum()), 3), "t", round(time.time() - t0, 1), flush=True)
svd_cols = [f"t{i}" for i in range(X_svd.shape[1])]
X_svd_df = pd.DataFrame(X_svd, columns=svd_cols)


def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def report(name, y_true, y_pred, y_reg=None):
    res = dict(name=name, acc=round(float(accuracy_score(y_true, y_pred)), 4),
               mf1=round(float(f1_score(y_true, y_pred, average="macro")), 4),
               qwk=round(float(qwk(y_true, y_pred)), 4),
               rmse_cls=round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4))
    if y_reg is not None:
        res["rmse_reg"] = round(float(np.sqrt(mean_squared_error(y_true, y_reg))), 4)
    print(res, flush=True)
    return res


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(d, y))
results = []

# (1) majority baseline
maj = int(pd.Series(y).value_counts().idxmax())
results.append(report("majority", y, np.full_like(y, maj)))

# (2) tabular only vs tab+textSVD, classifier + regressor
for name, use_txt in [("tab_only", False), ("tab+textsvd", True)]:
    oof = np.zeros(len(y), dtype=int)
    oof_reg = np.zeros(len(y))
    for fold, (tr, va) in enumerate(splits):
        if use_txt:
            Xtr = pd.concat([d.iloc[tr].reset_index(drop=True), X_svd_df.iloc[tr].reset_index(drop=True)], axis=1)
            Xva = pd.concat([d.iloc[va].reset_index(drop=True), X_svd_df.iloc[va].reset_index(drop=True)], axis=1)
        else:
            Xtr, Xva = d.iloc[tr], d.iloc[va]
        clf = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.07, max_leaf_nodes=31,
                                             min_samples_leaf=30, l2_regularization=1.0, random_state=0,
                                             categorical_features=cat_idx)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict(Xva)
        reg = HistGradientBoostingRegressor(max_iter=220, learning_rate=0.07, max_leaf_nodes=31,
                                            min_samples_leaf=30, l2_regularization=1.0, random_state=0,
                                            categorical_features=cat_idx)
        reg.fit(Xtr, y[tr])
        oof_reg[va] = np.clip(reg.predict(Xva), 0, 4)
        print(name, "fold", fold, "done", flush=True)
    results.append(report(name, y, oof, oof_reg))
    np.save(os.path.join(OUT, f"adopt_oof_cls_{name.replace('+','_')}.npy"), oof.astype(np.int8))
    np.save(os.path.join(OUT, f"adopt_oof_reg_{name.replace('+','_')}.npy"), oof_reg.astype(np.float32))

with open(os.path.join(OUT, "adopt_baseline.json"), "w") as f:
    json.dump(results, f, indent=1)
print("saved", flush=True)
