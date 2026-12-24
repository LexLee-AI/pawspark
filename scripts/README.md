# Reproducible training / export scripts

These are the scripts used for the local training runs behind the PawSpark model card. The public, end-to-end reproducible version is [`../notebook/pawspark_kaggle.ipynb`](../notebook/pawspark_kaggle.ipynb); these scripts are the modular reference.

## Environment

```bash
pip install pandas numpy scikit-learn torch transformers onnxruntime pillow
```

## Inputs

Point `PAWSPARK_DATA` to a folder containing the two official competition datasets in this layout:

```
data/csv/
├── petfinder-pawpularity-score/
│   ├── train.csv
│   ├── test.csv
│   ├── train/*.jpg
│   └── test/*.jpg
└── petfinder-adoption-prediction/
    └── train/train.csv
```

`PAWSPARK_OUT` (default `./out`) receives `.npy`/`.json`/`.pt` artifacts. `PAWSPARK_ROOT` defaults to the repository root.

## Order

```bash
python scripts/embed_pawpularity.py       # DeIT-Tiny frozen embeddings, train + test
python scripts/train_pawpularity.py       # 5-fold Ridge CV: constant / emb / emb+flags
python scripts/train_flag_head.py         # 5-fold 12-flag MLP head
python scripts/train_adoption.py          # 5-fold HGB baselines (tabular, tab+text SVD)
python scripts/train_adoption_mlp.py      # 5-fold 49-feature browser MLP + ONNX
python scripts/export_petnet.py           # merged pawspark_petnet.onnx + parity check
```

The scripts are MIT-licensed, like the rest of this repository. Dataset files and sample images remain under the original PetFinder.my / Kaggle terms.
