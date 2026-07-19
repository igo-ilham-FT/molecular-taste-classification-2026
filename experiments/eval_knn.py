"""Tanimoto k-NN as an ensemble member (RESULT: rejected).

Idea: for a scarce, chemically tight class like umami, a test molecule that is a close
analog of a training nucleotide should be labelled by that neighbour. On a single CV the
blend looked like +0.004 macro F1, but under RepeatedStratifiedKFold it was -1.8 SE
versus the tuned LightGBM alone -- inside the noise, and directionally negative.
"""
import json
import os
import sys

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import PARAMS_FILE, dedupe_majority, load_cache, load_rich, read_split  # noqa: E402


def main():
    means = load_cache("desc_col_means")
    keep, y_tr = dedupe_majority(read_split("train"))
    y = np.concatenate([y_tr, load_cache("val_y")])
    classes = np.unique(y)

    X_rich = np.vstack([load_rich("train", means)[keep], load_rich("val", means)]).astype(np.float32)
    morg = lambda s: load_cache(f"{s}_morgan2048").astype(np.float32)
    X_morg = np.vstack([morg("train")[keep], morg("val")])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    with open(PARAMS_FILE) as f:
        mp = {**json.load(f), "n_jobs": -1, "random_state": 42, "verbose": -1}

    p_rich = cross_val_predict(LGBMClassifier(**mp), X_rich, y, cv=skf, method="predict_proba", n_jobs=1)
    p_knn = cross_val_predict(KNeighborsClassifier(n_neighbors=5, metric="jaccard", weights="distance", n_jobs=-1),
                              X_morg, y, cv=skf, method="predict_proba", n_jobs=1)

    base = f1_score(y, classes[p_rich.argmax(1)], average="macro")
    print(f"rich LGBM macro F1 = {base:.4f}")
    print(f"k-NN alone macro F1 = {f1_score(y, classes[p_knn.argmax(1)], average='macro'):.4f}")
    best = max((w, f1_score(y, classes[(w * p_rich + (1 - w) * p_knn).argmax(1)], average="macro"))
               for w in np.arange(0, 1.01, 0.1))
    print(f"best single-CV blend = {best[1]:.4f} at w_rich={best[0]:.1f}  (+{best[1]-base:.4f})")
    print("NOTE: this single-CV gain did NOT survive RepeatedStratifiedKFold re-validation.")


if __name__ == "__main__":
    main()
