"""Honest validation gate for the pharmacophore features (RESULT: rejected).

Single 5-fold CV puts only ~8 umami per test fold, so umami F1 has a large SE. This
uses RepeatedStratifiedKFold(5 x 5) and reports mean +/- SE, accepting the features
only if they beat baseline by more than 1 SE. They do not (macro -0.0002 +/- 0.0017).
"""
import json
import os
import sys

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import PARAMS_FILE, dedupe_majority, load_cache, load_rich, read_split  # noqa: E402
import pharmacophore  # noqa: E402

N_SPLITS, N_REPEATS = 5, 5


def main():
    means = load_cache("desc_col_means")
    keep, y_tr = dedupe_majority(read_split("train"))
    y = np.concatenate([y_tr, load_cache("val_y")])
    classes = np.unique(y)

    X_rich = np.vstack([load_rich("train", means)[keep], load_rich("val", means)]).astype(np.float32)
    ph = {s: pharmacophore.featurize(read_split(s)["canonicalized_smiles"].tolist()) for s in ("train", "val")}
    X_ph = np.vstack([ph["train"][keep], ph["val"]]).astype(np.float32)
    print(f"rich {X_rich.shape}, pharma {X_ph.shape}, umami={int((y == 'umami').sum())}")

    with open(PARAMS_FILE) as f:
        mp = {**json.load(f), "n_jobs": -1, "random_state": 42, "verbose": -1}
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)

    results = {}
    for label, X in [("baseline", X_rich), ("+pharmacophore", np.hstack([X_rich, X_ph]).astype(np.float32))]:
        macro, preds = [], np.empty(len(y), dtype=object)
        for i, (tr, te) in enumerate(rskf.split(X, y)):
            preds[te] = LGBMClassifier(**mp).fit(X[tr], y[tr]).predict(X[te])
            if (i + 1) % N_SPLITS == 0:
                macro.append(f1_score(y, preds, average="macro"))
        results[label] = np.array(macro)
        print(f"  {label}: {results[label].mean():.4f} +/- {results[label].std(ddof=1)/np.sqrt(len(macro)):.4f}")

    d = results["+pharmacophore"] - results["baseline"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"\npaired delta macro F1: {d.mean():+.4f} +/- {se:.4f} ({d.mean()/se:+.1f} SE)")
    print("VERDICT:", "ACCEPT" if d.mean() > se else "REJECT (<1 SE)")


if __name__ == "__main__":
    main()
