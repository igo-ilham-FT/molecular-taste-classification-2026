"""ChemBERTa go/no-go (RESULT: no-go).

The question is not "is ChemBERTa as good as the LGBM?" (it is not: macro 0.776 vs
0.825) but "does it make DIFFERENT mistakes?" -- decorrelated errors are what make a
blend help. They are not: ChemBERTa's errors are ~7.9x MORE correlated with the LGBM
than independence would predict, and the best blend buys only +0.0013 macro F1.

Run experiments/chemberta_embed.py first to populate feature_cache/chemberta/.
"""
import json
import os
import sys

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CACHE_DIR, PARAMS_FILE, dedupe_majority, load_cache, load_rich, read_split  # noqa: E402


def main():
    means = load_cache("desc_col_means")
    keep, y_tr = dedupe_majority(read_split("train"))
    y = np.concatenate([y_tr, load_cache("val_y")])
    classes = np.unique(y)

    X_rich = np.vstack([load_rich("train", means)[keep], load_rich("val", means)]).astype(np.float32)
    cb = lambda s: np.load(CACHE_DIR / "chemberta" / f"{s}.npy")
    X_cb = np.vstack([cb("train")[keep], cb("val")]).astype(np.float32)
    print(f"rich {X_rich.shape}  chemberta {X_cb.shape}")

    with open(PARAMS_FILE) as f:
        mp = {**json.load(f), "n_jobs": -1, "random_state": 42, "verbose": -1}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    p_rich = cross_val_predict(LGBMClassifier(**mp), X_rich, y, cv=skf, method="predict_proba", n_jobs=1)
    p_cb = cross_val_predict(LGBMClassifier(**mp), X_cb, y, cv=skf, method="predict_proba", n_jobs=1)
    pred_r, pred_c = classes[p_rich.argmax(1)], classes[p_cb.argmax(1)]

    print(f"\nrich  macro F1 = {f1_score(y, pred_r, average='macro'):.4f}")
    print(f"cbert macro F1 = {f1_score(y, pred_c, average='macro'):.4f}")

    err_r, err_c = pred_r != y, pred_c != y
    both = int((err_r & err_c).sum())
    exp = err_r.mean() * err_c.mean() * len(y)
    print(f"\nboth wrong: {both}  vs {exp:.0f} expected if independent  (ratio {both/exp:.2f}; >1 = correlated)")

    best = max((w, f1_score(y, classes[(w * p_rich + (1 - w) * p_cb).argmax(1)], average="macro"))
               for w in np.arange(0, 1.01, 0.1))
    print(f"best blend macro F1 = {best[1]:.4f} at w_rich={best[0]:.1f}  (rich alone {f1_score(y, pred_r, average='macro'):.4f})")


if __name__ == "__main__":
    main()
