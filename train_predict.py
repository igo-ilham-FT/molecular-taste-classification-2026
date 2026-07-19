"""Train the final model and write submissions/submission_final.csv.

Model (everything that survived honest RepeatedStratifiedKFold validation):
  - features: count-Morgan r2 + r3 + Avalon + RDKit descriptors
  - estimator: Optuna-tuned LightGBM soft-voted (0.8) with ExtraTrees (0.2)
  - bagging: 5 seeds each, averaged, to stabilise the umami decision
  - decision: umami threshold chosen to maximise EXPECTED test macro F1 (6 umami in test)

Leaderboard: 0.86753 (macro F1). See README for the full result table and the
levers that were tried and rejected.
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

from common import (N_TEST_UMAMI, PARAMS_FILE, SUB_DIR, load_cache, load_labeled_xy,
                    load_rich, read_split)

SEEDS = [42, 7, 123, 2024, 99]
W_LGBM = 0.8  # LightGBM weight in the soft vote; ExtraTrees supplies within-family diversity


def bagged_proba(ModelClass, kw, X_tr, y_tr, X_te, classes):
    """Average predict_proba over SEEDS, aligning columns to `classes`."""
    acc = np.zeros((len(X_te), len(classes)))
    for seed in SEEDS:
        model = ModelClass(**{**kw, "random_state": seed}).fit(X_tr, y_tr)
        idx = [list(model.classes_).index(c) for c in classes]
        acc += model.predict_proba(X_te)[:, idx]
    return acc / len(SEEDS)


def blended(lgbm_kw, et_kw, X_tr, y_tr, X_te, classes):
    pl = bagged_proba(LGBMClassifier, lgbm_kw, X_tr, y_tr, X_te, classes)
    pe = bagged_proba(ExtraTreesClassifier, et_kw, X_tr, y_tr, X_te, classes)
    return W_LGBM * pl + (1 - W_LGBM) * pe


def expected_test_macro(recall, n_fp_oof, n_oof, nonumami_sum, rng, nsim=60_000):
    """Simulate macro F1 on a 2,254-row test set with 6 umami, given OOF umami stats."""
    lam = max(n_fp_oof * 2254 / n_oof, 1e-9)
    tp = rng.binomial(N_TEST_UMAMI, min(recall, 1.0), nsim)
    fp = rng.poisson(lam, nsim)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / N_TEST_UMAMI
    uf1 = np.where(tp > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0.0)
    macro = (nonumami_sum + uf1) / 5
    return macro.mean(), (macro >= 0.85).mean()


def choose_umami_threshold(oof, y, classes, ui):
    """Pick the umami probability threshold that maximises expected test macro F1."""
    argmax_pred = classes[oof.argmax(1)]
    is_um = y == "umami"
    labels4 = [c for c in classes if c != "umami"]
    rng = np.random.default_rng(0)
    print(f"{'thr':>6} {'TP':>4} {'FP':>4} {'recall':>7} | {'E[macro]':>9} {'P>=.85':>7}")
    best = (1.01, -1.0)
    for thr in [1.01, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05]:
        pred = argmax_pred.copy()
        if thr <= 1.0:
            pred[oof[:, ui] >= thr] = "umami"
        tp = int(((pred == "umami") & is_um).sum())
        fp = int(((pred == "umami") & ~is_um).sum())
        ns = f1_score(y, pred, average=None, labels=labels4).sum()
        em, p85 = expected_test_macro(tp / is_um.sum(), fp, len(y), ns, rng)
        print(f"{'argmax' if thr > 1 else format(thr, '.2f'):>6} {tp:>4} {fp:>4} {tp/is_um.sum():>7.3f} | {em:>9.4f} {p85*100:>6.1f}%")
        if em > best[1]:
            best = (thr, em)
    return best


def main():
    means = load_cache("desc_col_means")
    X, y = load_labeled_xy(lambda s: load_rich(s, means))
    X_test = load_rich("test", means)
    classes = np.unique(y)
    ui = list(classes).index("umami")
    print(f"train {X.shape}, test {X_test.shape}, umami={int((y == 'umami').sum())}")

    with open(PARAMS_FILE) as f:
        lgbm_kw = {**json.load(f), "n_jobs": -1, "verbose": -1}
    et_kw = dict(n_estimators=800, class_weight="balanced_subsample", n_jobs=-1)

    print("\nBuilding bagged OOF probabilities for the decision rule...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((len(y), len(classes)))
    for k, (tr, te) in enumerate(skf.split(X, y)):
        oof[te] = blended(lgbm_kw, et_kw, X[tr], y[tr], X[te], classes)
        print(f"  fold {k + 1}/5 done", flush=True)

    print(f"\nOOF macro F1 (argmax) = {f1_score(y, classes[oof.argmax(1)], average='macro'):.4f}")
    print(classification_report(y, classes[oof.argmax(1)], zero_division=0, digits=3))

    print("Umami threshold sweep (expected test macro F1):")
    best_thr, best_em = choose_umami_threshold(oof, y, classes, ui)
    print(f"-> umami threshold {'argmax' if best_thr > 1 else best_thr}: E[macro]={best_em:.4f}")

    print("\nFitting bagged models on all labeled data...", flush=True)
    ptest = blended(lgbm_kw, et_kw, X, y, X_test, classes)
    test_pred = classes[ptest.argmax(1)]
    if best_thr <= 1.0:
        test_pred[ptest[:, ui] >= best_thr] = "umami"

    SUB_DIR.mkdir(exist_ok=True)
    out = SUB_DIR / "submission_final.csv"
    pd.DataFrame({"id": read_split("test")["id"], "taste": test_pred}).to_csv(out, index=False)
    print(f"\nWrote {out}")
    print(pd.Series(test_pred).value_counts())


if __name__ == "__main__":
    main()
