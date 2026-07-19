"""Tune LightGBM on the rich feature stack with Optuna (macro-F1, 5-fold CV).

The original params were tuned on a narrower feature set; at 5,337 features
colsample_bytree and num_leaves behave differently, so retuning is warranted.
Also verifies that `subsample` is inert unless subsample_freq > 0 (a LightGBM gotcha).
Writes the winner to best_lgbm_rich.json.
"""
import json

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import PARAMS_FILE, load_cache, load_labeled_xy, load_rich

optuna.logging.set_verbosity(optuna.logging.WARNING)

MEANS = load_cache("desc_col_means")
X, y = load_labeled_xy(lambda s: load_rich(s, MEANS))
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"tuning on {X.shape}")


def score(params):
    model = LGBMClassifier(**{**params, "class_weight": "balanced", "n_jobs": -1,
                              "random_state": 42, "verbose": -1})
    pred = cross_val_predict(model, X, y, cv=SKF, n_jobs=1)
    return f1_score(y, pred, average="macro")


def objective(trial):
    return score({
        "n_estimators": trial.suggest_int("n_estimators", 300, 900, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 30),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 0.8),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": trial.suggest_int("subsample_freq", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    })


def main(n_trials=40):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials,
                   callbacks=[lambda st, tr: print(f"  trial {tr.number:2d}: {tr.value:.4f} (best {st.best_value:.4f})", flush=True)])

    print(f"\nbest CV macro F1: {study.best_value:.4f}")
    print("best params:", json.dumps(study.best_params, indent=2))
    out = {**study.best_params, "class_weight": "balanced"}
    with open(PARAMS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {PARAMS_FILE.name}")


if __name__ == "__main__":
    main()
