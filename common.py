"""Shared paths, data loading, and feature helpers for the taste-classification pipeline.

Every script imports from here so there is a single source of truth for where data
lives, how duplicate SMILES are resolved, and how the cached feature blocks are stacked.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "feature_cache"
RICH_DIR = CACHE_DIR / "rich"
PARAMS_FILE = ROOT / "best_lgbm_rich.json"
SUB_DIR = ROOT / "submissions"

SPLITS = ("train", "val", "test")
CLASSES = ("bitter", "sour", "sweet", "umami", "undefined")
N_TEST_UMAMI = 6  # stated in the competition description; used by the umami decision rule


def read_split(name):
    """Load one of the raw CSV splits (train / val / test / sample_submission)."""
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def load_cache(name):
    """Load a cached numpy array by basename from feature_cache/ (no extension)."""
    return np.load(CACHE_DIR / f"{name}.npy", allow_pickle=True)


def clean_desc(desc, means):
    """Replace non-finite RDKit descriptor entries with per-column train means and clip."""
    d = desc.copy()
    inds = np.where(~np.isfinite(d))
    d[inds] = np.take(means, inds[1])
    return np.clip(d, -1e6, 1e6)


def dedupe_majority(df):
    """Collapse duplicate SMILES to one row (positional index) + resolved label.

    NOTE: in this dataset near-all duplicate SMILES appear exactly twice, so the
    `counts[0] > counts[1]` majority test never fires -- in practice this drops every
    group whose two rows disagree (402 groups; 53 train umami -> 37). That behaviour was
    validated as optimal: injecting the ambiguous rows into training (any tie-break)
    only lowered CV macro F1, because those SMILES carry self-contradictory labels.
    """
    keep, labels = [], []
    for _, grp in df.groupby("canonicalized_smiles", sort=False):
        counts = grp["taste"].value_counts()
        if len(grp) == 1 or len(counts) == 1 or counts.iloc[0] > counts.iloc[1]:
            keep.append(grp.index[0])
            labels.append(grp["taste"].iloc[0] if len(grp) == 1 else counts.index[0])
    return np.array(keep), np.array(labels)


def load_rich(split, means):
    """The 'rich' feature stack: count-Morgan r2 + r3 + Avalon + RDKit descriptors.

    Requires build_features.py to have populated feature_cache/ first.
    """
    z = np.load(RICH_DIR / f"{split}.npz")
    desc = clean_desc(load_cache(f"{split}_desc"), means)
    return np.hstack([z["cm2"], z["cm3"], z["av"], desc]).astype(np.float32)


def load_labeled_xy(feature_fn):
    """Build the combined, deduplicated (train + val) design matrix and labels.

    `feature_fn(split)` returns the per-split feature matrix (in raw row order); the
    train side is indexed by the dedup keep-mask, then stacked on top of val.
    Returns (X_all, y_all).
    """
    keep, y_tr = dedupe_majority(read_split("train"))
    X = np.vstack([feature_fn("train")[keep], feature_fn("val")]).astype(np.float32)
    y = np.concatenate([y_tr, load_cache("val_y")])
    return X, y
