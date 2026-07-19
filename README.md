# Molecular Taste Classification

Predict a molecule's taste — **sweet, bitter, sour, umami, or undefined** — from its SMILES
structure. Built for the [TasteBench Kaggle competition](https://www.kaggle.com/competitions/molecular-taste-classification-2026)
on the public [FartDB](https://github.com/fart-lab/fart) dataset.

**Best score: 0.868 macro-F1** on the public leaderboard (see the note below before reading too much into it).

## Results

| Model | Macro-F1 |
|---|---|
| Always predict "sweet" | ~0.17 |
| Published FART benchmark (a fine-tuned transformer) | 0.796 |
| LightGBM on Morgan + descriptors | 0.791 |
| + richer fingerprints | 0.816 |
| **+ tuned LightGBM/ExtraTrees blend, bagged** | **0.868** |

> **A note on that 0.868.** The test set has only **6 umami molecules**, and the metric
> weights all five classes equally — so a handful of umami predictions swing the score by
> ±0.04 on luck alone. Cross-validation says this model is really worth about **0.83**;
> the 0.868 is a good run, not a repeatable guarantee. Treat leaderboard jumps under ~0.04
> as noise.

## How it works

1. **Features** — count-Morgan fingerprints (radius 2 and 3) + Avalon fingerprint + RDKit
   descriptors.
2. **Model** — a tuned LightGBM soft-voted with ExtraTrees, each averaged over 5 seeds.
3. **Umami** — the rarest class (only 53 of ~12,800 training molecules). Its decision
   threshold is picked by simulating the 6-umami test set rather than optimizing on the
   training mix.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python build_features.py          # build cached features (~10 min, one-time)
python train_predict.py           # -> submissions/submission_final.csv
```

`tune.py` re-runs the hyperparameter search, but the tuned params are already committed,
so you can skip it.

## What didn't work

Most "obvious" improvements looked good on a single cross-validation split and then
vanished under repeated validation. Kept in `experiments/` as documented dead ends:

- **Hand-built umami chemistry features** — chemically correct, but the fingerprints
  already capture the same information.
- **ChemBERTa embeddings** — a transformer makes the *same* mistakes as the fingerprint
  model, so blending doesn't help.
- **Tanimoto k-NN blending** — a mirage that disappeared under repeated validation.

The lesson: four of the five classes are already at the dataset's ceiling, and the
`undefined` class is a catch-all that no model can cleanly separate.

## Layout

```
build_features.py     SMILES -> cached features
tune.py               hyperparameter search
train_predict.py      train the final model, write the submission
common.py             shared paths and data loading
best_lgbm_rich.json   tuned model settings
data/                 train / val / test CSVs
submissions/          leaderboard submissions
experiments/          documented things that didn't work
```

## Data

Taste labels come from **FartDB** (Lang et al., *A chemical language model for molecular
taste prediction*, npj Science of Food, 2025 — <https://github.com/fart-lab/fart>) and
remain subject to that project's terms.
