"""Extract frozen ChemBERTa embeddings -> feature_cache/chemberta/{split}.npy.

Prerequisite for eval_chemberta.py. Requires torch + transformers (see requirements.txt,
the [experiments] extras). Mean-pools the last hidden state of DeepChem/ChemBERTa-77M-MTR.
"""
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CACHE_DIR, SPLITS, read_split  # noqa: E402

MODEL = "DeepChem/ChemBERTa-77M-MTR"
OUT = CACHE_DIR / "chemberta"


@torch.no_grad()
def embed(smiles, tok, model, batch_size=64, max_len=256):
    vecs = []
    for i in range(0, len(smiles), batch_size):
        enc = tok(smiles[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(vecs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    for split in SPLITS:
        f = OUT / f"{split}.npy"
        if f.exists():
            print(f"{split}: cached"); continue
        df = read_split(split)
        print(f"{split}: embedding {len(df)} molecules...", flush=True)
        np.save(f, embed(df["canonicalized_smiles"].tolist(), tok, model))


if __name__ == "__main__":
    main()
