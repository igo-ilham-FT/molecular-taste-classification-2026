"""Compute and cache every molecular feature block used by the pipeline.

Run this once before tuning / training. It populates feature_cache/ with, per split:
  - {split}_desc.npy         full RDKit descriptor set (~210 columns)
  - {split}_morgan2048.npy   binary Morgan r2 (for the Tanimoto k-NN experiment)
  - {split}_y.npy            labels (train / val only)
  - rich/{split}.npz         count-Morgan r2, count-Morgan r3, Avalon (the 'rich' stack)
plus desc_col_means.npy (train column means, for imputing non-finite descriptors).
"""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, rdMolDescriptors

from common import CACHE_DIR, RICH_DIR, SPLITS, read_split

RDLogger.DisableLog("rdApp.*")

DESC = Descriptors._descList  # list of (name, fn)


def base_features(smiles):
    n = len(smiles)
    desc = np.full((n, len(DESC)), np.nan, dtype=np.float32)
    morgan = np.zeros((n, 2048), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for j, (_, fn) in enumerate(DESC):
            try:
                desc[i, j] = fn(mol)
            except Exception:
                desc[i, j] = np.nan
        for bit in rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048).GetOnBits():
            morgan[i, bit] = 1
    return desc, morgan


def rich_features(smiles):
    n = len(smiles)
    cm2 = np.zeros((n, 2048), dtype=np.float32)
    cm3 = np.zeros((n, 2048), dtype=np.float32)
    av = np.zeros((n, 1024), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for arr, fp in ((cm2, rdMolDescriptors.GetHashedMorganFingerprint(mol, 2, nBits=2048)),
                        (cm3, rdMolDescriptors.GetHashedMorganFingerprint(mol, 3, nBits=2048))):
            for k, v in fp.GetNonzeroElements().items():
                arr[i, k] = v
        for bit in pyAvalonTools.GetAvalonFP(mol, 1024).GetOnBits():
            av[i, bit] = 1
    return cm2, cm3, av


def main():
    CACHE_DIR.mkdir(exist_ok=True)
    RICH_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        df = read_split(split)
        smiles = df["canonicalized_smiles"].tolist()
        print(f"[{split}] {len(smiles)} molecules: base features...", flush=True)
        desc, morgan = base_features(smiles)
        np.save(CACHE_DIR / f"{split}_desc.npy", desc)
        np.save(CACHE_DIR / f"{split}_morgan2048.npy", morgan)
        if "taste" in df.columns:
            np.save(CACHE_DIR / f"{split}_y.npy", df["taste"].to_numpy())

        print(f"[{split}] rich features (count-Morgan r2/r3 + Avalon)...", flush=True)
        cm2, cm3, av = rich_features(smiles)
        np.savez_compressed(RICH_DIR / f"{split}.npz", cm2=cm2, cm3=cm3, av=av)
        print(f"[{split}] done.", flush=True)

    means = np.nanmean(np.load(CACHE_DIR / "train_desc.npy"), axis=0)
    np.save(CACHE_DIR / "desc_col_means.npy", means)
    print("\nAll features cached in feature_cache/.")


if __name__ == "__main__":
    main()
