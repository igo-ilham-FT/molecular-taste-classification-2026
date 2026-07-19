"""Chemistry-informed SMARTS features targeting the umami class (REJECTED, see README).

Human T1R1/T1R3 is activated by L-glutamate, with 5'-ribonucleotides (IMP/GMP) binding
an adjacent synergist site. A neat discriminator falls out of the data: among
5'-ribonucleotides, a 6-OXOpurine base (hypoxanthine/guanine -> IMP/GMP) is umami,
while a 6-AMINOpurine base (adenine -> adenosine) is sweet. `is_oxopurine_nucleotide`
flags 16 train molecules, 14 umami (precision 0.875, ~174x enriched over base rate).

Despite that, adding these features gave no CV improvement (macro -0.0002 +/- 0.0017
under 5x5 RepeatedStratifiedKFold): count-Morgan + Avalon already encode the same
substructures, so the hand-built features are redundant. Kept as a documented result.
"""
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import read_split  # noqa: E402

RDLogger.DisableLog("rdApp.*")

_SMARTS = {
    "phosphate": "[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]",
    "ribose": "[CX4]1O[CX4][CX4](O)[CX4]1O",
    "arom_CO": "[cX3]=[OX1]",
    "arom_CS": "[cX3]=[SX1]",
    "arom_lactam": "[cX3](=[OX1])[nX3H1]",
    "arom_NH2": "[NX3H2][cX3]",
    "nucleotide_5p": "[n]-[CX4]1O[CX4]([CX4][OX2][PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-])[CX4](O)[CX4]1O",
    "nucleoside": "[n]-[CX4]1O[CX4]([CX4][OX2H1,OX2])[CX4](O)[CX4]1O",
    "alpha_amino_acid": "[NX3;H2,H1;!$(N-C=O)][CX4;H1,H2][CX3](=O)[OX2H1,OX1-]",
    "glutamyl_residue": "[NX3][CX4]([CX3]=O)[CH2][CH2][CX3](=O)[OX2H1,OX1-]",
    "aspartyl_residue": "[NX3][CX4]([CX3]=O)[CH2][CX3](=O)[OX2H1,OX1-]",
    "peptide_bond": "[NX3H1][CX3](=O)[CX4]",
    "amide": "[NX3][CX3](=O)",
    "carboxylate": "[CX3](=O)[OX2H1,OX1-]",
    "quat_N": "[NX4+]",
}
PATTS = {k: Chem.MolFromSmarts(v) for k, v in _SMARTS.items()}

FEATURE_NAMES = [
    "has_phosphate", "has_ribose", "is_5p_ribonucleotide",
    "is_oxopurine_nucleotide", "is_aminopurine_nucleotide", "is_nucleoside",
    "has_arom_lactam", "has_arom_NH2", "has_alpha_amino_acid",
    "has_glutamyl_residue", "has_aspartyl_residue", "is_acidic_amino_acid",
    "n_peptide_bonds", "n_amide", "n_carboxylate", "is_dicarboxylic",
    "n_pos_charge", "n_neg_charge", "is_zwitterion", "has_quat_N", "mol_charge",
    "heavy_atoms",
]


def _n(mol, key):
    return len(mol.GetSubstructMatches(PATTS[key]))


def featurize_mol(mol):
    if mol is None:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    has_phos, has_rib = _n(mol, "phosphate") > 0, _n(mol, "ribose") > 0
    is_nt = _n(mol, "nucleotide_5p") > 0
    is_nucleoside = _n(mol, "nucleoside") > 0
    oxo_base = _n(mol, "arom_CO") > 0 or _n(mol, "arom_CS") > 0
    lactam = _n(mol, "arom_lactam") > 0
    arom_nh2 = _n(mol, "arom_NH2") > 0
    has_aa = _n(mol, "alpha_amino_acid") > 0
    is_glu, is_asp = _n(mol, "glutamyl_residue") > 0, _n(mol, "aspartyl_residue") > 0
    n_pep, n_amide, n_coo = _n(mol, "peptide_bond"), _n(mol, "amide"), _n(mol, "carboxylate")
    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
    n_pos = sum(c > 0 for c in charges)
    n_neg = sum(c < 0 for c in charges)
    return np.array([
        float(has_phos), float(has_rib), float(is_nt),
        float(is_nt and oxo_base), float(is_nt and not oxo_base), float(is_nucleoside),
        float(lactam), float(arom_nh2), float(has_aa),
        float(is_glu), float(is_asp), float(is_glu or is_asp),
        float(n_pep), float(n_amide), float(n_coo), float(n_coo >= 2),
        float(n_pos), float(n_neg), float(n_pos > 0 and n_neg > 0),
        float(_n(mol, "quat_N") > 0), float(sum(charges)), float(mol.GetNumHeavyAtoms()),
    ], dtype=np.float32)


def featurize(smiles_list):
    return np.vstack([featurize_mol(Chem.MolFromSmiles(s)) for s in smiles_list])


if __name__ == "__main__":
    import pandas as pd

    train = read_split("train")
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    F = featurize(train["canonicalized_smiles"].tolist())
    n_um = int((train.taste == "umami").sum())
    base = n_um / len(train)
    print("=== umami enrichment across train (base rate {:.3%}) ===".format(base))
    for name in ("is_5p_ribonucleotide", "is_oxopurine_nucleotide", "is_aminopurine_nucleotide",
                 "has_glutamyl_residue", "has_alpha_amino_acid"):
        hit = F[:, idx[name]] > 0
        if hit.sum() == 0:
            print(f"  {name:26s}: never fires"); continue
        vc = train.loc[hit, "taste"].value_counts()
        prec = vc.get("umami", 0) / hit.sum()
        print(f"  {name:26s}: {hit.sum():5d}x | umami prec {prec:.3f} | {prec/base:6.1f}x | {dict(vc)}")
