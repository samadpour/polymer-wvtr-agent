"""Load the curated WVTR dataset and define formulation and polymer-family groups.

Each row is one measurement: up to four repeat units (p-SMILES, `*` marks the two
attachment points) with weight fractions, the test temperature and relative humidity,
and the thickness-normalised water vapour transmission rate in g mm / (m^2 day).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
N_COMP = 4


def canon(smiles):
    """Canonical SMILES, or None if the string does not parse."""
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None


def components(row):
    """[(canonical_smiles, weight), ...] for one dataset row, weights normalised to 1."""
    comps = []
    for k in range(1, N_COMP + 1):
        s = canon(row.get(f"smiles_{k}"))
        if s is not None:
            comps.append((s, float(row.get(f"w_{k}", 1.0) or 1.0)))
    total = sum(w for _, w in comps) or 1.0
    return [(s, w / total) for s, w in comps]


def formulation_id(comps):
    """Order-independent text key: same units and weights give the same key."""
    return " + ".join(f"{w:.3f}x{s}" for s, w in sorted(comps))


def unit_formula(smiles):
    """Molecular formula of a repeat unit with the attachment points capped by H.

    Two SMILES for the same polymer written from different starting atoms
    (a 'frame shift') give the same formula, so this key groups them together.
    """
    mol = Chem.MolFromSmiles(smiles)
    capped = Chem.ReplaceSubstructs(mol, Chem.MolFromSmarts("[#0]"),
                                    Chem.MolFromSmiles("[H]"), replaceAll=True)[0]
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        return smiles
    return CalcMolFormula(capped)


def family_id(comps):
    """Polymer family = formula of the component with the largest weight fraction."""
    s, _ = max(comps, key=lambda c: c[1])
    return unit_formula(s)


def load_dataset(path=None):
    """Return the dataset with parsed components, group keys and log10 WVTR."""
    df = pd.read_csv(path or DATA_DIR / "wvtr_dataset.csv")
    df = df[df["wvtr_g_mm_m2_day"] > 0].reset_index(drop=True)
    df["components"] = [components(r) for _, r in df.iterrows()]
    df = df[df["components"].map(len) > 0].reset_index(drop=True)
    df["formulation"] = df["components"].map(formulation_id)
    df["family"] = df["components"].map(family_id)
    df["log_wvtr"] = np.log10(df["wvtr_g_mm_m2_day"])
    return df


def load_pool(path=None):
    """Unlabelled PI1M candidate polymers (single repeat unit) with SA score."""
    pool = pd.read_csv(path or DATA_DIR / "pi1m_pool.csv")
    pool["smiles"] = pool["smiles"].map(canon)
    return pool.dropna(subset=["smiles"]).reset_index(drop=True)
