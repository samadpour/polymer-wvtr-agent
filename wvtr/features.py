"""Turn a (multi-component) polymer and its test conditions into a feature vector.

Features = weight-averaged RDKit 2D descriptors of the repeat units
(attachment points capped with H) + test conditions:
T, 1000/T (Arrhenius-like), RH, log10 RH and the number of components.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

DESC_NAMES = [name for name, _ in Descriptors._descList]
_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=None)
def unit_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    capped = Chem.ReplaceSubstructs(mol, Chem.MolFromSmarts("[#0]"),
                                    Chem.MolFromSmiles("[H]"), replaceAll=True)[0]
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        capped = mol
    values = []
    for _, func in Descriptors._descList:
        try:
            values.append(float(func(capped)))
        except Exception:
            values.append(np.nan)
    return np.array(values)


def feature_row(comps, temperature_c, rh_pct):
    x = sum(w * unit_descriptors(s) for s, w in comps)
    row = dict(zip(DESC_NAMES, x))
    row.update(T=temperature_c, invT=1000.0 / (temperature_c + 273.15), RH=rh_pct,
               logRH=np.log10(rh_pct), n_comp=len(comps))
    return row


def feature_frame(comps_list, temps, rhs):
    rows = [feature_row(c, float(t), float(h)) for c, t, h in zip(comps_list, temps, rhs)]
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


class FeatureCleaner:
    """Keep columns that are >95 % filled and not constant; fill gaps with the median."""

    def fit(self, X):
        self.columns = list(X.columns[(X.notna().mean() > 0.95) & (X.std() > 1e-9)])
        self.medians = X[self.columns].median()
        return self

    def transform(self, X):
        return X.reindex(columns=self.columns).fillna(self.medians)


def fingerprint(comps):
    """Union of Morgan fingerprints of the units (for similarity / applicability domain)."""
    fps = [_FPGEN.GetFingerprint(Chem.MolFromSmiles(s)) for s, _ in comps]
    out = fps[0]
    for f in fps[1:]:
        out = out | f
    return out
