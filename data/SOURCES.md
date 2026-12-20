# Data sources

`wvtr_dataset.csv` holds 463 measurements of thickness-normalised water vapour
transmission rate (WVTR, g mm m⁻² day⁻¹). Each row gives up to four repeat units
(p-SMILES, `*` = attachment points) with weight fractions, the test temperature
(`T_C`) and relative humidity (`RH_pct`). The `origin`, `method`, `reference` and
`notes` columns say where each value comes from and how it was obtained.

| origin | rows | what |
|---|---|---|
| original curation (M. Samadpour) | 257 | Literature, handbook and datasheet values curated earlier; 7 repeat-unit SMILES corrected (PET, PBT, Kapton, Upilex R, two polyurethanes, one polyimide) |
| McKeen 2017 (extracted) | 70 | L. W. McKeen, *Permeability Properties of Plastics and Elastomers*, 4th ed., Elsevier, 2017 (tables and digitised figures) |
| handbooks/papers (extracted) | 127 | J. Brandrup, E. H. Immergut, E. A. Grulke (eds.), *Polymer Handbook*, 4th ed., Wiley, 1999, Pauly, "Permeability and diffusion data", Table 1; J. Comyn (ed.), *Polymer Permeability*, Elsevier, 1985 (Rogers, Table 3; Ashley, Table 9); R. L. Shogren, *J. Environ. Polym. Degrad.* 5 (1997) 91; Zhang et al., *Polymers* 9 (2017) 677; AdvanSix Capran 1200 datasheet; Plastics Design Library permeability tables; *npj Flexible Electronics* 10 (2026) 42, Table 1 |
| papers/patents (web) | 9 | RadTech 2012 (Sartomer); US 8399270; US 6818819; US 10815039; US 12420104 |

## How values were made comparable

- Areal rates (g m⁻² day⁻¹) × thickness (mm) → g mm m⁻² day⁻¹.
- Permeability coefficients for water given in gas units were converted at the stated
  temperature, with RH assumed 90 % where the source gives none:
  WVTR = P [cm³(STP) mm m⁻² day⁻¹ atm⁻¹] × 18.015/22414 × p_sat(T) [atm] × RH/100,
  with p_sat from the Buck equation. Checked against sources that give both units
  (PC, LDPE, PFA agree within about 20 %).
- Polymer Handbook P (×10¹³ cm³ cm cm⁻² s⁻¹ Pa⁻¹) × 87.5 = cm³ mm m⁻² day⁻¹ atm⁻¹
  (factor printed in the Handbook).
- Repeats with identical composition, T and RH (thickness series, grades of the same
  composition) are averaged in log10 (`n_averaged`).
- Values equal (within 3 %) to an existing row at the same T and RH were dropped as duplicates.

## Known limitations

- Commercial grades: comonomer contents are often not published; typical values were
  used and marked `smiles_confidence = low`.
- `method = assumed_conditions`: the source gives no T/RH; 38 °C / 90 % assumed.
- `method = low_confidence`: non-standard method or a value inconsistent with other sources.
- Some materials appear with two different SMILES (one from each curation round). The
  family-grouped cross-validation in `run_benchmark.py` keeps such pairs on the same side
  of the split, so they do not inflate the reported accuracy.

`pi1m_pool.csv`: 10,000 hypothetical polymers sampled from PI1M
(R. Ma, T. Luo, *J. Chem. Inf. Model.* 60 (2020) 4684) with synthetic-accessibility scores.
