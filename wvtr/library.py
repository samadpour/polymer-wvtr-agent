"""Common polymers by name, so an agent does not have to write p-SMILES itself.

Each entry: list of (repeat-unit p-SMILES, weight fraction). Copolymer and blend
compositions are typical commercial values, not grade-specific.
"""
E, VA, VOH = "*CC*", "*CC(*)OC(C)=O", "*CC(*)O"
TFE, CTFE = "*C(F)(F)C(F)(F)*", "*C(F)(Cl)C(F)(F)*"

POLYMERS = {
    "PE":     ("polyethylene (LDPE/HDPE)", [(E, 1.0)]),
    "PP":     ("polypropylene", [("*CC(*)C", 1.0)]),
    "PIB":    ("polyisobutylene", [("*CC(*)(C)C", 1.0)]),
    "BUTYL":  ("butyl rubber (isobutylene-isoprene 98/2)", [("*CC(*)(C)C", 0.98), ("*CC(C)=CC*", 0.02)]),
    "EVA":    ("ethylene-vinyl acetate, 28 wt% VA (PV encapsulant)", [(E, 0.72), (VA, 0.28)]),
    "POE":    ("polyolefin elastomer, ethylene-octene", [(E, 0.75), ("*CC(*)CCCCCC", 0.25)]),
    "EVOH":   ("ethylene-vinyl alcohol, 32 mol% ethylene", [(E, 0.23), (VOH, 0.77)]),
    "PVOH":   ("polyvinyl alcohol", [(VOH, 1.0)]),
    "PVC":    ("polyvinyl chloride", [("*CC(*)Cl", 1.0)]),
    "PVDC":   ("polyvinylidene chloride copolymer (Saran type)", [("*CC(*)(Cl)Cl", 0.88), ("*CC(*)Cl", 0.12)]),
    "PS":     ("polystyrene", [("*CC(*)c1ccccc1", 1.0)]),
    "PMMA":   ("poly(methyl methacrylate)", [("*CC(*)(C)C(=O)OC", 1.0)]),
    "PET":    ("poly(ethylene terephthalate)", [("*OCCOC(=O)c1ccc(cc1)C(=O)*", 1.0)]),
    "PEN":    ("poly(ethylene naphthalate)", [("*OCCOC(=O)c1ccc2cc(ccc2c1)C(=O)*", 1.0)]),
    "PC":     ("bisphenol-A polycarbonate", [("*Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)*", 1.0)]),
    "PA6":    ("nylon 6", [("*NCCCCCC(*)=O", 1.0)]),
    "PVB":    ("polyvinyl butyral", [("*CC1CC(*)OC(CCC)O1", 1.0)]),
    "PTFE":   ("polytetrafluoroethylene", [(TFE, 1.0)]),
    "ETFE":   ("ethylene-tetrafluoroethylene", [(E, 0.22), (TFE, 0.78)]),
    "PCTFE":  ("polychlorotrifluoroethylene (Aclar)", [(CTFE, 1.0)]),
    "ECTFE":  ("ethylene-chlorotrifluoroethylene (Halar)", [(E, 0.19), (CTFE, 0.81)]),
    "PVF":    ("polyvinyl fluoride (Tedlar)", [("*CC(*)F", 1.0)]),
    "PVDF":   ("polyvinylidene fluoride", [("*CC(*)(F)F", 1.0)]),
    "PDMS":   ("silicone, polydimethylsiloxane", [("*O[Si](*)(C)C", 1.0)]),
    "TPU":    ("thermoplastic polyurethane, polyether type", [("*OCCCCOC(=O)Nc1ccc(cc1)Cc1ccc(cc1)NC(*)=O", 0.4), ("*OCCCC*", 0.6)]),
    "PI":     ("polyimide, Kapton type (PMDA-ODA)", [("*c1ccc(Oc2ccc(N3C(=O)c4cc5c(cc4C3=O)C(=O)N(*)C5=O)cc2)cc1", 1.0)]),
    "COC":    ("cyclic olefin copolymer (ethylene-norbornene)", [(E, 0.3), ("*C1C2CCC(C2)C1*", 0.7)]),
    "PLA":    ("polylactic acid", [("*OC(C)C(*)=O", 1.0)]),
    "PCL":    ("polycaprolactone", [("*CCCCCC(=O)O*", 1.0)]),
    "PBS":    ("poly(butylene succinate)", [("*OCCCCOC(=O)CCC(*)=O", 1.0)]),
}

ALIASES = {"POLYETHYLENE": "PE", "LDPE": "PE", "HDPE": "PE", "LLDPE": "PE", "POLYPROPYLENE": "PP",
           "BOPP": "PP", "POLYISOBUTYLENE": "PIB", "BUTYL RUBBER": "BUTYL", "IIR": "BUTYL",
           "SARAN": "PVDC", "ACLAR": "PCTFE", "HALAR": "ECTFE", "TEDLAR": "PVF", "KAPTON": "PI",
           "SILICONE": "PDMS", "POLYOLEFIN ELASTOMER": "POE", "NYLON 6": "PA6", "NYLON": "PA6",
           "MYLAR": "PET", "POLYSTYRENE": "PS", "POLYCARBONATE": "PC", "TOPAS": "COC"}


def lookup(name):
    """Return (key, description, components) for a polymer name, or None."""
    key = str(name).strip().upper()
    key = ALIASES.get(key, key)
    if key in POLYMERS:
        desc, comps = POLYMERS[key]
        return key, desc, comps
    return None


def names():
    return {k: v[0] for k, v in POLYMERS.items()}
