"""Tools that an LLM agent can call. Each takes simple JSON-like inputs and returns a dict.

    predict_wvtr              WVTR of a (multi-component) polymer + uncertainty + domain check
    explain_prediction        which features push the prediction up or down (SHAP)
    search_database           measured values in the curated dataset for a repeat unit
    screen_pi1m               lowest predicted WVTR among ~10,000 PI1M polymers
    suggest_next_experiments  rank candidates by a lower confidence bound (Bayesian optimisation)
    add_measurement           add a new measurement and retrain (closes the loop)

TOOL_SCHEMAS at the bottom is the function-calling menu handed to the LLM.
"""
import numpy as np
import pandas as pd
from rdkit import DataStructs

from .data import canon, load_dataset, load_pool
from .library import lookup, names
from .features import FeatureCleaner, feature_frame, feature_row, fingerprint
from .model import fit_ensemble, predict_ensemble

IN_DOMAIN, NEAR_DOMAIN = 0.6, 0.35   # Tanimoto similarity thresholds (Morgan r=2, 2048 bits)


def _domain(sim):
    if sim >= IN_DOMAIN:
        return "inside training domain"
    if sim >= NEAR_DOMAIN:
        return "near training domain"
    return "OUTSIDE training domain - treat with caution"


SMILES_HELP = ("Use a polymer name such as {\"name\": \"PVDC\"} (call list_polymers for all names), "
                "or a repeat-unit p-SMILES with exactly two * at the chain ends, e.g. polyethylene "
                "\"*CC*\", polypropylene \"*CC(*)C\", PVDC \"*CC(*)(Cl)Cl\".")


def _parse(components):
    """Accept names, p-SMILES or mixtures; return normalised [(canonical_smiles, weight)]."""
    if isinstance(components, (str, dict)):
        components = [components]
    comps = []
    for c in components:
        if isinstance(c, str):
            name, smiles, w = c, None, 1.0
        elif isinstance(c, dict):
            name, smiles, w = c.get("name"), c.get("smiles"), c.get("weight", 1.0)
        else:
            name, smiles, w = None, c[0], c[1]
        entry = lookup(name or smiles or "")
        if entry:                                   # a known polymer name
            _, _, unit_list = entry
            comps += [(canon(s), float(w) * x) for s, x in unit_list]
            continue
        s = smiles or name
        cs = canon(s)
        n_star = str(s).count("*")
        if cs is None or n_star not in (0, 2) or (n_star == 2 and not (str(s).startswith("*") or str(s).endswith("*"))):
            raise ValueError(f"'{s}' is not a valid repeat unit. {SMILES_HELP}")
        comps.append((cs, float(w)))
    if not comps:
        raise ValueError(f"no components given. {SMILES_HELP}")
    total = sum(w for _, w in comps)
    return [(s, w / total) for s, w in comps]


def _label(comps):
    return " + ".join(f"{w:g}x{s}" for s, w in comps)


class PolymerLab:
    def __init__(self, data_path=None, pool_path=None, n_models=10, seed=0):
        self.df = load_dataset(data_path)
        self.pool = load_pool(pool_path)
        self.comps = list(self.df["components"])
        X = feature_frame(self.comps, self.df["T_C"], self.df["RH_pct"])
        self.cleaner = FeatureCleaner().fit(X)
        self.X = self.cleaner.transform(X)
        self.y = self.df["log_wvtr"].values
        self.train_fps = [fingerprint(c) for c in self.comps]
        self.n_models, self.seed = n_models, seed
        self._fit()

    def _fit(self):
        self.models = fit_ensemble(self.X.values, self.y, self.n_models, self.seed)

    def _predict(self, X):
        return predict_ensemble(self.models, self.cleaner.transform(X).values)

    def _similarity(self, comps):
        sims = DataStructs.BulkTanimotoSimilarity(fingerprint(comps), self.train_fps)
        j = int(np.argmax(sims))
        return float(sims[j]), j

    def list_polymers(self):
        return {"polymers": names(),
                "usage": "pass {\"name\": \"<key>\"} as a component in any tool, e.g. components=[{\"name\": \"PIB\"}]"}

    def _closest_measurement(self, name, temperature_C, relative_humidity):
        """Measured value of this polymer (main repeat unit alone) at the conditions closest to the request."""
        comps = _parse([{"name": name}])
        units = {s for s, _ in comps}
        main = max(comps, key=lambda c: c[1])[0]

        def closest(match):
            best = None
            for i, c in enumerate(self.comps):
                if not match(c):
                    continue
                r = self.df.loc[i]
                dist = abs(r["T_C"] - temperature_C) / 10 + abs(r["RH_pct"] - relative_humidity) / 20
                if best is None or dist < best[0]:
                    best = (dist, float(r["wvtr_g_mm_m2_day"]), float(r["T_C"]), float(r["RH_pct"]), _label(c))
            return best

        # same set of repeat units first (any composition), else same main unit (related polymer)
        best, kind = closest(lambda c: {s for s, _ in c} == units), "same polymer"
        if best is None:
            best, kind = closest(lambda c: max(c, key=lambda u: u[1])[0] == main), "related polymer (same main unit)"
        if best is None:
            return None
        return {"WVTR_g_mm_per_m2_day": float(f"{best[1]:.3g}"), "at_T_C": best[2], "at_RH_percent": best[3],
                "match": kind}

    def rank_polymers(self, temperature_C=38.0, relative_humidity=90.0, names_to_rank=None, kappa=2.0, top_n=10):
        """Rank the named polymers, pick three to test first (lower confidence bound) and summarise reliability.

        Everything a final answer needs is computed here, so even a small local model only has to
        report the result (see 'summary_for_answer').
        """
        keys = names_to_rank or list(names())
        rows = []
        for k in keys:
            try:
                r = self.predict_wvtr([{"name": k}], temperature_C, relative_humidity)
            except ValueError:
                continue
            rows.append({"name": k, "description": names().get(k, k),
                         "predicted_WVTR_g_mm_per_m2_day": r["predicted_WVTR_g_mm_per_m2_day"],
                         "log10": r["predicted_log10_WVTR"], "uncertainty_log10_SD": r["uncertainty_log10_SD"],
                         "applicability": r["applicability"],
                         "n_measurements_in_database": self.search_database_components(_parse([{"name": k}]))})
        rows.sort(key=lambda r: r["log10"])

        # three to test first: lowest prediction - kappa x uncertainty (optimism under uncertainty),
        # among credible predictions only (SD <= 0.4 log10, i.e. 95 % range narrower than ~40x)
        for r in rows:
            r["LCB_score"] = round(r["log10"] - kappa * r["uncertainty_log10_SD"], 3)
        credible = [r for r in rows if r["uncertainty_log10_SD"] <= 0.4]
        picks = sorted(credible, key=lambda r: r["LCB_score"])[:3]
        top3_pred = [r for r in credible[:3]]
        displaced = [r for r in top3_pred if r["name"] not in {p["name"] for p in picks}]
        first_tests = []
        for r in picks:
            if r["name"] in {t["name"] for t in top3_pred}:
                why = "among the three lowest predicted WVTR"
            else:
                d = displaced.pop(0) if displaced else credible[2]
                ratio = r["predicted_WVTR_g_mm_per_m2_day"] / d["predicted_WVTR_g_mm_per_m2_day"]
                how = "about the same as" if ratio < 1.5 else "somewhat worse than"
                why = (f"chosen instead of {d['name']}: predicted {how} {d['name']} "
                       f"({r['predicted_WVTR_g_mm_per_m2_day']:g} vs {d['predicted_WVTR_g_mm_per_m2_day']:g}) but less certain, "
                       f"so it has more chance of turning out better, and its test teaches the model more")
            first_tests.append({"name": r["name"], "predicted_WVTR_g_mm_per_m2_day": r["predicted_WVTR_g_mm_per_m2_day"],
                                "likely_range": [float(f"{10 ** (r['log10'] - 2 * r['uncertainty_log10_SD']):.3g}"),
                                                 float(f"{10 ** (r['log10'] + 2 * r['uncertainty_log10_SD']):.3g}")],
                                "closest_measurement": self._closest_measurement(r["name"], temperature_C, relative_humidity),
                                "why": why})

        uncertain = [r["name"] for r in rows if r["uncertainty_log10_SD"] > 0.4]
        off_domain = [r["name"] for r in rows if not r["applicability"].startswith("inside")]
        reliability = {
            "typical_error": "about a factor of 3 for polymer families in the data, about a factor of 4 for new chemistries "
                             "(grouped cross-validation, see README)",
            "very_uncertain_predictions": uncertain,
            "why_not_in_first_tests": "very uncertain predictions (SD > 0.4 log10) are left out of the first tests",
            "outside_or_near_training_domain": off_domain,
            "known_issue": "Polyisobutylene/butyl rubber is known experimentally to be an excellent barrier but is "
                           "predicted as mediocre; source data for it disagree strongly.",
            "caution": "Most data are below 40 C; 85 C predictions extrapolate the temperature trend.",
        }
        top = rows[:top_n]
        reliability["verdict"] = ("Use the ranking to choose what to test; the predicted values are screening "
                                  "estimates, not reliable numbers.")
        warnings = ("WARNINGS: these are screening estimates, not reliable values; "
                    "typical error about 3x (4x for new chemistries)"
                    + (f"; very uncertain: {', '.join(uncertain)}" if uncertain else "")
                    + ("; most data are below 40 C, so this is an extrapolation" if temperature_C > 45 else "")
                    + "; PIB/butyl rubber is predicted too high (known model weakness).")
        reliability["one_line_warnings"] = warnings
        summary = (f"At {temperature_C} C / {relative_humidity}% RH the lowest predicted WVTR (g mm/m2/day) is for "
                   + ", ".join(f"{r['name']} ({r['predicted_WVTR_g_mm_per_m2_day']:g})" for r in top[:5])
                   + ". Test first: "
                   + "; ".join(f"{t['name']} ({t['why']})" for t in first_tests)
                   + ". " + warnings)
        return {"conditions": {"T_C": temperature_C, "RH_percent": relative_humidity},
                "top_ranked_best_barrier_first": [
                    {**{k: v for k, v in r.items() if k not in ("log10", "LCB_score")},
                     "likely_range": [float(f"{10 ** (r['log10'] - 2 * r['uncertainty_log10_SD']):.3g}"),
                                      float(f"{10 ** (r['log10'] + 2 * r['uncertainty_log10_SD']):.3g}")]}
                    for r in top],
                "n_ranked": len(rows),
                "suggested_first_tests": first_tests,
                "reliability": reliability,
                "summary_for_answer": summary,
                "note": "Lower WVTR = better moisture barrier."}

    def search_database_components(self, comps):
        """Number of database rows whose main repeat unit equals this polymer's main unit."""
        main = max(comps, key=lambda c: c[1])[0]
        return int(sum(max(c, key=lambda u: u[1])[0] == main for c in self.comps))

    def predict_wvtr(self, components, temperature_C=38.0, relative_humidity=90.0):
        comps = _parse(components)
        mu, sd = self._predict(pd.DataFrame([feature_row(comps, temperature_C, relative_humidity)]))
        sim, j = self._similarity(comps)
        return {
            "predicted_log10_WVTR": round(float(mu[0]), 3),
            "predicted_WVTR_g_mm_per_m2_day": float(f"{10 ** mu[0]:.3g}"),
            "uncertainty_log10_SD": round(float(sd[0]), 3),
            "likely_range_g_mm_per_m2_day": [float(f"{10 ** (mu[0] - 2 * sd[0]):.3g}"),
                                             float(f"{10 ** (mu[0] + 2 * sd[0]):.3g}")],
            "conditions": {"T_C": temperature_C, "RH_percent": relative_humidity},
            "most_similar_training_polymer": _label(self.comps[j]),
            "similarity_to_training": round(sim, 2),
            "applicability": _domain(sim),
        }

    def explain_prediction(self, components, temperature_C=38.0, relative_humidity=90.0, top_n=6):
        import shap
        comps = _parse(components)
        x = self.cleaner.transform(pd.DataFrame([feature_row(comps, temperature_C, relative_humidity)]))
        vals = np.mean([shap.TreeExplainer(m).shap_values(x.values)[0] for m in self.models], axis=0)
        order = np.argsort(-np.abs(vals))[:top_n]
        return {"baseline_log10_WVTR": round(float(np.mean(self.y)), 3),
                "top_contributions_log10": [{"feature": x.columns[i], "value": round(float(x.iloc[0, i]), 3),
                                             "effect": round(float(vals[i]), 3)} for i in order],
                "note": "positive effect raises WVTR (worse barrier); negative lowers it"}

    def search_database(self, smiles=None, name=None, max_rows=10):
        entry = lookup(name or smiles or "")
        if entry:   # for a named copolymer, search for its main repeat unit
            targets = {canon(max(entry[2], key=lambda u: u[1])[0])}
        else:
            t = canon(smiles)
            if t is None:
                raise ValueError(f"'{smiles}' is not a valid repeat unit. {SMILES_HELP}")
            targets = {t}
        hits = []
        for i, comps in enumerate(self.comps):
            if any(s in targets for s, _ in comps):
                r = self.df.loc[i]
                hits.append({"formulation": _label(comps), "T_C": float(r["T_C"]), "RH_percent": float(r["RH_pct"]),
                             "measured_WVTR_g_mm_per_m2_day": float(r["wvtr_g_mm_m2_day"]),
                             "reference": None if pd.isna(r.get("reference")) else str(r.get("reference"))})
        return {"n_measurements": len(hits), "measurements": hits[:max_rows]}

    def screen_pi1m(self, temperature_C=38.0, relative_humidity=90.0, top_k=10, max_sa_score=4.0,
                    max_uncertainty=None, min_similarity=0.0):
        if not hasattr(self, "_pool_X"):   # computed once, then cached
            comps = [[(s, 1.0)] for s in self.pool["smiles"]]
            self._pool_X = feature_frame(comps, [38.0] * len(comps), [90.0] * len(comps))
            self._pool_sim = np.array([max(DataStructs.BulkTanimotoSimilarity(fingerprint(c), self.train_fps))
                                       for c in comps])
        X = self._pool_X.copy()
        X["T"], X["invT"] = temperature_C, 1000.0 / (temperature_C + 273.15)
        X["RH"], X["logRH"] = relative_humidity, np.log10(relative_humidity)
        mu, sd = self._predict(X)
        sa = self.pool["sa_score"].values
        notes = []
        if max_sa_score is None or max_sa_score < 2:   # SA scores run from 1 (easy) to 10 (hard)
            notes.append(f"max_sa_score={max_sa_score} would exclude almost everything; used 3.5")
            max_sa_score = 3.5
        if min_similarity is not None and min_similarity > 0.7:
            notes.append(f"min_similarity={min_similarity} is stricter than the in-domain threshold; used 0.6")
            min_similarity = 0.6
        min_similarity = min_similarity or 0.0
        ok = (sa <= max_sa_score) & (self._pool_sim >= min_similarity)
        if max_uncertainty is not None:
            ok &= sd <= max_uncertainty
        idx = np.where(ok)[0][np.argsort(mu[ok])][:top_k]
        return {"n_screened": len(mu), "n_passing_filters": int(ok.sum()), "adjustments": notes,
                "warning": "Candidates outside the training domain have unreliable predictions; "
                           "the ensemble spread does not flag this, the similarity does.",
                "candidates": [{"smiles": self.pool["smiles"][i], "predicted_log10_WVTR": round(float(mu[i]), 3),
                                "uncertainty_log10_SD": round(float(sd[i]), 3), "SA_score": round(float(sa[i]), 2),
                                "similarity_to_training": round(float(self._pool_sim[i]), 2),
                                "applicability": _domain(self._pool_sim[i])} for i in idx]}

    def suggest_next_experiments(self, candidates, temperature_C=38.0, relative_humidity=90.0,
                                 n_suggestions=3, kappa=2.0):
        # accept [[comp, ...], ...], a flat list of single components, or a list of names
        parsed = [_parse(c) for c in candidates]
        if len(parsed) < 2:
            raise ValueError("give at least two candidates, e.g. candidates=[[{\"name\": \"PIB\"}], [{\"name\": \"PVDC\"}]]")
        mu, sd = self._predict(feature_frame(parsed, [temperature_C] * len(parsed), [relative_humidity] * len(parsed)))
        score = mu - kappa * sd
        order = np.argsort(score)[:n_suggestions]
        return {"strategy": f"lower confidence bound = prediction - {kappa} x uncertainty (lower is better)",
                "suggestions": [{"candidate": _label(parsed[i]), "predicted_log10_WVTR": round(float(mu[i]), 3),
                                 "uncertainty_log10_SD": round(float(sd[i]), 3), "LCB_score": round(float(score[i]), 3),
                                 "why": ("high uncertainty: worth exploring"
                                         if sd[i] > np.median(sd) and mu[i] > np.median(mu) else "promising prediction")}
                                for i in order]}

    def add_measurement(self, components, temperature_C, relative_humidity, measured_WVTR):
        comps = _parse(components)
        row = self.cleaner.transform(pd.DataFrame([feature_row(comps, temperature_C, relative_humidity)]))
        self.X = pd.concat([self.X, row], ignore_index=True)
        self.y = np.append(self.y, np.log10(measured_WVTR))
        self.comps.append(comps)
        self.train_fps.append(fingerprint(comps))
        self._fit()
        return {"status": "added and model retrained", "n_training_rows": len(self.y)}


_COMPONENTS = {"type": "array",
               "description": "Polymer components. Easiest: a polymer name from list_polymers, e.g. [{\"name\": \"PVDC\"}]. "
                              "Or repeat-unit p-SMILES with exactly two * at the chain ends, e.g. [{\"smiles\": \"*CC*\"}]. "
                              "For blends give a weight to each component.",
               "items": {"type": "object", "properties": {"name": {"type": "string"}, "smiles": {"type": "string"},
                                                          "weight": {"type": "number"}}}}
_T = {"type": "number", "description": "Temperature in degC (default 38)"}
_RH = {"type": "number", "description": "Relative humidity in % (default 90)"}

TOOL_SCHEMAS = [
    {"name": "list_polymers", "description": "List the common polymers that can be used by name (PE, PP, PIB, EVA, PVDC, ETFE, ...).",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "rank_polymers",
     "description": "Rank all common polymers at given conditions (best moisture barrier first), suggest three to test first, "
                    "give the closest measured values and a reliability summary. Use this for 'which polymer is best / what to test'. "
                    "Its 'summary_for_answer' can be reported directly.",
     "parameters": {"type": "object", "properties": {"temperature_C": _T, "relative_humidity": _RH}}},
    {"name": "predict_wvtr",
     "description": "Predict the thickness-normalised water vapour transmission rate of a polymer, with uncertainty and an applicability-domain check.",
     "parameters": {"type": "object", "properties": {"components": _COMPONENTS, "temperature_C": _T, "relative_humidity": _RH},
                    "required": ["components"]}},
    {"name": "explain_prediction", "description": "Explain which molecular features raise or lower the predicted WVTR (SHAP).",
     "parameters": {"type": "object", "properties": {"components": _COMPONENTS, "temperature_C": _T, "relative_humidity": _RH},
                    "required": ["components"]}},
    {"name": "search_database", "description": "Find measured WVTR values in the curated dataset that contain a given repeat unit.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string", "description": "polymer name, e.g. PVDC"},
                                                     "smiles": {"type": "string", "description": "or a repeat-unit p-SMILES"}}}},
    {"name": "screen_pi1m",
     "description": "Screen ~10,000 PI1M polymers for the lowest predicted WVTR, filtered by synthetic accessibility (SA score, lower = easier) and similarity to the training data.",
     "parameters": {"type": "object", "properties": {"temperature_C": _T, "relative_humidity": _RH, "top_k": {"type": "integer"},
                                                     "max_sa_score": {"type": "number", "description": "synthetic accessibility, 1 (easy) to 10 (hard); 3.5 is a sensible limit"},
                                                     "max_uncertainty": {"type": "number"},
                                                     "min_similarity": {"type": "number", "description": "0.35 keeps near-domain candidates, 0.6 only in-domain."}}}},
    {"name": "suggest_next_experiments",
     "description": "Rank candidate polymers for the next experiment with Bayesian optimisation (lower confidence bound).",
     "parameters": {"type": "object", "properties": {"candidates": {"type": "array", "items": _COMPONENTS,
                                                                    "description": "One list of components per candidate, e.g. [[{\"name\": \"PIB\"}], [{\"name\": \"PVDC\"}], [{\"name\": \"ETFE\"}]]"},
                                                     "temperature_C": _T,
                                                     "relative_humidity": _RH, "n_suggestions": {"type": "integer"}},
                    "required": ["candidates"]}},
    {"name": "add_measurement", "description": "Add a new measured WVTR to the training data and retrain the model (closes the loop).",
     "parameters": {"type": "object", "properties": {"components": _COMPONENTS, "temperature_C": _T, "relative_humidity": _RH,
                                                     "measured_WVTR": {"type": "number", "description": "g mm / (m2 day)"}},
                    "required": ["components", "temperature_C", "relative_humidity", "measured_WVTR"]}},
]
