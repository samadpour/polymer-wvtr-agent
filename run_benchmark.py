"""Benchmark: grouped cross-validation and a simulated closed-loop (self-driving lab) campaign.

1. Cross-validation with two levels of strictness
   - by formulation: every measurement of one formulation is in train OR test
   - by polymer family: every formulation whose main repeat unit has the same formula
     (e.g. all PE-based, all PTFE-based) is in train OR test -> "new chemistry" test
2. Closed loop: each formulation measured near 38 C / 90 % RH is a face-down card.
   Starting from 5 random cards, a strategy turns one card per round (= one experiment).
   Random vs greedy (lowest prediction) vs lower confidence bound (prediction - 2 SD).

Writes results/metrics.json and results/benchmark.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from wvtr.data import load_dataset
from wvtr.features import FeatureCleaner, feature_frame
from wvtr.model import fit_ensemble, group_folds, make_model, predict_ensemble

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = (0, 1, 2)

df = load_dataset()
X = feature_frame(df["components"], df["T_C"], df["RH_pct"])
X = FeatureCleaner().fit(X).transform(X).values
y = df["log_wvtr"].values
print(f"{len(df)} measurements, {df.formulation.nunique()} formulations, {df.family.nunique()} families, {X.shape[1]} features")

# ---------- 1. grouped cross-validation ----------
metrics = {"n_rows": len(df), "n_formulations": int(df.formulation.nunique()), "n_families": int(df.family.nunique())}
for level in ("formulation", "family"):
    groups = df[level].values
    r2, mae = [], []
    for seed in SEEDS:
        pred = np.zeros(len(y))
        for tr, te in group_folds(groups, seed):
            m = make_model(seed)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        r2.append(r2_score(y, pred))
        mae.append(mean_absolute_error(y, pred))
    metrics[f"cv_by_{level}"] = {"R2_mean": round(float(np.mean(r2)), 3), "R2_sd": round(float(np.std(r2)), 3),
                                 "MAE_log10_mean": round(float(np.mean(mae)), 3)}
    print(f"CV by {level:11s}: R2 = {np.mean(r2):.3f} +- {np.std(r2):.3f}, MAE(log10) = {np.mean(mae):.3f}")

# ensemble predictions under family-grouped CV, for the parity plot
mu, sd = np.zeros(len(y)), np.zeros(len(y))
for tr, te in group_folds(df["family"].values, 0):
    models = fit_ensemble(X[tr], y[tr], n_models=10)
    mu[te], sd[te] = predict_ensemble(models, X[te])
r2_family_ens = r2_score(y, mu)

# ---------- 2. closed-loop campaign ----------
sel = df.index[df.T_C.between(35, 41) & df.RH_pct.between(85, 100)]
cards = {}
for i in sel:
    cards.setdefault(df.formulation[i], []).append(i)
Xc = np.array([X[idx].mean(0) for idx in cards.values()])
Yc = np.array([y[idx].mean() for idx in cards.values()])
Nc = len(Yc)
k_top = max(3, int(round(0.05 * Nc)))
top = set(np.argsort(Yc)[:k_top])


def campaign(strategy, rep, n_start=5, budget=30, kappa=2.0):
    rng = np.random.RandomState(2000 + rep)
    known = list(rng.choice(Nc, n_start, replace=False))
    best, first_hit = [Yc[known].min()], None
    for step in range(budget):
        hidden = np.setdiff1d(np.arange(Nc), known)
        if strategy == "random":
            nxt = rng.choice(hidden)
        else:
            models = fit_ensemble(Xc[known], Yc[known], n_models=5, seed=rep * 1000 + step,
                                  n_estimators=300, learning_rate=0.06)
            p, u = predict_ensemble(models, Xc[hidden])
            nxt = hidden[np.argmin(p if strategy == "greedy" else p - kappa * u)]
        known.append(nxt)
        best.append(Yc[known].min())
        if first_hit is None and nxt in top:
            first_hit = step + 1
    return best, first_hit


loop = {}
for strategy in ("random", "greedy", "lcb"):
    runs = [campaign(strategy, rep) for rep in range(20)]
    curves = np.array([r[0] for r in runs])
    hits = np.array([r[1] if r[1] else np.nan for r in runs], dtype=float)
    loop[strategy] = curves
    metrics[f"closed_loop_{strategy}"] = {"median_experiments_to_top5pct": float(np.nanmedian(hits)),
                                          "mean_best_log10_after_30": round(float(curves[:, -1].mean()), 3)}
    print(f"closed loop {strategy:6s}: median experiments to a top-5% card = {np.nanmedian(hits):.1f}, "
          f"mean best log10 WVTR after 30 = {curves[:, -1].mean():.2f}")
metrics["closed_loop_cards"] = Nc
metrics["closed_loop_best_possible_log10"] = round(float(Yc.min()), 3)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

# ---------- figure ----------
# Shows: Parity plot of family-grouped CV ensemble predictions (log10 WVTR), and best WVTR found vs experiments
#        for random, greedy and LCB closed-loop strategies.
# Methods:
# 1. Features: weight-averaged RDKit descriptors of repeat units + T, 1000/T, RH, log RH.
# 2. Panel a: 10-model bootstrap XGBoost ensemble, 5-fold CV grouped by polymer family (main repeat unit).
# 3. Colour = ensemble SD; dashed line = perfect prediction.
# 4. Panel b: formulations measured at 35-41 C and 85-100 % RH; 20 repeats, 5 random starting cards, 30 rounds.
# 5. Thin lines = single repeats, thick = mean; horizontal line = best card available.
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.6})
lo, hi = min(y.min(), mu.min()) - 0.2, max(y.max(), mu.max()) + 0.2
sc = a.scatter(y, mu, c=sd, cmap="viridis", s=10, edgecolor="none")
a.plot([lo, hi], [lo, hi], color="#6B6B6B", lw=0.8, ls="--", zorder=0)
a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
a.set_xlabel("Measured log$_{10}$ WVTR (g mm m$^{-2}$ d$^{-1}$)")
a.set_ylabel("Predicted log$_{10}$ WVTR")
a.set_title(f"Unseen polymer families: R$^2$ = {r2_family_ens:.2f}", loc="left", fontsize=9)
fig.colorbar(sc, ax=a, fraction=0.046, pad=0.03).set_label("Ensemble SD")
colors = {"random": "#9A9A9A", "greedy": "#4C78A8", "lcb": "#D55E00"}
styles = {"random": ":", "greedy": "--", "lcb": "-"}
labels = {"random": "Random", "greedy": "Greedy", "lcb": "Bayesian opt. (LCB)"}
for s, curves in loop.items():
    for c in curves:
        b.plot(c, color=colors[s], lw=0.4, alpha=0.25, ls=styles[s])
    b.plot(curves.mean(0), color=colors[s], lw=1.8, ls=styles[s], label=labels[s])
b.axhline(Yc.min(), color="#6B6B6B", lw=0.7)
b.set_xlabel("Number of experiments"); b.set_ylabel("Best log$_{10}$ WVTR found")
b.set_title("Model-guided search finds better barriers", loc="left", fontsize=9)
b.legend(loc="upper right", frameon=False, fontsize=7)
fig.savefig(OUT / "benchmark.png", dpi=300, bbox_inches="tight")
metrics["family_cv_ensemble_R2"] = round(float(r2_family_ens), 3)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("saved results/metrics.json and results/benchmark.png")
