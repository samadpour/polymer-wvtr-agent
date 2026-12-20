"""XGBoost model, bootstrap ensemble for uncertainty, and grouped cross-validation."""
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold

XGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                  colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0, n_jobs=2, verbosity=0)


def make_model(seed=0, **overrides):
    """Conservative settings for a small dataset: shallow trees, slow learning."""
    return xgb.XGBRegressor(random_state=seed, **{**XGB_PARAMS, **overrides})


def fit_ensemble(X, y, n_models=10, seed=0, **overrides):
    """Same algorithm and settings, each model trained on a bootstrap resample of the data."""
    rng = np.random.RandomState(seed)
    X = np.asarray(X)
    models = []
    for i in range(n_models):
        idx = rng.randint(0, len(y), len(y))
        m = make_model(seed * 100 + i, **overrides)
        m.fit(X[idx], y[idx])
        models.append(m)
    return models


def predict_ensemble(models, X):
    """Mean prediction and spread (SD) across the ensemble."""
    P = np.array([m.predict(np.asarray(X)) for m in models])
    return P.mean(0), P.std(0)


def group_folds(groups, seed=0, n_splits=5):
    """GroupKFold with a shuffled group order, so repeats with different seeds differ."""
    rng = np.random.RandomState(seed)
    unique = np.unique(groups)
    perm = dict(zip(unique, rng.permutation(len(unique))))
    codes = np.array([perm[g] for g in groups])
    return list(GroupKFold(n_splits).split(np.zeros(len(groups)), groups=codes))
