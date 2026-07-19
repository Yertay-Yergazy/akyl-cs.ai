# -*- coding: utf-8 -*-
r"""Турнир алгоритмов для win probability: одинаковая CV по матчам, честное OOF."""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import DATASET, FEATURES, MODEL_PARAMS, add_derived  # noqa: E402


def get_models():
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    common = dict(n_estimators=250, learning_rate=0.05, max_depth=4)
    return {
        "HistGB (текущая)": HistGradientBoostingClassifier(**MODEL_PARAMS),
        "LightGBM": lgb.LGBMClassifier(**common, num_leaves=15,
                                       min_child_samples=200, reg_lambda=5.0,
                                       verbosity=-1, random_state=42),
        "XGBoost": xgb.XGBClassifier(**common, min_child_weight=50,
                                     reg_lambda=5.0, verbosity=0,
                                     random_state=42, eval_metric="logloss"),
        "CatBoost": cb.CatBoostClassifier(iterations=250, learning_rate=0.05,
                                          depth=4, l2_leaf_reg=5.0,
                                          verbose=False, random_seed=42),
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)),
    }


def main():
    ds = add_derived(pl.read_parquet(DATASET))
    X = ds.select(FEATURES).to_numpy().astype(np.float64)
    y = ds["y_ct_win"].to_numpy().astype(int)
    groups = ds["match_id"].to_numpy()
    folds = list(GroupKFold(n_splits=6).split(X, y, groups))

    print(f"{len(y)} snapshots, {len(FEATURES)} features, 6-fold CV by match\n")
    print(f"{'модель':<20} {'AUC':>7} {'logloss':>9} {'Brier':>7} {'сек':>5}")
    results = {}
    for name, model in get_models().items():
        t0 = time.time()
        oof = np.zeros(len(y))
        for tr, te in folds:
            import copy
            m = copy.deepcopy(model)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        results[name] = oof
        print(f"{name:<20} {roc_auc_score(y, oof):>7.4f} "
              f"{log_loss(y, oof):>9.4f} {brier_score_loss(y, oof):>7.4f} "
              f"{time.time() - t0:>5.0f}")

    # ансамбль: среднее вероятностей бустингов
    boosters = [v for k, v in results.items() if k != "LogisticRegression"]
    ens = np.mean(boosters, axis=0)
    print(f"{'ансамбль (среднее)':<20} {roc_auc_score(y, ens):>7.4f} "
          f"{log_loss(y, ens):>9.4f} {brier_score_loss(y, ens):>7.4f}")


if __name__ == "__main__":
    main()
