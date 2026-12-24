# -*- coding: utf-8 -*-
r"""Расширенные метрики win probability модели: срезы по фазам и ситуациям."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import FEATURES, MODEL_PARAMS, add_derived  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import SNAPSHOTS as DATASET  # noqa: E402


def block(y, p, label):
    if len(y) < 50 or len(set(y)) < 2:
        print(f"  {label:<28} n={len(y)} (мало данных)")
        return
    pred = (p >= 0.5).astype(int)
    print(f"  {label:<28} n={len(y):>6}  AUC={roc_auc_score(y, p):.3f}  "
          f"logloss={log_loss(y, p, labels=[0, 1]):.3f}  "
          f"acc={accuracy_score(y, pred):.3f}")


def ece(y, p, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            total += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return total


def main():
    ds = add_derived(pl.read_parquet(DATASET))
    X = ds.select(FEATURES).to_numpy().astype(np.float64)
    y = ds["y_ct_win"].to_numpy().astype(int)
    groups = ds["match_id"].to_numpy()

    model_params = MODEL_PARAMS
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=6).split(X, y, groups):
        m = HistGradientBoostingClassifier(**model_params)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]

    pred = (oof >= 0.5).astype(int)
    print("=== Общие метрики (OOF, 105 матчей) ===")
    print(f"  ROC AUC        : {roc_auc_score(y, oof):.4f}")
    print(f"  log loss       : {log_loss(y, oof):.4f}")
    print(f"  Brier          : {brier_score_loss(y, oof):.4f}")
    print(f"  accuracy@0.5   : {accuracy_score(y, pred):.4f}")
    print(f"  precision (CT) : {precision_score(y, pred):.4f}")
    print(f"  recall (CT)    : {recall_score(y, pred):.4f}")
    print(f"  F1 (CT)        : {f1_score(y, pred):.4f}")
    print(f"  ECE (10 бинов) : {ece(y, oof):.4f}")

    el = ds["elapsed_s"].to_numpy()
    planted = ds["planted"].to_numpy()
    print("\n=== По фазе раунда ===")
    m = ~planted & (el <= 20)
    block(y[m], oof[m], "начало (0-20с, до пленⰬа)")
    m = ~planted & (el > 20) & (el <= 60)
    block(y[m], oof[m], "середина (20-60с)")
    m = ~planted & (el > 60)
    block(y[m], oof[m], "конец без пленⰬа (60с+)")
    block(y[planted], oof[planted], "после пленⰬа")

    # int64, иначе беззнаковая разница переполняется на отрицательных
    a_ct = ds["alive_ct"].to_numpy().astype(np.int64)
    a_t = ds["alive_t"].to_numpy().astype(np.int64)
    print("\n=== По балансу живых ===")
    for label, m in [
        ("равные составы (5v5..2v2)", (a_ct == a_t) & (a_ct >= 2)),
        ("перевес CT в 1", a_ct - a_t == 1),
        ("перевес T в 1", a_t - a_ct == 1),
        ("перевес CT в 2+", a_ct - a_t >= 2),
        ("перевес T в 2+", a_t - a_ct >= 2),
        ("клатчи (1vX, X>=2)", ((a_ct == 1) & (a_t >= 2)) | ((a_t == 1) & (a_ct >= 2))),
    ]:
        block(y[m], oof[m], label)

    print("\n=== Точность первого прогноза (freeze end, 0с) ===")
    m0 = el == 0
    block(y[m0], oof[m0], "прогноз до первого выстрела")

    # раунд-уровень: доля раундов, где модель верно определила победителя
    # к моменту t (по последнему снапшоту <= t)
    rd = (ds.with_columns(pl.Series("oof", oof))
          .group_by("match_id", "round_num")
          .agg(y=pl.col("y_ct_win").first(),
               p20=pl.col("oof").filter(pl.col("elapsed_s") <= 20).last(),
               p45=pl.col("oof").filter(pl.col("elapsed_s") <= 45).last(),
               p70=pl.col("oof").filter(pl.col("elapsed_s") <= 70).last(),
               pend=pl.col("oof").last()))
    print(f"\n=== Раунд-уровень: верно угадан победитель ({rd.height} раундов) ===")
    for col, label in [("p20", "к 20-й секунде"), ("p45", "к 45-й секунде"),
                       ("p70", "к 70-й секунде"), ("pend", "к концу раунда")]:
        sub = rd.drop_nulls(col)
        acc = ((sub[col].to_numpy() >= 0.5) == sub["y"].to_numpy()).mean()
        print(f"  {label:<18}: {acc:.1%}")


if __name__ == "__main__":
    main()
