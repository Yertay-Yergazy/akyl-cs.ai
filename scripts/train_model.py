# -*- coding: utf-8 -*-
r"""
Этап 2: обучение первой win probability модели (v1).

Вход: dataset\snapshots.parquet (состояние раунда раз в секунду).
Модель: HistGradientBoostingClassifier — предсказывает P(раунд выиграют CT).
Валидация: по матчам (group split) — снапшоты одного матча никогда
не попадают одновременно в train и test, иначе метрики врут.

Выход: models\winprob_v1.joblib + метрики в консоль.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import SNAPSHOTS as DATASET  # noqa: E402
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# эффективный размер выборки — число раундов, а не снапшотов
# (все снапшоты раунда делят одну метку) — поэтому заметная регуляризация;
# depth 4 — чтобы позиционные взаимодействия могли раскрыться
MODEL_PARAMS = dict(max_iter=250, learning_rate=0.05, max_depth=4,
                    min_samples_leaf=200, l2_regularization=5.0,
                    random_state=42)

FEATURES = [
    # разницы сторон — главный сигнал, устойчивее сырых сумм
    "alive_diff", "hp_diff", "armor_diff", "equip_diff", "bank_diff",
    # абсолютный контекст
    "alive_ct", "alive_t",
    "helmets_ct", "helmets_t", "defusers_ct",
    "elapsed_s", "time_left_s",
    "planted", "site_a", "site_b",
    "is_pistol",
    # позиции: рассогласования сторон + разброс + близость угроз
    "press_a", "press_b", "mid_diff",
    "t_site_prox", "ct_retake_dist",
    "spread_ct", "spread_t",
    "dist_b_t", "dist_a_t",
    # контроль мида (событие «взяли мид») и запас смоков
    "t_took_mid", "t_deep_mid",
    "smokes_ct", "smokes_t", "smoke_diff",
]


def add_derived(ds):
    return ds.with_columns(
        alive_diff=pl.col("alive_ct") - pl.col("alive_t"),
        hp_diff=pl.col("hp_ct") - pl.col("hp_t"),
        armor_diff=pl.col("armor_ct") - pl.col("armor_t"),
        equip_diff=pl.col("equip_ct") - pl.col("equip_t"),
        bank_diff=pl.col("bank_ct") - pl.col("bank_t"),
        # пистолетки (1-й раунд каждой половины при MR12) — особый режим игры
        is_pistol=pl.col("round_num").is_in([1, 13]),
        # позиционные рассогласования: перевес T на сайте против его защиты
        press_a=pl.col("zone_a_t") - pl.col("zone_a_ct"),
        press_b=pl.col("zone_b_t") - pl.col("zone_b_ct"),
        mid_diff=pl.col("zone_mid_t") - pl.col("zone_mid_ct"),
        # ближайшая угроза T к любому из сайтов
        t_site_prox=pl.min_horizontal("dist_a_t", "dist_b_t"),
        # ретейк-дистанция: как далеко CT от заплентованного сайта
        ct_retake_dist=pl.when(pl.col("site_a")).then(pl.col("dist_a_ct"))
        .when(pl.col("site_b")).then(pl.col("dist_b_ct"))
        .otherwise(0.0),
        smoke_diff=pl.col("smokes_t") - pl.col("smokes_ct"),
    )


def evaluate(y_true, p, label):
    print(f"  {label}:")
    print(f"    ROC AUC     : {roc_auc_score(y_true, p):.4f}")
    print(f"    log loss    : {log_loss(y_true, p):.4f}")
    print(f"    Brier score : {brier_score_loss(y_true, p):.4f}")


def calibration_table(y_true, p, bins=10):
    df = pl.DataFrame({"y": y_true, "p": p}).with_columns(
        bucket=(pl.col("p") * bins).floor().clip(upper_bound=bins - 1))
    t = (df.group_by("bucket").agg(
        n=pl.len(), predicted=pl.col("p").mean(), actual=pl.col("y").mean())
        .sort("bucket"))
    print("  калибровка (предсказано vs реально, по бинам):")
    for row in t.iter_rows(named=True):
        print(f"    p={row['predicted']:.2f}  real={row['actual']:.2f}  n={row['n']}")


def main():
    ds = add_derived(pl.read_parquet(DATASET))
    X = ds.select(FEATURES).to_numpy().astype(np.float64)
    y = ds["y_ct_win"].to_numpy()
    groups = ds["match_id"].to_numpy()
    n_matches = ds["match_id"].n_unique()
    print(f"dataset: {len(y)} snapshots, {n_matches} matches, "
          f"CT win rate {y.mean():.3f}\n")

    # кросс-валидация по матчам: каждая демка ровно один раз в тесте
    model_params = MODEL_PARAMS
    oof = np.zeros(len(y))
    cv = GroupKFold(n_splits=6)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = HistGradientBoostingClassifier(**model_params)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]

    print("=== 6-fold CV по матчам (out-of-fold) ===")
    evaluate(y, oof, "model")
    base = np.full(len(y), y.mean())
    evaluate(y, base, "baseline (константа = винрейт CT)")
    print()
    calibration_table(y, oof)

    # важность фич: у бустинга по убыванию среднего |вклада| через permutation
    from sklearn.inspection import permutation_importance
    m_full = HistGradientBoostingClassifier(**model_params)
    m_full.fit(X, y)
    sub = np.random.RandomState(0).choice(len(y), size=min(6000, len(y)),
                                          replace=False)
    imp = permutation_importance(m_full, X[sub], y[sub], n_repeats=3,
                                 random_state=0, scoring="neg_log_loss")
    order = np.argsort(-imp.importances_mean)
    print("\n=== важность фич (permutation, log loss) ===")
    for i in order:
        print(f"  {FEATURES[i]:<12} {imp.importances_mean[i]:+.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": m_full, "features": FEATURES}, MODEL_DIR / "winprob_v1.joblib")
    print("\nsaved ->", MODEL_DIR / "winprob_v1.joblib")


if __name__ == "__main__":
    main()
