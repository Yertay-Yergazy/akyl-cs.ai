# -*- coding: utf-8 -*-
r"""
Единая точка путей и загрузки данных проекта.

Корень данных задаётся переменной окружения CS2_DATA_DIR (по умолчанию <репо>/data).
Тяжёлое можно вынести на другой диск отдельными переменными:
    CS2_RAW_DIR      сырые .dem            (по умолчанию  <data>/raw)
    CS2_HEAVY_DIR    ticks и grenades      (по умолчанию  <data>/heavy)
    CS2_STAGING_DIR  вывод parse_batch.py  (по умолчанию  <data>/staging)

Структура <data>:
    dataset/    snapshots.parquet, utility_by_buy.parquet, utility_value.parquet
    parsed/     таблицы ВСЕХ матчей (колонка match_id), сгруппированы по смыслу:
        match/    matches (заголовки демок), rounds, bomb
        combat/   kills, damages, shots
        economy/  purchases
        utility/  smokes, infernos
    heavy/      ticks/<match_id>.parquet, grenades/<match_id>.parquet  (не в git)
    staging/    <match_id>/*.parquet — сырой вывод parse_batch (не в git)
    logs/       parse_log.txt
    raw/        .dem (не в git)
"""

import os
from pathlib import Path

import polars as pl

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CS2_DATA_DIR", REPO_DIR / "data"))
RAW_DIR = Path(os.environ.get("CS2_RAW_DIR", DATA_DIR / "raw"))
HEAVY_DIR = Path(os.environ.get("CS2_HEAVY_DIR", DATA_DIR / "heavy"))
STAGING_DIR = Path(os.environ.get("CS2_STAGING_DIR", DATA_DIR / "staging"))

PARSED_DIR = DATA_DIR / "parsed"
DATASET_DIR = DATA_DIR / "dataset"
LOG_DIR = DATA_DIR / "logs"
MODEL_DIR = REPO_DIR / "models"
SNAPSHOTS = DATASET_DIR / "snapshots.parquet"

# таблица -> подпапка в parsed/
TABLE_GROUP = {
    "matches": "match", "rounds": "match", "bomb": "match",
    "kills": "combat", "damages": "combat", "shots": "combat",
    "purchases": "economy",
    "smokes": "utility", "infernos": "utility",
}
HEAVY_TABLES = ("ticks", "grenades")


def table_path(name):
    return PARSED_DIR / TABLE_GROUP[name] / f"{name}.parquet"


def heavy_path(table, match_id):
    return HEAVY_DIR / table / f"{match_id}.parquet"


def has_heavy(match_id, table="ticks"):
    return heavy_path(table, match_id).exists()


def match_ids():
    """Все матчи, отсортированные по имени."""
    return sorted(pl.read_parquet(table_path("matches"),
                                  columns=["match_id"])["match_id"].to_list())


def load(name, match_id=None, columns=None):
    """Таблица из parsed/. С match_id — только этот матч и БЕЗ колонки match_id
    (как раньше, когда у каждого матча была своя папка); без match_id — все
    матчи, колонка match_id первая."""
    lf = pl.scan_parquet(table_path(name))
    if match_id is not None:
        lf = lf.filter(pl.col("match_id") == match_id)
    if columns is not None:
        cols = [c for c in columns if c != "match_id"]
        lf = lf.select(cols if match_id is not None else ["match_id"] + cols)
    elif match_id is not None:
        lf = lf.drop("match_id")
    return lf.collect()


def load_heavy(table, match_id, columns=None):
    """ticks / grenades одного матча."""
    p = heavy_path(table, match_id)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} не найден. Тяжёлые таблицы не лежат в git: задай CS2_HEAVY_DIR "
            f"или перепарси демку (parse_batch.py + consolidate.py).")
    return pl.read_parquet(p, columns=columns)
