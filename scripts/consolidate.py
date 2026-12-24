# -*- coding: utf-8 -*-
r"""
Сборка вывода parse_batch (staging/<матч>/*.parquet) в общие таблицы по смыслу:
parsed/match|combat|economy|utility/*.parquet с колонкой match_id.
ticks и grenades переезжают в heavy/<таблица>/<матч>.parquet (перемещаются из staging).

Идемпотентно: матчи, уже лежащие в matches.parquet, пропускаются. --force пересобирает
их заново (старые строки матча заменяются).

Запуск:  python scripts/consolidate.py [--force]
"""

import argparse
import json
import shutil
import sys

import polars as pl

from cs2data import (HEAVY_TABLES, STAGING_DIR, TABLE_GROUP, heavy_path,
                     table_path)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def header_row(d):
    h = json.loads((d / "header.json").read_text(encoding="utf-8"))
    row = {"match_id": d.name}
    for k, v in h.items():
        row[k] = v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
    return row


def staged_table(d, name):
    p = d / f"{name}.parquet"
    if not p.exists():
        return None
    df = pl.read_parquet(p)
    df = df.drop("match_id") if "match_id" in df.columns else df
    return df.select(pl.lit(d.name).alias("match_id"), pl.all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="пересобрать уже добавленные матчи")
    args = ap.parse_args()

    staged = sorted(d for d in STAGING_DIR.iterdir()
                    if d.is_dir() and (d / "_SUCCESS").exists())
    mp = table_path("matches")
    have = (set(pl.read_parquet(mp, columns=["match_id"])["match_id"].to_list())
            if mp.exists() else set())
    new = [d for d in staged if args.force or d.name not in have]
    print(f"в staging {len(staged)} матчей, уже в таблицах {len(have)}, добавляем {len(new)}")
    if not new:
        return
    new_ids = [d.name for d in new]

    for name in TABLE_GROUP:
        if name == "matches":
            add = pl.DataFrame([header_row(d) for d in new], infer_schema_length=None)
        else:
            frames = [f for f in (staged_table(d, name) for d in new) if f is not None]
            if not frames:
                print(f"  {name}: нет данных, пропуск")
                continue
            add = pl.concat(frames, how="diagonal_relaxed")
        path = table_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = pl.read_parquet(path).filter(~pl.col("match_id").is_in(new_ids))
            add = pl.concat([old, add], how="diagonal_relaxed")
        add.write_parquet(path)
        print(f"  {name:<10} {add.height:>9} строк  -> {path}")

    for d in new:
        for t in HEAVY_TABLES:
            src = d / f"{t}.parquet"
            if src.exists():
                dst = heavy_path(t, d.name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
    print("готово")


if __name__ == "__main__":
    main()
