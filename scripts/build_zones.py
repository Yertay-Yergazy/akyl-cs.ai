# -*- coding: utf-8 -*-
r"""
Таблицы зон карты по координатам: как называет позицию сама игра (поле place в ticks).

Выход (dataset/):
    map_zones.parquet      place, n, центр X/Y/Z, std и min/max по осям
    map_zone_grid.parquet  ячейка (cx, cy, cz) -> самое частое place и доля этого place
Сетка: шаг CELL_XY по X/Y и CELL_Z по Z. Нужен heavy/ticks (повторить можно без демок, пока есть ticks).
Лукап без ticks: zone_at(x, y, z) ниже.
"""

import sys
from pathlib import Path

import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import DATASET_DIR, has_heavy, load_heavy, match_ids  # noqa: E402

CELL_XY = 64
CELL_Z = 128
STEP = 16  # берём каждый 16-й тик (4 кадра в секунду): хватает и память не растёт


def cells(df):
    return df.with_columns(
        cx=(pl.col("X") / CELL_XY).floor().cast(pl.Int32),
        cy=(pl.col("Y") / CELL_XY).floor().cast(pl.Int32),
        cz=(pl.col("Z") / CELL_Z).floor().cast(pl.Int32))


def main():
    stats, grid = [], []
    ids = [m for m in match_ids() if has_heavy(m)]
    for i, m in enumerate(ids, 1):
        t = (load_heavy("ticks", m, columns=["tick", "place", "X", "Y", "Z", "health"])
             .filter((pl.col("tick") % STEP == 0) & (pl.col("health") > 0))
             .drop_nulls(["place", "X", "Y", "Z"])
             .filter(pl.col("place") != ""))
        stats.append(t.group_by("place").agg(
            n=pl.len(), sx=pl.col("X").sum(), sy=pl.col("Y").sum(), sz=pl.col("Z").sum(),
            sxx=(pl.col("X") ** 2).sum(), syy=(pl.col("Y") ** 2).sum(), szz=(pl.col("Z") ** 2).sum(),
            x_min=pl.col("X").min(), x_max=pl.col("X").max(),
            y_min=pl.col("Y").min(), y_max=pl.col("Y").max(),
            z_min=pl.col("Z").min(), z_max=pl.col("Z").max()))
        grid.append(cells(t).group_by("cx", "cy", "cz", "place").agg(n=pl.len()))
        if i % 20 == 0:
            print(f"{i}/{len(ids)}")

    s = pl.concat(stats).group_by("place").agg(
        pl.col("n").sum(), pl.col("sx").sum(), pl.col("sy").sum(), pl.col("sz").sum(),
        pl.col("sxx").sum(), pl.col("syy").sum(), pl.col("szz").sum(),
        pl.col("x_min").min(), pl.col("x_max").max(), pl.col("y_min").min(), pl.col("y_max").max(),
        pl.col("z_min").min(), pl.col("z_max").max())
    zones = s.select(
        "place", "n",
        x=pl.col("sx") / pl.col("n"), y=pl.col("sy") / pl.col("n"), z=pl.col("sz") / pl.col("n"),
        x_std=(pl.col("sxx") / pl.col("n") - (pl.col("sx") / pl.col("n")) ** 2).clip(0).sqrt(),
        y_std=(pl.col("syy") / pl.col("n") - (pl.col("sy") / pl.col("n")) ** 2).clip(0).sqrt(),
        z_std=(pl.col("szz") / pl.col("n") - (pl.col("sz") / pl.col("n")) ** 2).clip(0).sqrt(),
        x_min="x_min", x_max="x_max", y_min="y_min", y_max="y_max", z_min="z_min", z_max="z_max",
    ).sort("n", descending=True)

    g = pl.concat(grid).group_by("cx", "cy", "cz", "place").agg(pl.col("n").sum())
    tot = g.group_by("cx", "cy", "cz").agg(total=pl.col("n").sum())
    g = (g.join(tot, on=["cx", "cy", "cz"])
         .sort("n", descending=True)
         .group_by("cx", "cy", "cz").first()
         .with_columns(share=pl.col("n") / pl.col("total"))
         .select("cx", "cy", "cz", "place", "total", "share")
         .sort("cx", "cy", "cz"))

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    zones.write_parquet(DATASET_DIR / "map_zones.parquet")
    g.write_parquet(DATASET_DIR / "map_zone_grid.parquet")
    print(f"зон: {zones.height}, ячеек сетки: {g.height}, средняя доля доминирующего place: {g['share'].mean():.2f}")


def zone_at(x, y, z, _cache={}):
    """Название зоны по координатам или None, если ячейка никогда не посещалась."""
    if not _cache:
        gg = pl.read_parquet(DATASET_DIR / "map_zone_grid.parquet")
        _cache.update({(a, b, c): p for a, b, c, p in
                       gg.select("cx", "cy", "cz", "place").iter_rows()})
    import math
    return _cache.get((math.floor(x / CELL_XY), math.floor(y / CELL_XY), math.floor(z / CELL_Z)))


if __name__ == "__main__":
    main()
