# -*- coding: utf-8 -*-
r"""
Этап 2: сборка обучающей выборки для win probability модели.

Из каждого раунда каждой демки — снапшоты состояния раз в секунду
(от конца фриза до конца раунда). Один снапшот = одна строка:
    время, живые/хп/броня/обвес/деньги по сторонам, бомба
    -> метка: выиграли ли раунд CT.

Выход: E:\softwareEnginnering\cs2-project\dataset\snapshots.parquet
"""

import sys
import time
from pathlib import Path

import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PARSED_DIR = Path(r"E:\softwareEnginnering\cs2-project\parsed")
OUT_DIR = Path(r"E:\softwareEnginnering\cs2-project\dataset")

TICKRATE = 64          # GOTV
SNAPSHOT_EVERY = 64    # раз в секунду
ROUND_TIME = 115.0     # секунд на раунд
BOMB_TIME = 40.0       # секунд на таймер бомбы

TICK_COLS = ["tick", "round_num", "side", "health", "armor", "has_helmet",
             "has_defuser", "balance", "current_equip_value", "X", "Y", "place",
             "steamid"]

# стратегические области миража (по place из nav-меша)
ZONE_A = ["BombsiteA", "PalaceInterior", "PalaceAlley", "Scaffolding",
          "TRamp", "Stairs", "Jungle"]
ZONE_MID = ["Middle", "TopofMid", "Catwalk", "Connector", "Ladder",
            "Underpass", "SnipersNest"]
ZONE_B = ["BombsiteB", "Apartments", "House", "BackAlley", "SideAlley",
          "Shop", "Truck"]
# ядро мида отдельно от КТшной половины (окно/коннектор): контроль ядра
# без CT — то, что игроки называют «взяли мид»
MID_CORE = ["Middle", "TopofMid", "Catwalk", "Ladder", "Underpass"]
MID_CT = ["Connector", "SnipersNest"]

FAR = 5000.0  # «дистанция», когда живых на стороне нет


def site_anchors(dirs):
    """Координаты центров сайтов — средние точки плентов по всем матчам."""
    plants = pl.concat([
        pl.read_parquet(d / "bomb.parquet").filter(pl.col("event") == "plant")
        for d in dirs])
    out = {}
    for site, x, y in (plants.group_by("bombsite")
                       .agg(pl.col("X").mean(), pl.col("Y").mean()).iter_rows()):
        out[site] = (x, y)
    return out["BombsiteA"], out["BombsiteB"]


def smoke_ledger(match_dir):
    """Кумулятивные купленные/брошенные смоки по игрокам — для оценки запаса.

    Инвентарь по тикам не парсили, поэтому восстанавливаем: куплено (purchases)
    минус брошено (smokes) к моменту t. Подбор смоков с трупов не учитывается —
    приближение, но систематическое для обеих сторон.
    """
    buys = (pl.read_parquet(match_dir / "purchases.parquet",
                            columns=["steamid", "tick", "item_name", "was_sold"])
            .filter((pl.col("item_name") == "Smoke Grenade") & ~pl.col("was_sold"))
            .sort("steamid", "tick")
            .with_columns(cum_bought=pl.col("tick").cum_count().over("steamid"))
            .select("steamid", "tick", "cum_bought"))
    throws = (pl.read_parquet(match_dir / "smokes.parquet",
                              columns=["thrower_steamid", "start_tick"])
              .rename({"thrower_steamid": "steamid", "start_tick": "tick"})
              .drop_nulls()
              .with_columns(pl.col("steamid").cast(pl.UInt64))
              .sort("steamid", "tick")
              .with_columns(cum_thrown=pl.col("tick").cum_count().over("steamid"))
              .select("steamid", "tick", "cum_thrown"))
    return buys, throws


def build_match(match_dir, anchor_a, anchor_b):
    rounds = pl.read_parquet(match_dir / "rounds.parquet").select(
        "round_num", "freeze_end", "end", "winner", "bomb_plant", "bomb_site")
    ticks = pl.read_parquet(match_dir / "ticks.parquet", columns=TICK_COLS)
    buys, throws = smoke_ledger(match_dir)
    deaths = (pl.read_parquet(match_dir / "kills.parquet",
                              columns=["victim_steamid", "tick"])
              .rename({"victim_steamid": "steamid", "tick": "death_tick"})
              .drop_nulls()
              .sort("steamid", "death_tick")
              .with_columns(tick=pl.col("death_tick")))

    # снапшот-тики: внутри игровой фазы раунда, раз в секунду от freeze_end
    snap = (
        ticks.join(rounds, on="round_num", how="inner")
        .filter(
            (pl.col("tick") >= pl.col("freeze_end"))
            & (pl.col("tick") <= pl.col("end"))
            & (((pl.col("tick") - pl.col("freeze_end")) % SNAPSHOT_EVERY) == 0)
        )
        .with_columns((pl.col("health") > 0).alias("is_alive"))
        .with_columns(
            dist_a=((pl.col("X") - anchor_a[0]) ** 2
                    + (pl.col("Y") - anchor_a[1]) ** 2).sqrt(),
            dist_b=((pl.col("X") - anchor_b[0]) ** 2
                    + (pl.col("Y") - anchor_b[1]) ** 2).sqrt(),
        )
        .sort("steamid", "tick")
        .join_asof(buys, on="tick", by="steamid", strategy="backward")
        .join_asof(throws, on="tick", by="steamid", strategy="backward")
        # смерть обнуляет инвентарь: считаем куплено/брошено только после
        # последней смерти игрока
        .join_asof(deaths, on="tick", by="steamid", strategy="backward")
        .with_columns(death_tick=pl.col("death_tick").fill_null(-1))
        .join_asof(buys.rename({"cum_bought": "cb_at_death", "tick": "t2"}),
                   left_on="death_tick", right_on="t2", by="steamid",
                   strategy="backward")
        .join_asof(throws.rename({"cum_thrown": "ct_at_death", "tick": "t3"}),
                   left_on="death_tick", right_on="t3", by="steamid",
                   strategy="backward")
        .with_columns(
            smokes_held=((pl.col("cum_bought").fill_null(0)
                          - pl.col("cb_at_death").fill_null(0))
                         - (pl.col("cum_thrown").fill_null(0)
                            - pl.col("ct_at_death").fill_null(0)))
            .clip(lower_bound=0))
    )

    alive = pl.col("is_alive")

    # агрегаты по сторонам на каждый снапшот
    per_side = (
        snap.group_by("round_num", "tick", "side")
        .agg(
            alive=alive.sum(),
            hp=pl.col("health").sum(),
            armor=(pl.col("armor") * alive).sum(),
            helmets=(pl.col("has_helmet") & alive).sum(),
            defusers=(pl.col("has_defuser") & alive).sum(),
            equip=(pl.col("current_equip_value") * alive).sum(),
            bank=pl.col("balance").sum(),
            # позиции: численность по областям карты (только живые)
            zone_a=(pl.col("place").is_in(ZONE_A) & alive).sum(),
            zone_mid=(pl.col("place").is_in(ZONE_MID) & alive).sum(),
            zone_b=(pl.col("place").is_in(ZONE_B) & alive).sum(),
            zone_core=(pl.col("place").is_in(MID_CORE) & alive).sum(),
            zone_ctmid=(pl.col("place").is_in(MID_CT) & alive).sum(),
            # разброс команды и близость к сайтам
            spread=(pl.col("X").filter(alive).std()
                    + pl.col("Y").filter(alive).std()),
            dist_a=pl.col("dist_a").filter(alive).min(),
            dist_b=pl.col("dist_b").filter(alive).min(),
            smokes=(pl.col("smokes_held") * alive).sum(),
        )
    )

    side_cols = ["alive", "hp", "armor", "helmets", "defusers", "equip", "bank",
                 "zone_a", "zone_mid", "zone_b", "zone_core", "zone_ctmid",
                 "spread", "dist_a", "dist_b", "smokes"]
    wide = (
        per_side.filter(pl.col("side") == "ct")
        .join(
            per_side.filter(pl.col("side") == "t"),
            on=["round_num", "tick"], suffix="_t")
        .rename({c: c + "_ct" for c in side_cols})
        .drop("side", "side_t")
        .join(rounds, on="round_num", how="inner")
        .with_columns(
            [pl.col(f"spread_{s}").fill_null(0.0) for s in ("ct", "t")]
            + [pl.col(f"dist_{z}_{s}").fill_null(FAR)
               for z in ("a", "b") for s in ("ct", "t")]
        )
    )

    out = wide.with_columns(
        elapsed_s=((pl.col("tick") - pl.col("freeze_end")) / TICKRATE),
        planted=(pl.col("bomb_plant").is_not_null()
                 & (pl.col("tick") >= pl.col("bomb_plant"))),
        since_plant_s=pl.when(pl.col("bomb_plant").is_not_null()
                              & (pl.col("tick") >= pl.col("bomb_plant")))
        .then((pl.col("tick") - pl.col("bomb_plant")) / TICKRATE)
        .otherwise(None),
    ).with_columns(
        time_left_s=pl.when(pl.col("planted"))
        .then(BOMB_TIME - pl.col("since_plant_s"))
        .otherwise((ROUND_TIME - pl.col("elapsed_s")).clip(lower_bound=0)),
        site_a=(pl.col("planted") & (pl.col("bomb_site") == "bombsite_a")),
        site_b=(pl.col("planted") & (pl.col("bomb_site") == "bombsite_b")),
        y_ct_win=(pl.col("winner") == "ct"),
        match_id=pl.lit(match_dir.name),
    ).drop("freeze_end", "end", "bomb_plant", "bomb_site", "winner")

    # аномалии (техпаузы посреди раунда: время уходит далеко в минус) — выбрасываем,
    # лёгкий перелёт (последний тик после взрыва/истечения) — прижимаем к нулю
    out = out.filter(pl.col("time_left_s") >= -2).with_columns(
        time_left_s=pl.col("time_left_s").clip(lower_bound=0))

    # «T взяли мид»: 8+ секунд подряд T в ядре мида без CT там (фаза 20-60с);
    # после установления флаг держится до конца раунда — контроль как событие,
    # а не мгновенный снимок
    out = out.sort("round_num", "tick").with_columns(
        _ctrl=((pl.col("zone_core_t") > 0) & (pl.col("zone_core_ct") == 0)
               & (pl.col("elapsed_s") >= 20) & (pl.col("elapsed_s") <= 60))
        .cast(pl.Int32),
        _deep=((pl.col("zone_core_t") > 0) & (pl.col("zone_core_ct") == 0)
               & (pl.col("zone_ctmid_ct") == 0)
               & (pl.col("elapsed_s") >= 20) & (pl.col("elapsed_s") <= 60))
        .cast(pl.Int32),
    ).with_columns(
        t_took_mid=(pl.col("_ctrl").rolling_sum(8).over("round_num") >= 8)
        .fill_null(False).cum_max().over("round_num"),
        t_deep_mid=(pl.col("_deep").rolling_sum(8).over("round_num") >= 8)
        .fill_null(False).cum_max().over("round_num"),
    ).drop("_ctrl", "_deep")

    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    t0 = time.time()
    dirs = [d for d in sorted(PARSED_DIR.iterdir())
            if d.is_dir() and (d / "_SUCCESS").exists()]
    anchor_a, anchor_b = site_anchors(dirs)
    print(f"site anchors: A=({anchor_a[0]:.0f},{anchor_a[1]:.0f}) "
          f"B=({anchor_b[0]:.0f},{anchor_b[1]:.0f})")
    for d in dirs:
        part = build_match(d, anchor_a, anchor_b)
        # санити: по 5 игроков на сторону, время в разумных пределах
        bad = part.filter((pl.col("alive_ct") > 5) | (pl.col("alive_t") > 5)
                          | (pl.col("time_left_s") < -10))
        if bad.height:
            print(f"  ! {d.name}: {bad.height} подозрительных снапшотов")
        parts.append(part)
        print(f"{d.name}: {part.height} snapshots, "
              f"{part['round_num'].n_unique()} rounds")

    ds = pl.concat(parts)
    ds.write_parquet(OUT_DIR / "snapshots.parquet")
    print(f"\ntotal: {ds.height} snapshots, {len(parts)} matches, "
          f"{time.time() - t0:.0f}s")
    print(f"CT win rate: {ds['y_ct_win'].mean():.3f}")
    print("saved ->", OUT_DIR / "snapshots.parquet")


if __name__ == "__main__":
    main()
