# -*- coding: utf-8 -*-
r"""
Карта ценности утилиты (смоки + молотовы): какие споты детонации и в какой фазе
раунда реально сдвигают вероятность победы бросившей стороны.

Метод (для каждой детонации):
  P(win своей стороны) за 2с ДО детонации vs через H секунд ПОСЛЕ — дельта
  приписывается броску. Считаем два горизонта: короткий (5с, мгновенный эффект)
  и длинный (15с, отложенный эффект дефолтных раскидок). Окна с киллами внутри
  (от -1с до +H) помечаются «грязными» и в среднюю дельту не идут — чтобы не
  приписать утилите чужой фраг.

Стабильность (в отличие от прошлого KMeans, который дрейфует между прогонами и
при росте датасета): споты — детерминированная сетка (X,Y квант 256 + Z квант
128). Подпись спота — ближайшая зона карты + высота/направление при коллизии.

Неопределённость: доверительный интервал средней дельты — бутстреп по РАУНДАМ
(броски одного раунда коррелированы), 95%.

Разрезы по фазе раунда: default (0-15с), mid (15-40с), execute (40с+ до плента),
postplant (после установки бомбы).

Результат печатается и сохраняется в dataset\utility_value.parquet (устойчиво
к перезапуску на растущем датасете).

Флешки пока не входят: у них нет таблицы детонации и стороны (только потраековый
grenades.parquet) — отдельный шаг, см. cs2_smoke_value_spec.md.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# каждый asof-джойн ниже сортируем по ключу явно; при указанном `by` polars
# не может проверить сортированность и предупреждает — здесь это ложный варн
warnings.filterwarnings("ignore", message="Sortedness of columns")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import FEATURES, MODEL_DIR, add_derived  # noqa: E402

PARSED = Path(r"E:\softwareEnginnering\cs2-project\parsed")
DATASET = Path(r"E:\softwareEnginnering\cs2-project\dataset\snapshots.parquet")
OUT = DATASET.parent / "utility_value.parquet"
TICKRATE = 64

GRID_XY = 256.0        # размер ячейки спота в юнитах карты
GRID_Z = 128.0         # квант высоты — разводит лайнапы одной зоны по этажам
MIN_SPOT = 60          # минимум бросков в споте для вывода
HORIZONS = (5, 15)     # секунды после детонации для дельты
N_BOOT = 1000          # ресэмплов для доверительного интервала
RNG = np.random.default_rng(42)

# утилиты с готовой таблицей детонации (X,Y,Z + thrower_side)
UTILITIES = {"smoke": "smokes.parquet", "molotov": "infernos.parquet"}

# тип закупа стороны — раунды играются принципиально по-разному, статистику
# нельзя мешать. Порог по стоимости снаряжения пятёрки на старте раунда ($/игрок),
# пороги взяты из фактического распределения (трёхмодальное, подъём на 4000):
PISTOL_ROUNDS = [1, 13]   # 1-й раунд каждой половины (MR12): у всех по $800
ECO_MAX = 2000.0          # ниже — фул-эко: только пистолеты, копят деньги
FULL_MIN = 4000.0         # выше — фулл-бай: винтовки+броня+утила
# между ECO_MAX и FULL_MIN — форс/полузакуп (SMG/дробовик/броня на последние)
BUY_ORDER = ["pistol", "eco", "force", "full"]


def buy_types(ds):
    """Тип закупа на (матч, раунд, сторона) по эквипу пятёрки на старте раунда."""
    start = (ds.sort("elapsed_s").group_by("match_id", "round_num").first()
             .select("match_id", "round_num", "equip_ct", "equip_t"))
    long = pl.concat([
        start.select("match_id", "round_num",
                     pl.lit("ct").alias("thrower_side"),
                     (pl.col("equip_ct") / 5).alias("pp")),
        start.select("match_id", "round_num",
                     pl.lit("t").alias("thrower_side"),
                     (pl.col("equip_t") / 5).alias("pp")),
    ])
    return long.with_columns(
        buy=pl.when(pl.col("round_num").is_in(PISTOL_ROUNDS)).then(pl.lit("pistol"))
        .when(pl.col("pp") < ECO_MAX).then(pl.lit("eco"))
        .when(pl.col("pp") < FULL_MIN).then(pl.lit("force"))
        .otherwise(pl.lit("full"))
    ).select("match_id", "round_num", "thrower_side", "buy")


def place_centroids(dirs, sample=12):
    """Центры зон карты (X,Y,Z) — для человеческих подписей спотов."""
    parts = []
    for d in dirs[:sample]:
        parts.append(pl.read_parquet(d / "ticks.parquet",
                                     columns=["place", "X", "Y", "Z"]))
    t = pl.concat(parts).drop_nulls().filter(pl.col("place") != "")
    return (t.group_by("place")
            .agg(pl.col("X").mean(), pl.col("Y").mean(), pl.col("Z").mean(),
                 n=pl.len())
            .filter(pl.col("n") > 5000))


def collect_events(dirs, filename):
    """Все детонации утилиты: координаты, сторона, тайминг и «чистота» окна.

    Окно «грязное», если внутри [-1с, +max(HORIZONS)] был килл — тогда сдвиг
    вероятности мог дать фраг, а не утилита.
    """
    hmax = max(HORIZONS)
    parts = []
    for d in dirs:
        path = d / filename
        if not path.exists():
            continue
        rounds = pl.read_parquet(d / "rounds.parquet").select(
            "round_num", "freeze_end", "bomb_plant")
        ev = (pl.read_parquet(path,
                              columns=["round_num", "start_tick", "X", "Y", "Z",
                                       "thrower_side"])
              .drop_nulls()
              .join(rounds, on="round_num")
              .with_columns(
                  sec=((pl.col("start_tick") - pl.col("freeze_end"))
                       / TICKRATE),
                  plant_sec=pl.when(pl.col("bomb_plant").is_not_null())
                  .then((pl.col("bomb_plant") - pl.col("freeze_end")) / TICKRATE)
                  .otherwise(None),
                  match_id=pl.lit(d.name))
              .filter((pl.col("sec") >= 0) & (pl.col("sec") <= 115)))
        kills = (pl.read_parquet(d / "kills.parquet",
                                 columns=["round_num", "tick"])
                 .join(rounds.select("round_num", "freeze_end"), on="round_num")
                 .with_columns(
                     ksec=((pl.col("tick") - pl.col("freeze_end")) / TICKRATE))
                 .select("round_num", "ksec"))
        ev = (ev.join(kills, on="round_num", how="left")
              .with_columns(
                  dirty=((pl.col("ksec") >= pl.col("sec") - 1)
                         & (pl.col("ksec") <= pl.col("sec") + hmax)))
              .group_by("match_id", "round_num", "start_tick", "X", "Y", "Z",
                        "thrower_side", "sec", "plant_sec")
              .agg(dirty=pl.col("dirty").any().fill_null(False)))
        parts.append(ev)
    return pl.concat(parts)


def phase_expr():
    """Фаза раунда на момент броска."""
    return (pl.when(pl.col("plant_sec").is_not_null()
                    & (pl.col("sec") >= pl.col("plant_sec"))).then(pl.lit("postplant"))
            .when(pl.col("sec") < 15).then(pl.lit("default"))
            .when(pl.col("sec") < 40).then(pl.lit("mid"))
            .otherwise(pl.lit("execute")))


def attach_deltas(events, probs):
    """К каждому броску: P(win своей стороны) до и на каждом горизонте после."""
    ev = events.with_columns(before_s=pl.col("sec") - 2)
    # p_before: последний снапшот не позже (sec-2)
    ev = (ev.sort("before_s")
          .join_asof(probs.select("match_id", "round_num", "elapsed_s", "p_ct")
                     .sort("elapsed_s")
                     .rename({"p_ct": "p_before", "elapsed_s": "_e0"}),
                     left_on="before_s", right_on="_e0",
                     by=["match_id", "round_num"], strategy="backward"))
    for h in HORIZONS:
        ev = (ev.with_columns((pl.col("sec") + h).alias(f"after_{h}"))
              .sort(f"after_{h}")
              .join_asof(probs.select("match_id", "round_num", "elapsed_s", "p_ct")
                         .sort("elapsed_s")
                         .rename({"p_ct": f"p_after_{h}", "elapsed_s": f"_e{h}"}),
                         left_on=f"after_{h}", right_on=f"_e{h}",
                         by=["match_id", "round_num"], strategy="backward"))
    # дельта в пользу бросившей стороны: для CT рост P(CT), для T падение P(CT)
    sign = pl.when(pl.col("thrower_side") == "ct").then(1.0).otherwise(-1.0)
    for h in HORIZONS:
        ev = ev.with_columns(
            (sign * (pl.col(f"p_after_{h}") - pl.col("p_before")))
            .alias(f"delta_{h}"))
    return ev


def assign_spots(ev, cents):
    """Детерминированная сетка + подпись ближайшей зоной с разводкой коллизий."""
    cx, cy, cz = (cents["X"].to_numpy(), cents["Y"].to_numpy(),
                  cents["Z"].to_numpy())
    cnames = cents["place"].to_list()

    ev = ev.with_columns(
        gx=(pl.col("X") / GRID_XY).round().cast(pl.Int32),
        gy=(pl.col("Y") / GRID_XY).round().cast(pl.Int32),
        gz=(pl.col("Z") / GRID_Z).round().cast(pl.Int32),
    )
    cells = (ev.group_by("gx", "gy", "gz")
             .agg(pl.col("X").median().alias("mx"),
                  pl.col("Y").median().alias("my"),
                  pl.col("Z").median().alias("mz"),
                  n=pl.len())
             .filter(pl.col("n") >= MIN_SPOT))

    # ближайшая зона по XY + маркеры высоты/направления
    labels, base_names = [], []
    for row in cells.iter_rows(named=True):
        i = int(np.argmin((cx - row["mx"]) ** 2 + (cy - row["my"]) ** 2))
        base = cnames[i]
        dz = row["mz"] - cz[i]
        tag = ""
        if dz > GRID_Z:
            tag = " ↑верх"
        elif dz < -GRID_Z:
            tag = " ↓низ"
        base_names.append(base)
        labels.append((row["gx"], row["gy"], row["gz"], base, tag,
                       row["mx"], row["my"]))

    # разводим оставшиеся дубли направлением от центра зоны
    name_count = {}
    for _, _, _, base, tag, _, _ in labels:
        name_count[base + tag] = name_count.get(base + tag, 0) + 1
    final = {}
    for gx, gy, gz, base, tag, mx, my in labels:
        key = base + tag
        i = cnames.index(base)
        if name_count[key] > 1:
            ang = ""
            if abs(mx - cx[i]) >= abs(my - cy[i]):
                ang = "E" if mx > cx[i] else "W"
            else:
                ang = "N" if my > cy[i] else "S"
            label = f"{base}{tag}·{ang}"
        else:
            label = f"{base}{tag}"
        final[(gx, gy, gz)] = label

    spot_lbl = pl.DataFrame(
        {"gx": [k[0] for k in final], "gy": [k[1] for k in final],
         "gz": [k[2] for k in final], "spot": list(final.values())})
    return ev.join(spot_lbl, on=["gx", "gy", "gz"], how="inner")


def boot_ci(deltas, round_ids):
    """95% ДИ средней дельты бутстрепом по раундам (не по отдельным броскам)."""
    if len(deltas) < 8:
        return (float("nan"), float("nan"))
    order = np.argsort(round_ids, kind="stable")
    d, r = deltas[order], round_ids[order]
    _, starts = np.unique(r, return_index=True)
    groups = np.split(d, starts[1:])            # дельты по раундам
    means = np.array([g.mean() for g in groups])
    sizes = np.array([len(g) for g in groups])
    ng = len(groups)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = RNG.integers(0, ng, ng)
        boot[b] = np.average(means[idx], weights=sizes[idx])
    return (100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5))


def round_key(df):
    return (df["match_id"].cast(pl.Utf8) + "|"
            + df["round_num"].cast(pl.Utf8)).to_numpy()


def _stat(g):
    """Единый расчёт: n, чистые, Δ5с/Δ15с, ДИ15 (бутстреп по раундам), винрейт."""
    gc = g.filter(~pl.col("dirty"))
    d15 = gc["delta_15"].drop_nulls().to_numpy()
    lo, hi = (boot_ci(d15, round_key(gc.drop_nulls(["delta_15"])))
              if len(d15) else (float("nan"), float("nan")))
    return {
        "n": g.height, "clean_n": gc.height,
        "delta5_pp": 100 * ((gc["delta_5"].mean() if gc.height else 0.0) or 0.0),
        "delta15_pp": 100 * (d15.mean() if len(d15) else 0.0),
        "ci15_lo": lo, "ci15_hi": hi,
        "winrate": 100 * (g["thrower_won"].mean() or 0.0),
        "med_sec": g["sec"].median(),
    }


def _ci_str(r):
    return (f"{r['ci15_lo']:+.1f}..{r['ci15_hi']:+.1f}"
            if r["ci15_lo"] == r["ci15_lo"] else "   n/a")


def summarize(ev, util, side, buy_rows, spot_rows):
    sub = ev.filter(pl.col("thrower_side") == side)
    print(f"\n=== {util.upper()} · сторона {side.upper()} "
          f"(всего {sub.height}, чистых {sub.filter(~pl.col('dirty')).height}) ===")

    # 1) ГЛАВНОЕ: разрез по типу закупа — эти раунды играются по-разному
    print(f"  {'закуп':<8} {'n':>5} {'чист':>5} {'Δ5с':>7} {'Δ15с':>7} "
          f"{'ДИ15':>15} {'винрейт':>8} {'мед,с':>6}")
    for buy in BUY_ORDER:
        g = sub.filter(pl.col("buy") == buy)
        if g.height == 0:
            continue
        s = _stat(g)
        print(f"  {buy:<8} {s['n']:>5} {s['clean_n']:>5} "
              f"{s['delta5_pp']:>+7.2f} {s['delta15_pp']:>+7.2f} "
              f"{_ci_str(s):>15} {s['winrate']:>7.1f}% {s['med_sec']:>6.0f}")
        buy_rows.append({"utility": util, "side": side, "buy": buy, **s})

    # 2) топ-споты ВНУТРИ фулл-бая (там основной объём и смысл детализации)
    full = sub.filter(pl.col("buy") == "full")
    rows = []
    for spot in full["spot"].unique().to_list():
        g = full.filter(pl.col("spot") == spot)
        if g.height < MIN_SPOT:
            continue
        rows.append({"spot": spot, **_stat(g)})
    rows.sort(key=lambda r: -r["delta15_pp"])
    if rows:
        print("  споты (фулл-бай):")
        for r in rows:
            print(f"    {r['spot']:<18} {r['n']:>5} {r['clean_n']:>5} "
                  f"{r['delta5_pp']:>+7.2f} {r['delta15_pp']:>+7.2f} "
                  f"{_ci_str(r):>15} {r['winrate']:>7.1f}% {r['med_sec']:>6.0f}")
            spot_rows.append({"utility": util, "side": side, "buy": "full", **r})


def main():
    dirs = [d for d in sorted(PARSED.iterdir()) if (d / "_SUCCESS").exists()]
    print(f"матчей: {len(dirs)}")

    bundle = joblib.load(MODEL_DIR / "winprob_v1.joblib")
    ds = add_derived(pl.read_parquet(DATASET))
    p_ct = bundle["model"].predict_proba(
        ds.select(FEATURES).to_numpy().astype(np.float64))[:, 1]
    probs = (ds.select("match_id", "round_num", "elapsed_s", "y_ct_win")
             .with_columns(p_ct=pl.Series(p_ct)))
    outcomes = probs.group_by("match_id", "round_num").agg(
        y_ct=pl.col("y_ct_win").first())
    buys = buy_types(ds)

    cents = place_centroids(dirs)
    buy_rows, spot_rows = [], []
    for util, fname in UTILITIES.items():
        ev = collect_events(dirs, fname)
        ev = attach_deltas(ev, probs).drop_nulls(["p_before"])
        ev = assign_spots(ev, cents)
        ev = ev.with_columns(phase=phase_expr())
        ev = ev.join(buys, on=["match_id", "round_num", "thrower_side"], how="left")
        ev = ev.join(outcomes, on=["match_id", "round_num"]).with_columns(
            thrower_won=pl.when(pl.col("thrower_side") == "ct")
            .then(pl.col("y_ct")).otherwise(~pl.col("y_ct")).cast(pl.Int8))
        for side in ("t", "ct"):
            summarize(ev, util, side, buy_rows, spot_rows)

    pl.DataFrame(buy_rows).write_parquet(OUT.with_name("utility_by_buy.parquet"))
    pl.DataFrame(spot_rows).write_parquet(OUT)
    print(f"\nсохранено ->\n  {OUT.with_name('utility_by_buy.parquet')} "
          f"({len(buy_rows)} строк утилита×сторона×закуп)"
          f"\n  {OUT} ({len(spot_rows)} строк утилита×сторона×спот, фулл-бай)")


if __name__ == "__main__":
    main()
