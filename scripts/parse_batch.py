# -*- coding: utf-8 -*-
r"""
Задачи 1.3–1.4: пакетный парсинг демок из raw\ в parquet-таблицы в parsed\.

На каждую демку — папка parsed\{имя_демки}\ с файлами:
    header.json, rounds.parquet, kills.parquet, damages.parquet,
    ticks.parquet, grenades.parquet, bomb.parquet, smokes.parquet,
    infernos.parquet, shots.parquet, _SUCCESS (маркер завершения)

Повторный запуск пропускает демки с маркером _SUCCESS (идемпотентность).
Лог — в консоль и parsed\parse_log.txt.

Запуск:  python parse_batch.py [--force]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from awpy import Demo

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import LOG_DIR, RAW_DIR, STAGING_DIR  # noqa: E402
LOG_FILE = LOG_DIR / "parse_log.txt"

TABLES = ["rounds", "kills", "damages", "ticks", "grenades",
          "bomb", "smokes", "infernos", "shots"]
ALL_TABLES = TABLES + ["purchases"]  # purchases пишется отдельно от атрибутов Demo

# экономика: деньги, стоимость обвеса, броня/шлем/дефуза — добавляются колонками в ticks
PLAYER_PROPS = ["balance", "current_equip_value", "armor_value",
                "has_helmet", "has_defuser"]

PARSE_TIMEOUT = 900  # сек на одну демку; больше — считаем зависшей


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_one(dem_path, out_dir):
    dem = Demo(dem_path)
    if hasattr(dem, "parse") and callable(getattr(dem, "parse")):
        dem.parse(player_props=PLAYER_PROPS)

    header = dict(dem.header)
    if header.get("map_name") != "de_mirage":
        log(f"  ! WARNING: map is {header.get('map_name')}, not de_mirage")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "header.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=2), encoding="utf-8")

    import polars as pl

    shapes = {}
    for name in TABLES:
        df = getattr(dem, name, None)
        if df is None:
            log(f"  table {name}: missing, skipped")
            continue
        # числовые пропсы игрока (health/armor/balance/equip_value) гуляют между
        # Int и Float64 в зависимости от того, есть ли в демке события без
        # атакера/ассистера (NaN) — нормализуем к Float64, иначе конкатенация
        # демок в один датафрейм упадёт
        prop_suffixes = ("health", "armor", "balance", "current_equip_value",
                         "dmg_health_real")
        prop_cols = [c for c in df.columns
                     if c in prop_suffixes or c.endswith(tuple("_" + s for s in prop_suffixes))]
        if prop_cols:
            df = df.with_columns([pl.col(c).cast(pl.Float64) for c in prop_cols])
        df.write_parquet(out_dir / f"{name}.parquet")
        shapes[name] = df.shape

    # покупки (item_purchase) awpy не отдаёт — берём напрямую из demoparser2
    from demoparser2 import DemoParser
    purchases = DemoParser(str(dem_path)).parse_event("item_purchase")
    purchases.to_parquet(out_dir / "purchases.parquet")
    shapes["purchases"] = purchases.shape

    return shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="перепарсить даже готовые")
    ap.add_argument("--one", help="служебный режим: распарсить одну демку (дочерний процесс)")
    args = ap.parse_args()

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.one:
        # дочерний режим: парсим одну демку, любые падения (включая жёсткие
        # креши нативного парсера) остаются в этом процессе
        dem_path = Path(args.one)
        out_dir = STAGING_DIR / dem_path.stem
        t0 = time.time()
        shapes = parse_one(dem_path, out_dir)
        (out_dir / "_SUCCESS").touch()
        rows = ", ".join(f"{k}={v[0]}" for k, v in shapes.items() if k != "ticks")
        ticks = shapes.get("ticks", (0,))[0]
        log(f"  OK in {time.time() - t0:.0f}s: ticks={ticks}, {rows}")
        return
    dems = sorted(RAW_DIR.glob("*.dem"))
    log(f"=== batch start: {len(dems)} demos in raw/ ===")

    ok, skipped, failed = 0, 0, []
    columns_signature = {}   # таблица -> {подпись колонок: [демки]} для проверки консистентности

    for dem_path in dems:
        out_dir = STAGING_DIR / dem_path.stem
        if not args.force and (out_dir / "_SUCCESS").exists():
            skipped += 1
            continue

        log(f"parsing {dem_path.name} ({dem_path.stat().st_size / 1e6:.0f} MB) ...")
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--one", str(dem_path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=PARSE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            log(f"  FAILED: timeout after {PARSE_TIMEOUT}s")
            failed.append(dem_path.name)
            continue

        if proc.returncode != 0:
            # ненулевой код — исключение или жёсткий креш нативного парсера
            tail = (proc.stderr or "").strip().splitlines()[-5:]
            log(f"  FAILED: exit code {proc.returncode}")
            for line in tail:
                log(f"    {line}")
            failed.append(dem_path.name)
            continue

        # дочерний процесс уже записал свою OK-строку в лог-файл;
        # дублируем её только в консоль
        for line in (proc.stdout or "").strip().splitlines():
            if "OK in" in line:
                print(line, flush=True)
        ok += 1

    # проверка консистентности колонок (задача 1.5)
    import polars as pl
    log("--- column consistency check ---")
    for name in ALL_TABLES:
        sigs = {}
        for out_dir in sorted(STAGING_DIR.iterdir()):
            pq = out_dir / f"{name}.parquet"
            if pq.exists():
                # порядок колонок может гулять между демками — сравниваем множество (имя, тип)
                cols = frozenset(
                    (n, str(t)) for n, t in pl.read_parquet_schema(pq).items())
                sigs.setdefault(cols, []).append(out_dir.name)
        if len(sigs) == 1:
            log(f"  {name}: consistent ({len(next(iter(sigs)))} cols)")
        elif len(sigs) > 1:
            log(f"  ! {name}: {len(sigs)} different column sets!")
            for cols, dirs in sigs.items():
                log(f"    {len(cols)} cols in {len(dirs)} demos, e.g. {dirs[0]}")

    log(f"=== batch done: {ok} parsed, {skipped} skipped, {len(failed)} failed ===")
    for f in failed:
        log(f"  failed: {f}")


if __name__ == "__main__":
    main()
