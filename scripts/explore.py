# -*- coding: utf-8 -*-
"""Задача 1.2: распарсить одну демку и изучить структуры данных."""
import sys
from pathlib import Path

from awpy import Demo

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import RAW_DIR  # noqa: E402

dem_path = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RAW_DIR.glob("*.dem"))[0]
print(f"parsing: {dem_path.name} ({dem_path.stat().st_size / 1e6:.0f} MB)\n")

dem = Demo(dem_path)
if hasattr(dem, "parse") and callable(getattr(dem, "parse")):
    dem.parse()

print("=== header ===")
print(dem.header)

for name in ["rounds", "kills", "damages", "ticks", "grenades", "bomb", "smokes", "infernos", "shots"]:
    df = getattr(dem, name, None)
    if df is None:
        print(f"\n=== {name}: None ===")
        continue
    print(f"\n=== {name}: {df.shape[0]} rows x {df.shape[1]} cols ===")
    print("columns:", list(df.columns))
    print(df.head(3))
