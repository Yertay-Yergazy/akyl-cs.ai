# -*- coding: utf-8 -*-
"""Задача 1.2: распарсить одну демку и изучить структуры данных."""
import sys
from pathlib import Path

from awpy import Demo

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW_DIR = Path(r"E:\softwareEnginnering\cs2-project\raw")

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
