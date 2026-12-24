# -*- coding: utf-8 -*-
"""Разбор проблемного архива: что внутри и какие карты в заголовках демок."""
import subprocess
import sys
from pathlib import Path

from curl_cffi import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "https://www.hltv.org"
MATCH_ID = sys.argv[1] if len(sys.argv) > 1 else "2395905"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import RAW_DIR  # noqa: E402
DEBUG_DIR = RAW_DIR / "_debug"
SEVEN_ZIP = r"C:\Program Files\7-Zip\7z.exe"

DEBUG_DIR.mkdir(parents=True, exist_ok=True)
archive = DEBUG_DIR / f"{MATCH_ID}.rar"

MATCH_URL = sys.argv[2] if len(sys.argv) > 2 else \
    f"{BASE}/matches/{MATCH_ID}/mai-tai-vs-saw-youngsters-cct-2026-europe-series-5-closed-qualifier"

session = requests.Session()
if not archive.exists():
    import re
    page = session.get(MATCH_URL, impersonate="chrome131", timeout=60)
    print("match page status:", page.status_code)
    m = re.search(r'href="(/download/demo/\d+)"', page.text)
    if not m:
        sys.exit("no demo link on match page")
    demo_url = BASE + m.group(1)
    print(f"downloading {demo_url} ...")
    r = session.get(demo_url, impersonate="chrome131",
                    timeout=1800, stream=True)
    print("status:", r.status_code)
    print("content-disposition:", r.headers.get("content-disposition"))
    with open(archive, "wb") as f:
        for chunk in r.iter_content():
            f.write(chunk)
    r.close()
print("archive size:", archive.stat().st_size)

print("\n=== 7z listing ===")
out = subprocess.run([SEVEN_ZIP, "l", str(archive)], capture_output=True, text=True)
print(out.stdout)
print(out.stderr)

print("=== extracting all ===")
out = subprocess.run([SEVEN_ZIP, "e", str(archive), f"-o{DEBUG_DIR}", "-y"],
                     capture_output=True, text=True)
print(out.stdout[-500:])

for f in sorted(DEBUG_DIR.iterdir()):
    if f == archive:
        continue
    head = f.read_bytes()[:16384]
    maps = [m for m in (b"de_mirage", b"de_inferno", b"de_nuke", b"de_dust2",
                        b"de_ancient", b"de_anubis", b"de_train", b"de_overpass",
                        b"de_vertigo", b"de_cache") if m in head]
    print(f.name, f.stat().st_size, "->", [m.decode() for m in maps], "| first bytes:", head[:16])
