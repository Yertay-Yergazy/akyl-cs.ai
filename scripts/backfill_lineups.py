# -*- coding: utf-8 -*-
"""Разовый бэкфилл: дописывает составы (lineups) в манифест для уже скачанных матчей."""
import time

from curl_cffi import requests
from bs4 import BeautifulSoup

from download_demos import (PAGE_DELAY, extract_lineups, get, load_manifest,
                            log, save_manifest)


def main():
    manifest = load_manifest()
    session = requests.Session()
    todo = [(mid, e) for mid, e in manifest.items()
            if e.get("status") == "ok" and not e.get("lineups")]
    log(f"backfilling lineups for {len(todo)} matches")

    for mid, entry in todo:
        r = get(session, entry["url"])
        lineups = extract_lineups(BeautifulSoup(r.text, "html.parser"))
        n = sum(len(l["players"]) for l in lineups)
        log(f"  {mid} {entry.get('teams')}: {len(lineups)} teams, {n} players")
        entry["lineups"] = lineups
        save_manifest(manifest)
        time.sleep(PAGE_DELAY)

    log("backfill done")


if __name__ == "__main__":
    main()
