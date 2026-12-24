# -*- coding: utf-8 -*-
r"""
Качает GOTV-демки с HLTV (фильтр: de_mirage, 2026) в E:\softwareEnginnering\cs2-project\raw\.

Проблема BO3: HLTV отдаёт один .rar на матч со всеми картами. Решение:
качаем архив во временную папку, распаковываем через 7-Zip только *mirage*.dem,
архив и остальные карты удаляем. Трафик тратится на весь архив (иначе никак),
на диске остаётся только мираж.

Запуск:
    python download_demos.py --limit 15
Повторный запуск пропускает уже скачанные матчи (манифест downloaded.json).
"""

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from curl_cffi import requests

BASE = "https://www.hltv.org"
# URL с startDate/endDate ловит 403 от Cloudflare; без дат — работает.
# Результаты идут от новых к старым, поэтому просто останавливаемся,
# когда заголовки дат уходят раньше MIN_YEAR.
RESULTS_URL = BASE + "/results?map=de_mirage"
MIN_YEAR = 2026
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2data import RAW_DIR  # noqa: E402
TMP_DIR = RAW_DIR / "_tmp"
MANIFEST = RAW_DIR / "downloaded.json"
SEVEN_ZIP = r"C:\Program Files\7-Zip\7z.exe"

IMPERSONATE = "chrome131"
PAGE_DELAY = 4          # пауза между запросами страниц, сек
DOWNLOAD_DELAY = 6      # пауза между скачиваниями демок, сек


sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(msg):
    print(msg, flush=True)


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {}


def save_manifest(m):
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def get(session, url, **kw):
    """GET с ретраями на случай разовых 403 от Cloudflare."""
    for attempt in range(4):
        r = session.get(url, impersonate=IMPERSONATE, timeout=60, **kw)
        if r.status_code == 200:
            return r
        log(f"  ! HTTP {r.status_code} for {url}, retry {attempt + 1}/4")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url} after retries")


def collect_matches(session, pages):
    """Собирает [(match_id, match_url)] со страниц результатов, только за MIN_YEAR+."""
    matches = []
    seen = set()
    for page in range(pages):
        url = RESULTS_URL + (f"&offset={page * 100}" if page else "")
        log(f"[results] page {page + 1}: {url}")
        r = get(session, url)
        soup = BeautifulSoup(r.text, "html.parser")
        sublists = soup.select("div.results-sublist")
        if not sublists:
            log("  no more results, stopping")
            break
        for sub in sublists:
            headline = sub.select_one(".standard-headline")
            title = headline.get_text(strip=True) if headline else ""
            ym = re.search(r"(\d{4})\s*$", title)
            if not ym:
                continue  # блок "Big results" и т.п. — без даты, пропускаем
            if int(ym.group(1)) < MIN_YEAR:
                log(f"  reached {title!r}, older than {MIN_YEAR} — stopping")
                return matches
            for a in sub.select("div.result-con a.a-reset[href^='/matches/']"):
                m = re.match(r"/matches/(\d+)/", a["href"])
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    matches.append((m.group(1), BASE + a["href"]))
        time.sleep(PAGE_DELAY)
    return matches


def extract_lineups(soup):
    """Составы с HLTV player id — задел под скилловые фичи (рейтинг на дату матча).

    Связка с демками: nick <-> name из таблиц демки, hltv_id -> страница игрока.
    """
    lineups = []
    for div in soup.select("div.lineup"):
        team_a = div.select_one("a[href^='/team/']")
        team = team_a.get_text(strip=True) if team_a else "unknown"
        players, seen = [], set()
        for a in div.select("a[href^='/player/']"):
            m = re.match(r"/player/(\d+)/", a["href"])
            if not m or m.group(1) in seen:
                continue
            nick = a.get_text(strip=True)
            if nick:
                seen.add(m.group(1))
                players.append({"hltv_id": int(m.group(1)), "nick": nick})
        if players:
            lineups.append({"team": team, "players": players})
    return lineups


def parse_match_page(session, match_url):
    """Возвращает (demo_url, team1, team2, date_str, lineups); demo_url=None если демки нет."""
    r = get(session, match_url)
    soup = BeautifulSoup(r.text, "html.parser")

    demo_a = soup.select_one("a[href^='/download/demo/']")
    demo_url = BASE + demo_a["href"] if demo_a else None

    teams = [t.get_text(strip=True) for t in soup.select("div.teamName")][:2]
    while len(teams) < 2:
        teams.append("unknown")

    date_str = ""
    date_div = soup.select_one("div.date[data-unix]")
    if date_div:
        ts = int(date_div["data-unix"]) // 1000
        date_str = time.strftime("%Y-%m-%d", time.gmtime(ts))

    return demo_url, teams[0], teams[1], date_str, extract_lineups(soup)


def sanitize(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^A-Za-z0-9\-]+", "-", name.strip()).strip("-")
    return name.lower() or "unknown"


def download_file(session, url, dest, attempts=5):
    """Стриминг больших файлов на диск с докачкой после обрыва (HTTP Range)."""
    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            r = session.get(url, impersonate=IMPERSONATE, timeout=1800,
                            stream=True, headers=headers)
            try:
                if offset and r.status_code == 206:
                    mode = "ab"          # сервер продолжил с места обрыва
                elif r.status_code == 200:
                    mode = "wb"          # Range не поддержан — качаем заново
                else:
                    raise RuntimeError(f"HTTP {r.status_code} downloading {url}")
                with open(part, mode) as f:
                    for chunk in r.iter_content():
                        f.write(chunk)
            finally:
                r.close()
            if dest.exists():
                dest.unlink()
            part.rename(dest)
            return dest.stat().st_size
        except Exception as e:
            last_err = e
            have = part.stat().st_size / 1e6 if part.exists() else 0
            log(f"  ! download attempt {attempt + 1}/{attempts} failed "
                f"({have:.0f} MB on disk): {e}")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"download failed after {attempts} attempts: {last_err}")


def dem_is_mirage(path):
    """Имя карты лежит в заголовке демки в первых килобайтах файла."""
    with open(path, "rb") as f:
        return b"de_mirage" in f.read(16384)


def extract_mirage(archive, match_tag):
    """Распаковывает мираж из архива, переименовывает, чистит.

    Сначала пробует по имени файла (*mirage*); если внутри архива файлы
    названы без карты (бывает у BO1 и некоторых турниров) — распаковывает
    все .dem и определяет мираж по заголовку демки.
    """
    # -r обязателен: в части архивов демки лежат в подпапке (Downloads\...),
    # без него маска применяется только к корню архива
    out = subprocess.run(
        [SEVEN_ZIP, "e", str(archive), f"-o{TMP_DIR}", "*mirage*", "-y", "-r"],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        log(f"  ! 7z error: {out.stderr.strip() or out.stdout.strip()}")
        return []
    extracted = list(TMP_DIR.glob("*mirage*.dem"))
    # имена файлов в архивах HLTV бывают перепутаны (например, "mirage" в имени,
    # а внутри нюк) — всегда проверяем карту по заголовку демки
    for dem in extracted[:]:
        if not dem_is_mirage(dem):
            log(f"  ! {dem.name} named mirage but header says another map, dropping")
            dem.unlink()
            extracted.remove(dem)
    if not extracted:
        log("  no *mirage* filename in archive, extracting all and sniffing headers ...")
        out = subprocess.run(
            [SEVEN_ZIP, "e", str(archive), f"-o{TMP_DIR}", "*.dem", "-y", "-r"],
            capture_output=True, text=True,
        )
        if out.returncode != 0:
            log(f"  ! 7z error: {out.stderr.strip() or out.stdout.strip()}")
            return []
        for dem in TMP_DIR.glob("*.dem"):
            if dem_is_mirage(dem):
                extracted.append(dem)
            else:
                dem.unlink()
    final_paths = []
    for i, dem in enumerate(extracted):
        suffix = f"_{i + 1}" if len(extracted) > 1 else ""
        final = RAW_DIR / f"{match_tag}{suffix}.dem"
        if final.exists():
            final.unlink()
        dem.rename(final)
        final_paths.append(final)
    return final_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=15, help="сколько матчей скачать за запуск")
    ap.add_argument("--pages", type=int, default=3, help="сколько страниц результатов просмотреть")
    args = ap.parse_args()

    if not Path(SEVEN_ZIP).exists():
        sys.exit("7-Zip not found at " + SEVEN_ZIP)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    session = requests.Session()
    matches = collect_matches(session, args.pages)
    log(f"[results] found {len(matches)} mirage matches, "
        f"{sum(1 for mid, _ in matches if mid in manifest)} already in manifest")

    done = 0
    for match_id, match_url in matches:
        if done >= args.limit:
            break
        if manifest.get(match_id, {}).get("status") in ("ok", "no_demo"):
            continue

        log(f"[match {match_id}] {match_url}")
        try:
            demo_url, t1, t2, date_str, lineups = parse_match_page(session, match_url)
        except Exception as e:
            log(f"  ! match page failed: {e}")
            continue

        if not demo_url:
            log("  no GOTV demo link (maybe not uploaded yet), skipping")
            manifest[match_id] = {"status": "no_demo", "url": match_url}
            save_manifest(manifest)
            continue

        # match_id в имени — иначе две разные игры тех же команд в один день
        # (двойной круг, переигровка) затёрли бы друг друга
        match_tag = f"{sanitize(t1)}_vs_{sanitize(t2)}_mirage_{date_str or ''}_{match_id}".replace("__", "_")
        archive = TMP_DIR / f"{match_id}.rar"
        log(f"  downloading demo archive ({t1} vs {t2}, {date_str}) ...")
        try:
            t0 = time.time()
            size = download_file(session, demo_url, archive)
            log(f"  got {size / 1e6:.0f} MB in {time.time() - t0:.0f}s, extracting mirage ...")
            dems = extract_mirage(archive, match_tag)
        except Exception as e:
            log(f"  ! download/extract failed, will retry next run: {e}")
            manifest[match_id] = {"status": "download_failed", "url": match_url}
            save_manifest(manifest)
            continue  # cleanup в finally всё равно выполнится
        finally:
            if archive.exists():
                archive.unlink()
            for leftover in TMP_DIR.glob("*"):
                leftover.unlink(missing_ok=True)

        if dems:
            log(f"  OK: {', '.join(d.name for d in dems)}")
            manifest[match_id] = {
                "status": "ok",
                "url": match_url,
                "files": [d.name for d in dems],
                "teams": [t1, t2],
                "date": date_str,
                "lineups": lineups,
            }
            done += 1
        else:
            log("  ! no mirage .dem found inside archive")
            manifest[match_id] = {"status": "no_mirage_in_archive", "url": match_url}
        save_manifest(manifest)
        time.sleep(DOWNLOAD_DELAY)

    log(f"\nDone: {done} new matches downloaded this run.")
    total_dems = len(list(RAW_DIR.glob("*.dem")))
    log(f"Total .dem files in raw/: {total_dems}")


if __name__ == "__main__":
    main()
