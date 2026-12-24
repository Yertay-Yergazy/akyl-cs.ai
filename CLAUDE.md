# akyl-cs.ai: память проекта

Обновлено 2026-12-25. В репо только код и спеки. Данные на текущей машине недоступны (см. «Данные»).
См. также: cs2_parsing_spec.md, cs2_smoke_value_spec.md, docs/perf_notes.md.

## Цель
CS2: парсинг демок -> модель win probability -> «карта ценности» гранат (смоки, молотовы) -> факты
для будущего ИИ-тренера (сервис: бэк + фронт, ещё не начат). Только карта Mirage. LLM демки не анализирует,
только оформляет готовые факты.

## Железо автора
RX 5600 XT (RDNA1, без нормального ROCm; GPU для ML не рассчитывать), 16 ГБ DDR4. Всё табличное считается на CPU.

## Стек
awpy 2.0.2 (надстройка) над demoparser2 (ядро на Rust, открытый), polars, pandas, scikit-learn
(HistGradientBoosting), catboost, lightgbm/xgboost (в compare_models), joblib. Лицензии не проверялись.
**Версия demoparser2:** в requirements.txt закреплён 0.41.4. На демках декабря 2026 она падает
с `EntityNotFound` (awpy.parse_events); 0.42.2 парсит нормально. requirements.txt ещё НЕ обновлён.

## Пайплайн и скрипты (scripts/)
1. download_demos.py / backfill_lineups.py / debug_archive.py: скачивание с HLTV (паузы 4 и 6 с — защита, не убирать).
2. parse_batch.py: .dem -> parsed/{демка}/*.parquet + _SUCCESS (идемпотентно, флаги --force, --one).
3. build_dataset.py: parsed -> dataset/snapshots.parquet (снапшот раз в секунду, метка y_ct_win).
4. train_model.py -> models/winprob_v1.joblib; eval_model.py, compare_models.py (сравнение 5 моделей, GroupKFold по матчам).
5. smoke_map.py: ценность смоков/молотовов -> dataset/utility_by_buy.parquet, utility_value.parquet.
Пути в скриптах зашиты на E:\softwareEnginnering\cs2-project\{raw,parsed,dataset}; аргументов нет.

## Данные (НЕ в репо, на этой машине их нет)
Видели 2026-12-25 на D:\softwareEnginnering\cs2-project (теперь недоступен):
- raw/: 207 .dem, 69 ГБ; players/X7RAGE: 14 .dem; parsed/: 114 папок, 899 МБ
  (ticks 716 МБ, grenades 162 МБ, остальное ~20 МБ); dataset/snapshots.parquet 4.8 МБ (105 матчей в smoke_map).
- В git данных нет (.gitignore: venv, __pycache__, *.pyc, .env). Решение «как хранить» не принято.
- На другой машине можно запускать только то, что мы перенесли; иначе скрипты не найдут данные.

## Замеры (реальные, 2026-12-25; подробнее docs/perf_notes.md)
- Парсинг 1 демки (391 МБ): ~10 с, пик RAM 1.8 ГБ. Не узкое место.
- build_match: 0.16 с/матч. smoke_map на 105 матчах: 6.5 с, пик 1.3 ГБ (бутстреп ~1.25 с).
- Для вывода «переписывать на Rust» оснований нет: парсер и polars уже Rust.
- НЕ измерено: train_model, eval_model, compare_models (ожидаемо самые тяжёлые: 30 обучений).
- Локальные инструменты замера (вне репо, на машине ertai): C:\Users\ertai\perf-scripts\{prof_parse,prof_build,prof_script}.py,
  venv C:\Users\ertai\perf-venv, вывод C:\Users\ertai\perf-out.

## Онтология (сущности и связи)
- **Match** (демка .dem, карта de_mirage) 1→N **Round** (round_num, freeze_end, end, winner, bomb_plant, bomb_site).
- **Round** 1→N **Tick** (игроки: side, health, armor, balance, current_equip_value, X, Y, Z, place, steamid), 64 тика/с.
- **Round** 1→N **Kill**, **Damage**, **Shot**, **Purchase**, **Bomb event**; **Grenade** (траектория) → **Smoke**/**Inferno** (детонация; у флешек детонации нет).
- **Snapshot** = кадр раунда раз в секунду (alive/hp/экономика/зоны по сторонам) → метка y_ct_win.
- **WinProbModel** (HistGB, winprob_v1) предсказывает P(win) по Snapshot.
- **UtilityThrow** (Smoke/Molotov) → дельта P(win) бросившей стороны (горизонты 5 с и 15 с).
  Атрибуты: **Spot** (сетка X/Y 256 + Z 128, подпись = ближайшая зона + высота + направление),
  **Phase** (default/mid/execute/postplant), **BuyType** (eco <2000, force 2000-4000, full >=4000 $/игрок, pistol r1/r13),
  «чистое окно» (без киллов внутри), доверительный интервал (бутстреп 95% по РАУНДАМ, 1000 ресэмплов).
- Зоны Mirage: A / MID (core + CT-часть) / B по полю `place`.

## Открыто
- Флешки, тепловая карта на радаре, impact_report.py, сервис (FastAPI + фронт), другие карты.
- Калибровка winprob_v1 не проверялась нами; models/winprob_v1.joblib не открывался.
- Маленький n на многих спотах (<100 чистых окон): выводы только с ДИ; корреляция != причинность.
- join_asof: UserWarning про sortedness (build_dataset.py ~112-121) — проверить.

## Данные в репо (data/, добавлено 2026-12-25)
- data/dataset/: snapshots.parquet (180757 x 44, 105 матчей Mirage), utility_by_buy.parquet, utility_value.parquet.
- data/parsed/{матч}/: все таблицы КРОМЕ ticks.parquet и grenades.parquet (header.json, rounds, kills, damages,
  bomb, smokes, infernos, shots, purchases, _SUCCESS), 106 папок, ~26 МБ всего. data/parsed/parse_log.txt.
- ticks.parquet (716 МБ) и grenades.parquet (162 МБ) в репо НЕТ намеренно: остаются на D:\...\parsed, либо перепарсить из raw.
  Без ticks не пересобрать build_dataset.py и place_centroids в smoke_map.py. Сырые демки (207 шт, 69 ГБ) тоже вне репо.
- Пути в scripts/ всё ещё зашиты на E:\...; для работы из репо их надо переключить на data/ (ещё не сделано).
- Не копировать ticks/grenades в git без LFS (лимит GitHub 100 МБ на файл, история не чистится).

## Структура данных (обновлено 2026-12-25) — заменяет блок "Данные в репо" выше
Пути задаёт scripts/cs2data.py. Корень: CS2_DATA_DIR (по умолчанию <репо>/data). Отдельно: CS2_RAW_DIR, CS2_HEAVY_DIR, CS2_STAGING_DIR.
- data/dataset/: snapshots.parquet, utility_by_buy.parquet, utility_value.parquet
- data/parsed/ (в git, ~11 МБ, колонка match_id во всех): match/{matches,rounds,bomb}, combat/{kills,damages,shots}, economy/purchases, utility/{smokes,infernos}
- data/logs/parse_log.txt
- Вне git: data/raw/ (.dem), data/heavy/{ticks,grenades}/<match_id>.parquet (878 МБ), data/staging/<match_id>/ (вывод parse_batch)
- Поток: download_demos -> raw; parse_batch -> staging; consolidate.py -> parsed/* + heavy/*; build_dataset -> snapshots; train_model -> models; smoke_map -> utility_*.
- Копия heavy на этой машине: C:\Users\ertai\perf-out\heavy (export CS2_HEAVY_DIR=...).
- Проверено: build_dataset даёт тот же снапшот (180757 строк), train_model тот же CV (AUC 0.8526), smoke_map те же числа.
- requirements.txt: добавлены scikit-learn 1.10.0, lightgbm, xgboost, catboost, joblib, threadpoolctl; demoparser2 0.42.2. models/winprob_v1.joblib переобучен под sklearn 1.10.0.
