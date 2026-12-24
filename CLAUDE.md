# akyl-cs.ai: память проекта

Обновлено 2026-12-25. Код, спеки, модель и лёгкие данные в репо. Тяжёлые данные (ticks, grenades, .dem) вне git.
См. также: README.md, cs2_parsing_spec.md, cs2_smoke_value_spec.md, docs/perf_notes.md.

## Цель
CS2: парсинг демок -> модель win probability -> «карта ценности» гранат (смоки, молотовы) -> факты
для будущего ИИ-тренера (сервис: бэк + фронт, ещё не начат). Только Mirage. LLM демки не анализирует, только оформляет готовые факты.

## Железо автора
RX 5600 XT (RDNA1, без нормального ROCm; GPU для ML не рассчитывать), 16 ГБ DDR4. Всё табличное считается на CPU.

## Стек
awpy 2.0.2 над demoparser2 0.42.2 (ядро на Rust; 0.41.4 падает с EntityNotFound на демках декабря 2026), polars, pandas,
scikit-learn 1.10.0 (HistGradientBoosting), catboost, lightgbm, xgboost, joblib. Версии закреплены в requirements.txt. Лицензии не проверялись.

## Пайплайн (scripts/)
Пути задаёт scripts/cs2data.py. Корень: CS2_DATA_DIR (по умолчанию <репо>/data). Отдельно: CS2_RAW_DIR, CS2_HEAVY_DIR, CS2_STAGING_DIR.
1. download_demos.py (+ backfill_lineups.py, debug_archive.py): HLTV -> raw/*.dem. Паузы 4 и 6 с — защита, не убирать.
2. parse_batch.py: .dem -> staging/<матч>/*.parquet + _SUCCESS (идемпотентно, --force, --one). Колонки приводит к Float64.
3. consolidate.py: staging -> parsed/* (общие таблицы с match_id) + heavy/* (ticks, grenades). Идемпотентно, --force.
4. build_dataset.py: parsed + heavy/ticks -> dataset/snapshots.parquet (снапшот раз в секунду, метка y_ct_win).
5. train_model.py -> models/winprob_v1.joblib; eval_model.py; compare_models.py (5 моделей, GroupKFold по матчам).
6. smoke_map.py: ценность смоков/молотовов -> dataset/utility_by_buy.parquet, utility_value.parquet (нужен heavy/ticks).
7. build_zones.py: heavy/ticks (поле place) -> dataset/map_zones.parquet (23 зоны, центры X/Y/Z) и map_zone_grid.parquet (сетка 64/64/128). zone_at(x, y, z) работает без ticks. Названия игровые, автор подтвердил, что примерно совпадают с колл-аутами. Границы вертикальных зон (Palace, Stairs, Underpass) приблизительные. Для других карт строить заново.
Работают без демок и ticks: train_model, eval_model, compare_models.

## Данные
- В git (data/, ~26 МБ): dataset/ (snapshots 180757 x 44, 105 матчей Mirage, utility_*), parsed/ таблицы match/{matches,rounds,bomb},
  combat/{kills,damages,shots}, economy/purchases, utility/{smokes,infernos} (колонка match_id), logs/parse_log.txt.
- Вне git (.gitignore): data/raw/ (.dem), data/heavy/{ticks,grenades}/<match_id>.parquet (878 МБ), data/staging/.
- Оригиналы на машине автора: D:\softwareEnginnering\cs2-project (raw 207 .dem, 69 ГБ; players/X7RAGE 14 .dem; parsed старого формата, 899 МБ).
- Копия heavy на этой машине: C:\Users\ertai\perf-out\heavy (export CS2_HEAVY_DIR=...). Резерв: C:\Users\ertai\perf-out\data_backup.
- ticks/grenades в git не класть без LFS (лимит GitHub 100 МБ на файл, история не чистится). Решение «пока не нужно» принято автором.
- Репо на GitHub (Yertay-Yergazy/akyl-cs.ai); публичный ли — не проверяли (в данных есть steamid игроков).
- Коммиты делать с noreply-адресом GitHub (настроен локально в репо), настоящую почту в историю не писать. Без слова автора не коммитить.

## Качество модели winprob_v1 (замерено, подробности в docs/perf_notes.md)
- 6-fold CV по матчам: AUC 0.8526, logloss 0.4623 (бейзлайн 0.6931), Brier 0.1555, калибровка хорошая (ECE 0.018).
- По фазам: 0-20 с AUC 0.73, 20-60 с 0.83, 60 с+ 0.88, после плента 0.96. Важнейшие фичи: equip_diff, hp_diff, armor_diff, bank_diff.
- Холдаут на одном новом матче (дек 2026, 29 раундов): AUC 0.880, acc 0.78. Выборка мала, дрейф на нескольких матчах не проверяли.
- compare_models: HistGB 0.8526, LightGBM 0.8532, XGBoost 0.8526, CatBoost 0.8521, LogReg 0.8520, ансамбль 0.8538. Потолок в фичах, не в алгоритме.
- **Ловушка:** если current_equip_value/balance/health/armor остаются UInt32/Int32, equip_diff переполняется
  и AUC падает до 0.68. На инференсе в сервисе приводить типы к Float64, как в parse_batch.
- models/winprob_v1.joblib сохранён в sklearn 1.10.0 (прежняя версия была в 1.9.0).

## Замеры скорости (2026-12-25)
- Парсинг 1 демки (391 МБ): ~10 с, пик RAM 1.8 ГБ. build_dataset: 9 с на 105 матчей. smoke_map: 6.5 с.
- train_model ~14 с, eval_model ~14 с, compare_models ~49 с. Узких мест нет, переписывать на Rust не нужно (парсер и polars уже Rust).
- Инструменты замера вне репо: C:\Users\ertai\perf-scripts, venv C:\Users\ertai\perf-venv, вывод C:\Users\ertai\perf-out.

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
- Дрейф модели на нескольких свежих матчах; новые фичи (тайминги утилиты, запас гранат, позиции после первых киллов).
- Маленький n на многих спотах (<100 чистых окон): выводы только с ДИ; корреляция != причина.
- join_asof: UserWarning про sortedness в build_dataset.py — проверить.
