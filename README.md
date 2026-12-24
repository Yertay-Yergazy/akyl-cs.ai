# akyl-cs.ai

Анализ демок CS2 на карте Mirage: от `.dem` до модели вероятности победы и карты ценности гранат. Это основа будущего ИИ-тренера. Сервис (FastAPI + фронт) ещё не начат.

## Что уже есть

| Этап | Результат |
|---|---|
| Парсинг демок (awpy + demoparser2) | таблицы раундов, киллов, урона, гранат, покупок, бомбы |
| Датасет | `data/dataset/snapshots.parquet`: 180 757 снапшотов (раз в секунду), 105 матчей, метка `y_ct_win` |
| Модель `winprob_v1` | HistGradientBoosting, 30 фич. CV по матчам: AUC 0,853, logloss 0,462, калибровка хорошая |
| Зоны карты | `map_zones.parquet`, `map_zone_grid.parquet`: 23 игровые зоны Mirage по координатам, `zone_at(x, y, z)` в `scripts/build_zones.py` (работает без ticks) |
| Карта гранат | `utility_value.parquet`, `utility_by_buy.parquet`: как смоки и молотовы сдвигают вероятность победы по спотам и типам закупа |

Подробности и замеры: `docs/perf_notes.md`. Память проекта: `CLAUDE.md`. Спеки: `cs2_parsing_spec.md`, `cs2_smoke_value_spec.md`.

## Быстрый старт

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_model.py      # CV и обучение, пишет models/winprob_v1.joblib
python scripts/eval_model.py       # срезы по фазам раунда и ситуациям
python scripts/compare_models.py   # HistGB / LightGBM / XGBoost / CatBoost / LogReg
```

Эти три скрипта работают прямо из репо, демки не нужны.

## Данные и пути

Все пути задаёт `scripts/cs2data.py`. Корень данных: `CS2_DATA_DIR` (по умолчанию `data/` в репо).

| Переменная | Что | По умолчанию |
|---|---|---|
| `CS2_DATA_DIR` | корень данных | `<репо>/data` |
| `CS2_RAW_DIR` | сырые `.dem` | `<data>/raw` |
| `CS2_HEAVY_DIR` | `ticks` и `grenades` | `<data>/heavy` |
| `CS2_STAGING_DIR` | вывод `parse_batch` | `<data>/staging` |

Структура `data/`:

```
data/
  dataset/   snapshots.parquet, utility_by_buy.parquet, utility_value.parquet   (в git)
  parsed/    match/{matches,rounds,bomb}  combat/{kills,damages,shots}
             economy/purchases            utility/{smokes,infernos}              (в git, колонка match_id)
  logs/      parse_log.txt                                                       (в git)
  raw/       .dem                                                                (не в git)
  heavy/     ticks/<match>.parquet, grenades/<match>.parquet, ~880 МБ            (не в git)
  staging/   <match>/*.parquet, вывод parse_batch                                (не в git)
```

`ticks` и `grenades` в git нет. Без них не запустятся `build_dataset.py` и `smoke_map.py` (нужны позиции игроков). Задай `CS2_HEAVY_DIR` или перепарси демки.

## Пайплайн

```
download_demos.py  ->  raw/*.dem
parse_batch.py     ->  staging/<match>/*.parquet
consolidate.py     ->  parsed/*  +  heavy/*
build_dataset.py   ->  dataset/snapshots.parquet
train_model.py     ->  models/winprob_v1.joblib
smoke_map.py       ->  dataset/utility_*.parquet
build_zones.py     ->  dataset/map_zones.parquet, map_zone_grid.parquet
```

- `download_demos.py`: GOTV-демки с HLTV (Mirage). Паузы между запросами не убирать, это защита.
- `parse_batch.py`: идемпотентный, флаги `--force`, `--one`. Типы колонок приводятся к Float64, иначе `equip_diff` переполняется и качество падает.
- `consolidate.py`: собирает общие таблицы, идемпотентный, `--force` пересобирает матчи.
- `explore.py`, `debug_archive.py`, `backfill_lineups.py`: разовые служебные скрипты.

## Ограничения

- Только Mirage, 105 матчей (июль 2026), демки профессионального и полупрофессионального уровня.
- Ранние секунды раунда предсказываются хуже: AUC 0,73 в первые 20 с, 0,96 после плента.
- Карта гранат показывает корреляцию с вероятностью победы, а не причинность. Часть спотов набрана на малой выборке, смотри доверительные интервалы.
- Рекомендации тренера в сервисе будут строиться из готовых фактов. LLM демки не анализирует.

## Версии

Python 3.12, demoparser2 0.42.2 (0.41.4 падает на демках декабря 2026), scikit-learn 1.10.0. Модель сохранена в этой версии sklearn.
