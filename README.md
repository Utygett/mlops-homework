# Капустин Николай Александрович

# Домашние задания по MLOps

## ДЗ1. ML-пайплайн и Docker

Проект предсказывает цену аренды жилья (`price`) по характеристикам объявления. Это задача регрессии. Предобработка и модель объединены в один sklearn Pipeline, который обучается в контейнере и отдаётся через FastAPI.

Метрики на тесте: MAE 89.7, RMSE 338.8, R² 0.26.

### Данные

- Хранилище: Yandex Object Storage.
- Бакет: `mlops26-course-bucket`.
- Ключ объекта: `prepared/listings.csv`.
- S3 URI: `s3://mlops26-course-bucket/prepared/listings.csv`.

Данные читаются напрямую из S3 через `boto3`, ручное скачивание не нужно.

### Структура

- `notebooks/01_training.ipynb` — обучение модели.
- `notebooks/02_pipeline.ipynb` — sklearn Pipeline и сохранение в `model.pkl`.
- `train/` — скрипт пакетного обучения `train.py` и его Dockerfile.
- `api/` — FastAPI-приложение `app.py` и его Dockerfile.
- `compose.yaml` — сервисы `train` и `api` с общим томом `model-data`.
- `request.json` — пример запроса к API.
- `.env.example` — шаблон переменных окружения.

### Настройка

Скопируйте шаблон и заполните доступы:

```bash
cp .env.example .env
```

Переменные в `.env`:

- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` — доступ к S3.
- `S3_ENDPOINT_URL` — адрес хранилища, `https://storage.yandexcloud.net`.
- `S3_REGION` — регион, `ru-central1`.
- `S3_BUCKET`, `S3_KEY` — бакет и ключ объекта с данными.

### Запуск

```bash
docker compose up --build -d
```

Сначала запускается сервис `train`: он читает данные из S3, обучает Pipeline, сохраняет `model.pkl` и `metrics.json` в том `model-data` и завершается с кодом 0. После этого стартует сервис `api` на `http://127.0.0.1:8000`.

Проверка состояния:

```bash
docker compose ps -a
curl http://127.0.0.1:8000/health
```

### Использование API

`POST /predict` принимает JSON с характеристиками объявления и возвращает цену:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @request.json
```

Пример ответа:

```json
{"price": 138.53, "model_version": "price-hgb-1"}
```

Некорректный запрос возвращает ошибку 422. Интерактивная документация доступна на `http://127.0.0.1:8000/docs`.

### Остановка

```bash
docker compose down
```

### Запуск ноутбуков

Ноутбуки запускаются локально, без Docker:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name mlops-hw
jupyter lab
```

Перед запуском создайте `.env` (см. раздел «Настройка»). Откройте `notebooks/01_training.ipynb` и `notebooks/02_pipeline.ipynb` и выполните ячейки последовательно с ядром `mlops-hw`.

### MLflow

`notebooks/03_mlflow.ipynb` подключает MLflow к обучению Pipeline из `train/train.py`. Ноутбук делает два запуска с `max_leaf_nodes=31` и `max_leaf_nodes=15`. В каждом запуске логируются гиперпараметры, метрики MAE, RMSE и R² на тестовой выборке и Pipeline как артефакт. Результаты сравниваются через `mlflow.search_runs()` в последних ячейках.

Запуск с 31 листом оказался лучше по всем трём метрикам (MAE 89.66, RMSE 338.78, R² 0.258), поэтому для сервиса остаётся базовая конфигурация.

Хранилище локальное (`artifacts/mlflow`, SQLite), сервер и UI не нужны. Перед запуском нужен `.env` и `pip install -r requirements.txt`.

### Тесты

Тесты лежат в `tests/` и не требуют S3, Docker и полного обучения: данные генерируются в `tests/conftest.py`, клиент S3 подменяется, а API проверяется через FastAPI `TestClient` с моделью, обученной на 60 строках.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

- `test_data.py` — чтение CSV из подменённого S3 и разбиение по `listing_id`.
- `test_pipeline.py` — заполнение пропусков, число предсказаний, неизвестная категория.
- `test_artifact.py` — сохранение и загрузка Pipeline с совпадением предсказаний.
- `test_api.py` — `GET /health` и `POST /predict`, включая ошибки валидации.

### CI

Workflow `.github/workflows/tests.yml` запускается на каждый `push` и `pull_request`. Он ставит Python 3.10, зависимости из `requirements-dev.txt` и выполняет `python -m pytest -v`.

### Streamlit

`app.py` анализирует результаты инференса: сравнивает прогнозы базовой и новой выборок. Показывает число объектов, средний и медианный прогноз, таблицу статистик, KS-статистику и p-value, долю объектов по диапазонам, квантили и средний прогноз по типу жилья. Истинные цены не нужны.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Готовые CSV лежат в `predictions/`. Свои файлы со столбцом `prediction` можно загрузить в боковой панели. Пересоздать CSV из S3 (нужен `.env`): `python make_predictions.py`. Базовая выборка — предпоследний снимок `snapshot_date`, новая — последний, Pipeline обучается на более ранних снимках.

### Дополнительное задание: статистика

`notebooks/04_statistics.ipynb` сравнивает Ridge и HGB (модель из сервиса) на тестовой выборке. Гипотеза H0: MAE у моделей одинаковая, H1: HGB точнее. Bootstrap по объявлениям, 10 000 выборок, потому что в тесте 4075 строк, но только 1798 разных объявлений.

| | MAE | 95% интервал |
|---|---|---|
| Ridge | 96.37 | 82.60 - 113.96 |
| HGB | 89.66 | 76.02 - 107.16 |
| Разница | 6.71 | 3.99 - 9.41 |

p-value меньше 0.0001, поэтому H0 отвергаем: HGB значимо точнее Ridge. Ноутбук запускается так же, как остальные, нужен `.env`.
