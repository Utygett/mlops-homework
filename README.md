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
