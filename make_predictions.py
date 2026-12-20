from pathlib import Path

from dotenv import load_dotenv

from train.train import CAT, NUM, TARGET, build_pipeline, read_data

load_dotenv()
df = read_data()

if "snapshot_date" not in df.columns:
    raise SystemExit(f"В данных нет snapshot_date. Колонки: {list(df.columns)}")

dates = sorted(df["snapshot_date"].unique())
if len(dates) < 3:
    raise SystemExit(f"Нужно минимум 3 снимка, найдено: {dates}")

train_dates, base_date, new_date = dates[:-2], dates[-2], dates[-1]
train = df[df["snapshot_date"].isin(train_dates)]
pipeline = build_pipeline().fit(train[NUM + CAT], train[TARGET])

output = Path("predictions")
output.mkdir(exist_ok=True)
columns = [c for c in ["listing_id", "snapshot_date", "neighbourhood_cleansed", "room_type", "accommodates"] if c in df.columns]
for name, date in [("base", base_date), ("new", new_date)]:
    part = df[df["snapshot_date"] == date]
    result = part[columns].copy()
    result["prediction"] = pipeline.predict(part[NUM + CAT]).round(2)
    result.to_csv(output / f"{name}.csv", index=False)
    print(name, date, result.shape)
