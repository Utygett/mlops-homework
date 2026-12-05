import argparse
import io
import json
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "price"
NUM = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CAT = ["neighbourhood_cleansed", "property_type", "room_type"]


def read_data():
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.getenv("S3_REGION", "ru-central1"),
    )
    obj = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def build_pipeline():
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", categorical, CAT),
    ], remainder="drop")
    model = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(random_state=42),
        func=np.log1p, inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main():
    parser = argparse.ArgumentParser(description="Обучение модели цены аренды на данных из S3")
    parser.add_argument("--output-dir", default="/artifacts")
    args = parser.parse_args()

    df = read_data()
    X, y, groups = df[NUM + CAT], df[TARGET], df["listing_id"]
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    report = {
        "rows": {"train": len(X_train), "test": len(X_test)},
        "test": {
            "mae": round(float(mean_absolute_error(y_test, pred)), 3),
            "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 3),
            "r2": round(float(r2_score(y_test, pred)), 3),
        },
    }

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "model.pkl").open("wb") as f:
        pickle.dump(pipe, f)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    print("Модель сохранена:", out / "model.pkl")


if __name__ == "__main__":
    main()
