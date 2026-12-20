import numpy as np

from train.train import CAT, NUM


def test_preprocess_fills_missing_values(fitted_pipeline, sample_df):
    X = sample_df[NUM + CAT]
    transformed = fitted_pipeline.named_steps["preprocess"].transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_predict_returns_one_positive_value_per_row(fitted_pipeline, sample_df):
    X = sample_df[NUM + CAT]
    predictions = fitted_pipeline.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_predict_handles_missing_numbers_and_unknown_category(fitted_pipeline, sample_df):
    row = sample_df[NUM + CAT].iloc[[0]].copy()
    row[["bathrooms", "bedrooms"]] = np.nan
    row["property_type"] = "Unknown property"

    prediction = fitted_pipeline.predict(row)

    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()
