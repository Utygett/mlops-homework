import pickle

import numpy as np

from train.train import CAT, NUM


def test_saved_pipeline_gives_same_predictions(fitted_pipeline, sample_df, tmp_path):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    with path.open("rb") as file:
        loaded = pickle.load(file)

    X = sample_df[NUM + CAT]
    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))
