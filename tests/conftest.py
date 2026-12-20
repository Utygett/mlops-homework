import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train.train import CAT, NUM, TARGET, build_pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_df():
    rng = np.random.RandomState(0)
    n = 60
    df = pd.DataFrame({
        "listing_id": np.arange(n) // 2,
        "latitude": rng.uniform(51.4, 51.6, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.randint(1, 7, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.choice([1.0, 2.0, 3.0], n),
        "minimum_nights": rng.choice([1.0, 2.0, 3.0], n),
        "neighbourhood_cleansed": ["Camden", "Hackney", "Wandsworth"] * 20,
        "property_type": ["Entire rental unit", "Private room in home"] * 30,
        "room_type": ["Entire home/apt"] * 30 + ["Private room"] * 30,
    })
    df["price"] = 40 + 25 * df["accommodates"] + rng.uniform(0, 20, n)
    df.loc[[3, 10], "bathrooms"] = np.nan
    df.loc[[5], "beds"] = np.nan
    return df


@pytest.fixture(scope="session")
def fitted_pipeline(sample_df):
    pipe = build_pipeline()
    pipe.fit(sample_df[NUM + CAT], sample_df[TARGET])
    return pipe


@pytest.fixture(scope="session")
def api_module():
    spec = importlib.util.spec_from_file_location("api_app", ROOT / "api" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
