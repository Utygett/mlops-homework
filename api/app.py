import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/artifacts/model.pkl"))
MODEL_VERSION = "price-hgb-1"
NUM = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Rental price API", lifespan=lifespan)


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    latitude: float
    longitude: float
    accommodates: int = Field(gt=0)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionOutput(BaseModel):
    price: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=PredictionOutput)
def predict(listing: ListingInput):
    row = pd.DataFrame([listing.model_dump()])
    row[NUM] = row[NUM].astype(float)
    price = app.state.model.predict(row)[0]
    return {"price": round(float(price), 2), "model_version": MODEL_VERSION}
