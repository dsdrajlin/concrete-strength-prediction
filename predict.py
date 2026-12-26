from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from features import FEATURE_COLUMNS


MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"


class ConcreteMixture(BaseModel):
    model_config = ConfigDict(
        strict=True,
        allow_inf_nan=False,
        extra="forbid",
        json_schema_extra={"examples": [{
            "cement": 350.0,
            "blast_furnace_slag": 50.0,
            "fly_ash": 0.0,
            "water": 180.0,
            "superplasticizer": 5.0,
            "coarse_aggregate": 1000.0,
            "fine_aggregate": 750.0,
            "age_days": 28,
        }]},
    )

    cement: float = Field(gt=0, description="Cement content in kg/m³.")
    blast_furnace_slag: float = Field(ge=0, description="Blast furnace slag content in kg/m³.")
    fly_ash: float = Field(ge=0, description="Fly ash content in kg/m³.")
    water: float = Field(gt=0, description="Water content in kg/m³.")
    superplasticizer: float = Field(ge=0, description="Superplasticizer content in kg/m³.")
    coarse_aggregate: float = Field(ge=0, description="Coarse aggregate content in kg/m³.")
    fine_aggregate: float = Field(ge=0, description="Fine aggregate content in kg/m³.")
    age_days: int = Field(gt=0, description="Concrete age in whole days.")


class StrengthPrediction(BaseModel):
    predicted_strength_mpa: float = Field(description="Predicted compressive strength in MPa.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained pipeline once when the service starts."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run python train.py first.")

    app.state.pipeline = joblib.load(MODEL_PATH)
    try:
        yield
    finally:
        del app.state.pipeline


app = FastAPI(
    title="Concrete Compressive Strength Prediction API",
    description="Predict concrete compressive strength in MPa from mixture composition and age.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Keep invalid numeric values such as infinity out of the JSON error response.
    details = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=StrengthPrediction)
def predict(mixture: ConcreteMixture, request: Request) -> StrengthPrediction:
    try:
        features = pd.DataFrame([mixture.model_dump()], columns=FEATURE_COLUMNS, dtype=float)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            prediction = float(request.app.state.pipeline.predict(features)[0])
    except (ValueError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Input values exceed the numerical range supported by the model.",
        ) from exc

    return StrengthPrediction(predicted_strength_mpa=prediction)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9696)
