import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((BASE_DIR / "formula_config.json").read_text())
MODEL = joblib.load(BASE_DIR / "residual_model.joblib")


class EthInput(BaseModel):
    price: float = Field(..., gt=0)
    ret_1: float
    ret_sma_7: float
    range_pct: float = Field(..., ge=0)
    mom_7_30: float
    vol_num: float = Field(..., ge=0)


app = FastAPI(title="ETH Formula-Anchored ML Demo API")
@app.get("/")
def root():
    return {
        "service": "ETH Formula-Anchored ML Demo API",
        "health": "/health",
        "docs": "/docs",
        "predict": "/predict",
    }



@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: EthInput):
    w = CONFIG["weights"]
    drift = (
        w["ret_1"] * item.ret_1
        + w["ret_sma_7"] * item.ret_sma_7
        + w["range_pct"] * item.range_pct
        + w["mom_7_30"] * item.mom_7_30
    )
    formula_price = item.price * (1.0 + drift)

    x = pd.DataFrame(
        [[
            item.ret_1,
            item.ret_sma_7,
            item.range_pct,
            item.mom_7_30,
            item.vol_num,
        ]],
        columns=CONFIG["features"],
    )
    residual = float(MODEL.predict(x)[0])
    hybrid_price = formula_price + residual

    return {
        "naive_baseline_price": round(item.price, 2),
        "formula_predicted_price": round(formula_price, 2),
        "ml_residual_correction": round(residual, 2),
        "hybrid_predicted_price": round(hybrid_price, 2),
        "disclaimer": "Educational ML demo; not financial advice.",
        "reference_test_metrics": CONFIG["metrics"],
    }
