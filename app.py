import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# Paths and application setup
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "pinn_ml_config.json"
BUNDLE_PATH = BASE_DIR / "pinn_ml_bundle.joblib"
DATA_PATH = BASE_DIR / "Ethereum Historical Data.csv"
ASSETS_DIR = BASE_DIR / "assets"
TEMPLATE_PATH = BASE_DIR / "templates" / "dashboard.html"

app = FastAPI(title="ETH 5-Formula PINN-ML API", version="1.2.7")

if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

# These two files must be included in the same deployed project directory as app.py.
if not CONFIG_PATH.is_file():
    raise FileNotFoundError(f"Required configuration file not found: {CONFIG_PATH.name}")
if not BUNDLE_PATH.is_file():
    raise FileNotFoundError(f"Required model bundle not found: {BUNDLE_PATH.name}")

config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
bundle = joblib.load(BUNDLE_PATH)

ode_models = bundle["ode_models"]
ml_dP = bundle["ml_dP"]
STATE_COLS = config.get("state_cols", ["P", "V", "M", "F"])


# -----------------------------------------------------------------------------
# Request model
# -----------------------------------------------------------------------------
class StateInput(BaseModel):
    P: float = Field(..., ge=-1.0, le=5.0)
    V: float = Field(..., ge=-1.0, le=5.0)
    M: float = Field(..., ge=-5.0, le=5.0)
    F: float = Field(..., ge=-1.0, le=5.0)


# -----------------------------------------------------------------------------
# Prediction logic
# -----------------------------------------------------------------------------
def predict_next_states(state: dict) -> dict:
    missing_cols = [column for column in STATE_COLS if column not in state]
    if missing_cols:
        raise ValueError(f"Missing state values: {', '.join(missing_cols)}")

    df_in = pd.DataFrame(
        [{column: float(state[column]) for column in STATE_COLS}],
        columns=STATE_COLS,
    )

    dP_ode = float(ode_models["dP"].predict(df_in)[0])
    dV_ode = float(ode_models["dV"].predict(df_in)[0])
    dM_ode = float(ode_models["dM"].predict(df_in)[0])
    dF_ode = float(ode_models["dF"].predict(df_in)[0])

    residual_dP = float(ml_dP.predict(df_in)[0])
    dP_ml = dP_ode + residual_dP

    return {
        "P_next_ode": round(float(state["P"]) + dP_ode, 6),
        "P_next_ml": round(float(state["P"]) + dP_ml, 6),
        "V_next_ode": round(float(state["V"]) + dV_ode, 6),
        "M_next_ode": round(float(state["M"]) + dM_ode, 6),
        "F_next_ode": round(float(state["F"]) + dF_ode, 6),
        "residual_dP": round(residual_dP, 6),
    }


# -----------------------------------------------------------------------------
# Historical data preparation
# -----------------------------------------------------------------------------
def load_recent_state_series(limit: int = 15) -> list[dict]:
    if not DATA_PATH.is_file():
        return []

    # sep=None lets pandas detect comma-, tab-, or semicolon-delimited CSV files.
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")
    required_columns = ["Date", "Price", "Open", "High", "Low", "Vol."]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Historical data is missing required columns: "
            + ", ".join(missing_columns)
        )

    df["Date_parsed"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date_parsed"]).sort_values("Date_parsed").reset_index(drop=True)

    for column in ["Price", "Open", "High", "Low"]:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )

    def parse_vol(value):
        if pd.isna(value):
            return np.nan

        text_value = str(value).replace(",", "").strip().upper()
        if not text_value or text_value == "-":
            return np.nan

        multipliers = {"K": 1e3, "M": 1e6, "B": 1e9}
        suffix = text_value[-1]
        if suffix in multipliers:
            return float(text_value[:-1]) * multipliers[suffix]
        return float(text_value)

    df["Vol_num"] = df["Vol."].apply(parse_vol)

    norm = config.get("norm", {})
    try:
        p_min = float(norm["p_min"])
        p_max = float(norm["p_max"])
        v_min = float(norm["v_min"])
        v_max = float(norm["v_max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The 'norm' section in pinn_ml_config.json is incomplete.") from exc

    p_span = p_max - p_min
    v_span = v_max - v_min
    if p_span == 0 or v_span == 0:
        raise ValueError("Normalization ranges p_max-p_min and v_max-v_min must be non-zero.")

    df["P"] = (df["Price"] - p_min) / p_span
    log_volume = np.log1p(df["Vol_num"].clip(lower=0))
    df["V"] = (log_volume - v_min) / v_span

    sma_7 = df["Price"].rolling(7).mean()
    sma_30 = df["Price"].rolling(30).mean()
    df["M"] = (sma_7 - sma_30) / sma_30
    df["F"] = ((df["High"] - df["Low"]) / df["Price"].replace(0, np.nan)).rolling(7).mean()

    tail = df.dropna(subset=STATE_COLS).tail(limit).reset_index(drop=True)
    count = len(tail)

    return [
        {
            "step": f"t-{count - 1 - index}" if index < count - 1 else "t-0",
            "P": round(float(row["P"]), 6),
            "V": round(float(row["V"]), 6),
            "M": round(float(row["M"]), 6),
            "F": round(float(row["F"]), 6),
        }
        for index, row in tail.iterrows()
    ]


# -----------------------------------------------------------------------------
# Model metrics
# -----------------------------------------------------------------------------
def get_state_metrics() -> dict:
    for block_key in ("metrics_state", "metrics_decimal"):
        block = config.get(block_key)
        if isinstance(block, dict):
            def format_direct(key: str) -> str:
                value = block.get(key)
                return f"{float(value):.6f}" if value is not None else "N/A"

            return {
                "mae_hybrid_ml": format_direct("mae_hybrid_ml"),
                "mae_ode": format_direct("mae_ode"),
                "mae_naive": format_direct("mae_naive"),
                "rmse_hybrid_ml": format_direct("rmse_hybrid_ml"),
                "mape": format_direct("mape"),
                "accuracy": format_direct("one_minus_mape"),
            }

    metrics = config.get("metrics", {})
    norm = config.get("norm", {})
    p_span = float(norm.get("p_max", 4831.21)) - float(norm.get("p_min", 107.9))

    def to_scaled(key: str) -> str:
        value = metrics.get(key)
        if value is None or p_span == 0:
            return "N/A"
        return f"{float(value) / p_span:.6f}"

    mape_pct = metrics.get("mape_pct")
    one_minus_mape_pct = metrics.get("one_minus_mape_pct")

    return {
        "mae_hybrid_ml": to_scaled("mae_hybrid_ml"),
        "mae_ode": to_scaled("mae_ode"),
        "mae_naive": to_scaled("mae_naive"),
        "rmse_hybrid_ml": to_scaled("rmse_hybrid_ml"),
        "mape": f"{float(mape_pct) / 100:.6f}" if mape_pct is not None else "N/A",
        "accuracy": (
            f"{float(one_minus_mape_pct) / 100:.6f}"
            if one_minus_mape_pct is not None
            else "N/A"
        ),
    }


# -----------------------------------------------------------------------------
# Built-in dashboard HTML (used when templates/dashboard.html is absent)
# -----------------------------------------------------------------------------
def build_dashboard_html(
    latest: dict,
    forecast: dict,
    err: dict,
    series: list[dict],
    diagram_html: str,
) -> str:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8' />",
        "<meta name='viewport' content='width=device-width, initial-scale=1' />",
        "<title>ETH 5-Formula State Dashboard</title>",
        "<script src='https://cdn.jsdelivr.net/npm/chart.js'></script>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:24px;color:#111827;}",
        ".section-title{font-size:16px;font-weight:700;margin:20px 0 8px;color:#1f2937;}",
        ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:12px 0 16px;}",
        ".card{border:1px solid #e5e7eb;border-radius:10px;padding:14px;}",
        ".label{font-size:12px;color:#6b7280;}",
        ".val{font-size:22px;font-weight:700;margin-top:4px;}",
        ".sub{font-size:11px;color:#6b7280;margin-top:4px;}",
        "</style></head><body>",
        "<h2>ETH State &amp; 5-Formula Hybrid ML Dashboard</h2>",
        "<div class='cards'>",
        f"<div class='card'><div class='label'>Latest P(t)</div><div class='val'>{latest['P']:.6f}</div></div>",
        f"<div class='card'><div class='label'>ODE Forecast P(t+1)</div><div class='val'>{forecast['P_next_ode']:.6f}</div></div>",
        f"<div class='card'><div class='label'>Hybrid ML Forecast P(t+1)</div><div class='val'>{forecast['P_next_ml']:.6f}</div></div>",
        "</div>",
        "<div class='section-title'>Error Values</div>",
        "<div class='cards'>",
        f"<div class='card'><div class='label'>MAE (Hybrid ML)</div><div class='val'>{err['mae_hybrid_ml']}</div><div class='sub'>ODE: {err['mae_ode']} | Naive: {err['mae_naive']}</div></div>",
        f"<div class='card'><div class='label'>RMSE (Hybrid ML)</div><div class='val'>{err['rmse_hybrid_ml']}</div><div class='sub'>Normalized by P span</div></div>",
        f"<div class='card'><div class='label'>MAPE (fraction)</div><div class='val'>{err['mape']}</div><div class='sub'>1 - MAPE: {err['accuracy']}</div></div>",
        "</div>",
        "<canvas id='stateChart' height='110'></canvas>",
        diagram_html,
        "<script>",
        f"const series={json.dumps(series)};",
        f"const forecast={json.dumps(forecast)};",
        "const labels=series.map(d=>d.step).concat(['t+1']);",
        "const actualP=series.map(d=>d.P).concat([null]);",
        "const odeP=new Array(series.length).fill(null).concat([forecast.P_next_ode]);",
        "const mlP=new Array(series.length).fill(null).concat([forecast.P_next_ml]);",
        "new Chart(document.getElementById('stateChart'),{type:'line',data:{labels,datasets:[",
        "{label:'Actual P(t)',data:actualP,borderColor:'#2563eb',tension:0.15,spanGaps:false},",
        "{label:'ODE Forecast P(t+1)',data:odeP,borderColor:'#0f766e',pointRadius:7,showLine:false},",
        "{label:'Hybrid ML Forecast P(t+1)',data:mlP,borderColor:'#dc2626',pointRadius:9,pointStyle:'circle',showLine:false}",
        "]},options:{scales:{x:{title:{display:true,text:'Time Step (normalized window)'}},y:{title:{display:true,text:'Normalized State P(t)'}}}}});",
        "</script></body></html>",
    ]
    return "".join(parts)


# -----------------------------------------------------------------------------
# API routes
# -----------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "formulas": 5, "bundle_loaded": True}


@app.post("/predict")
def predict(payload: StateInput):
    try:
        state = payload.model_dump()
        prediction = predict_next_states(state)
        return {"input": state, "prediction": prediction}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    try:
        series = load_recent_state_series(limit=15)
        latest = (
            series[-1]
            if series
            else {"P": 0.329311, "V": 0.271815, "M": -0.120015, "F": 0.043897}
        )
        forecast = predict_next_states(latest)
        err = get_state_metrics()

        diagram_path = ASSETS_DIR / "pinn_architecture.png"
        if diagram_path.is_file():
            diagram_html = (
                '<div class="section-title">Architecture Diagram</div>'
                '<img src="/assets/pinn_architecture.png" '
                'alt="PINN Architecture Diagram" '
                'style="max-width:100%;margin-top:8px;'
                'border:1px solid #e5e7eb;border-radius:10px;" />'
            )
        else:
            diagram_html = ""

        if TEMPLATE_PATH.is_file():
            template = TEMPLATE_PATH.read_text(encoding="utf-8")
            html = (
                template.replace("__LATEST_P__", f"{latest['P']:.6f}")
                .replace("__ODE_P__", f"{forecast['P_next_ode']:.6f}")
                .replace("__ML_P__", f"{forecast['P_next_ml']:.6f}")
                .replace("__MAE_ML__", str(err["mae_hybrid_ml"]))
                .replace("__MAE_ODE__", str(err["mae_ode"]))
                .replace("__MAE_NAIVE__", str(err["mae_naive"]))
                .replace("__RMSE_ML__", str(err["rmse_hybrid_ml"]))
                .replace("__MAPE__", str(err["mape"]))
                .replace("__ACC__", str(err["accuracy"]))
                .replace("__DIAGRAM_HTML__", diagram_html)
                .replace("__SERIES_JSON__", json.dumps(series))
                .replace("__FORECAST_JSON__", json.dumps(forecast))
            )
        else:
            html = build_dashboard_html(latest, forecast, err, series, diagram_html)

        return HTMLResponse(content=html)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dashboard error: {exc}") from exc
