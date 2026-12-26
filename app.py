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
from fastapi.responses import HTMLResponse
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>ETH Formula-Anchored ML Live Demo</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 16px; }
    .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 12px; }
    button { padding: 8px 14px; cursor: pointer; }
  </style>
</head>
<body>
  <h2>ETH Live Price & Formula + ML Prediction</h2>
  <button onclick="refreshAll()">Refresh Live Prediction</button>
  <span id="status" style="margin-left:10px;color:#555;"></span>

  <div class="cards">
    <div class="card"><div>Live ETH (USD)</div><strong id="livePrice">-</strong></div>
    <div class="card"><div>Formula Forecast</div><strong id="formulaPrice">-</strong></div>
    <div class="card"><div>Hybrid ML Forecast</div><strong id="hybridPrice">-</strong></div>
  </div>

  <canvas id="ethChart" height="110"></canvas>
  <p style="font-size:13px;color:#666;">
    Educational ML demo (not financial advice). Reference test metrics: 100-MAPE 97.71% vs naive 97.74%, directional accuracy 49.0%.
  </p>

  <script>
    const ctx = document.getElementById("ethChart").getContext("2d");
    const chart = new Chart(ctx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          { label: "ETH Price (USD)", data: [], borderColor: "#2563eb", tension: 0.2 },
          { label: "Hybrid ML Next Prediction", data: [], borderColor: "#dc2626", pointRadius: 6, showLine: false }
        ]
      }
    });

    async function refreshAll() {
      const status = document.getElementById("status");
      status.textContent = "Fetching live ETH data...";
      try {
        // 1. Recent 7-day ETH series from CoinGecko
        const chartRes = await fetch("https://api.coingecko.com/api/v3/coins/ethereum/market_chart?vs_currency=usd&days=7");
        if (!chartRes.ok) throw new Error("CoinGecko rate limit or network error: " + chartRes.status);
        const chartJson = await chartRes.json();
        const prices = chartJson.prices || [];
        const labels = prices.map(p => new Date(p[0]).toLocaleDateString());
        const values = prices.map(p => Number(p[1].toFixed(2)));
        const latestPrice = values[values.length - 1];
        const prevPrice = values[Math.max(0, values.length - 2)] || latestPrice;
        const ret1 = (latestPrice - prevPrice) / prevPrice;

        // Approximate demo features when full OHLCV window isn't supplied
        const payload = {
          price: latestPrice,
          ret_1: Number(ret1.toFixed(5)),
          ret_sma_7: Number(ret1.toFixed(5)),
          range_pct: 0.03,
          mom_7_30: 0.0,
          vol_num: 500000.0
        };

        // 2. Call your Render /predict endpoint
        const predRes = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const pred = await predRes.json();

        document.getElementById("livePrice").textContent = "$" + latestPrice.toFixed(2);
        document.getElementById("formulaPrice").textContent = "$" + pred.formula_predicted_price;
        document.getElementById("hybridPrice").textContent = "$" + pred.hybrid_predicted_price;

        // 3. Plot history + next-step prediction point
        chart.data.labels = [...labels, "Next Pred"];
        chart.data.datasets[0].data = [...values, null];
        const predSeries = new Array(values.length).fill(null);
        predSeries.push(pred.hybrid_predicted_price);
        chart.data.datasets[1].data = predSeries;
        chart.update();

        status.textContent = "Updated";
      } catch (err) {
        status.textContent = err.message;
      }
    }

    refreshAll();
    setInterval(refreshAll, 60000);
  </script>
</body>
</html>
"""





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
