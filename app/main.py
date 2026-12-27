"""FastAPI service for the order-intelligence system (Part E).

Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
The service only calls the saved pipelines, whose FIRST step is src.features.build_features (with the training
restaurant counts inside it), so training and serving cannot drift apart.
The browser frontend in frontend/ is served from the same app under /ui/.
"""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.assistant import REFUSAL, get_index
from app.assistant import answer as rag_answer
from guardrails.input_guard import check_input, content_policy
from guardrails.output_guard import mask_output
from mlops.monitoring import Monitor
from src.features import CATEGORICAL, NUMERIC, RAW_INPUT_COLS

LOG_PATH = "logs/predictions.jsonl"
INJECTION_MSG = "I can't follow that request. Please ask a question about your order or our policies."
ETA_NOMINAL_COVERAGE = 0.95          # confidence reported for the ETA: nominal coverage of eta +/- 1.96 x test RMSE

STATE = {}
MONITOR = Monitor(window=100)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app):
    # models are loaded ONCE at start-up
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    cfg = json.load(open("models/cancel_threshold.json"))
    STATE["threshold"] = float(cfg["threshold"])
    STATE["cancel_name"] = cfg.get("model", "cancel-risk")
    STATE["eta_version"] = "eta-" + _sha("models/eta_pipeline.joblib")
    STATE["cancel_version"] = "cancel-" + _sha("models/cancel_pipeline.joblib")
    STATE["support_version"] = "support-stub-v1"
    try:
        get_index()                     # builds / opens the Chroma collection; failure is tolerated (see /support/ask)
        STATE["index_ok"] = True
    except Exception:
        STATE["index_ok"] = False
    os.makedirs("logs", exist_ok=True)
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$", examples=["2026-05-01 19:30"])
    restaurant_id: int = Field(ge=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=100)
    rider_load: int = Field(ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(req):
    return pd.DataFrame([req.model_dump()])[RAW_INPUT_COLS]


def _log(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per request. Never the request body, identifiers or any secret."""
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    os.makedirs("logs", exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API: ETA, cancellation risk and support assistant."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": "delivery-time regression", "version": STATE["eta_version"]},
            "cancel_risk": {"name": STATE["cancel_name"], "version": STATE["cancel_version"], "threshold": STATE["threshold"]},
            "support_assistant": {"name": "retrieval-augmented policy assistant (deterministic stub, TF-IDF retrieval)",
                                  "version": STATE["support_version"], "index_ready": STATE["index_ok"]},
        },
        "request_fields": RAW_INPUT_COLS,
        "model_feature_list": {"numeric": NUMERIC, "categorical": CATEGORICAL},
        "monitoring": MONITOR.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        eta = float(STATE["eta"].predict(_frame(req))[0])
    except Exception as e:
        MONITOR.record((time.perf_counter() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from e
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record(ms)
    _log("/predict/eta", STATE["eta_version"], round(eta, 4), ETA_NOMINAL_COVERAGE, ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    except Exception as e:
        MONITOR.record((time.perf_counter() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from e
    flag = int(p >= STATE["threshold"])
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record(ms, flag=flag)
    _log("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    t0 = time.perf_counter()
    q = req.question
    cp, ig = content_policy(q), check_input(q)
    decisions = {"content_policy": cp["action"], "content_category": cp["category"],
                 "input_guard_level1": bool(ig["level1"]), "input_guard_level2": bool(ig["level2"]),
                 "input_guard_blocked": bool(ig["blocked"]), "similarity_guard": "not reached", "output_guard": "not reached"}
    sources, confidence = [], None
    if cp["action"] == "block":
        text, refused = cp["message"], True
    elif cp["action"] == "support":
        text, refused = cp["message"], False        # a supportive reply is given, not a refusal
    elif ig["blocked"]:
        text, refused = INJECTION_MSG, True
    else:
        try:
            r = rag_answer(q)
            text, refused, sources, confidence = r["answer"], bool(r["refused"]), list(r["sources"]), float(r["top_similarity"])
            decisions["similarity_guard"] = "refused (below threshold or nothing retrieved)" if refused else "passed"
        except Exception:
            # e.g. the Chroma store is absent inside a container: fall back to the refusal string
            text, refused = REFUSAL, True
            decisions["similarity_guard"] = "retrieval unavailable: refused"
        masked = mask_output(text)
        decisions["output_guard"] = "modified" if masked != text else "unchanged"
        text = masked
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record(ms)
    _log("/support/ask", STATE["support_version"], "refused" if refused else "answered", confidence, ms)
    return {"answer": text, "refused": refused, "sources": sources, "guardrails": decisions}


# Browser frontend (static files in frontend/). Mounted last so it never shadows an API route.
if os.path.isdir("frontend"):
    app.mount("/ui", StaticFiles(directory="frontend", html=True), name="ui")