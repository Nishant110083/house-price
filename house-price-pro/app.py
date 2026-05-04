"""
FastAPI serving application.
The model artifact is pre-built — never trained here.
"""

import json
import logging
import os
import time

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("house_price")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
META_PATH  = os.path.join(BASE_DIR, "model", "model_meta.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# ── Load artefacts (fail-fast at startup) ─────────────────────────────────────
log.info("Loading model from %s", MODEL_PATH)
_artifact     = joblib.load(MODEL_PATH)
_model        = _artifact["model"]
_data_columns = _artifact["data_columns"]

with open(META_PATH) as f:
    _meta = json.load(f)

LOCATIONS   = sorted(_meta["locations"])
BHK_VALUES  = sorted(_meta["bhk_values"])
log.info("Model ready — %d features, %d locations", _meta["n_features"], len(LOCATIONS))

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Bengaluru House Price Predictor",
    description="Production-grade ML API — Lasso regression on 10k+ listings",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request logging middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s → %d  %.1fms", request.method, request.url.path, response.status_code, ms)
    return response


# ── Static files ──────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ── Health & metadata ─────────────────────────────────────────────────────────
@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/api/model-info", tags=["ops"])
def model_info():
    return {
        "cv_r2_mean":   _meta["cv_r2_mean"],
        "cv_r2_std":    _meta["cv_r2_std"],
        "n_train_rows": _meta["n_train_rows"],
        "n_features":   _meta["n_features"],
        "best_alpha":   _meta["best_alpha"],
    }


# ── Options ───────────────────────────────────────────────────────────────────
@app.get("/api/options", tags=["predict"])
def get_options():
    return {
        "locations":     LOCATIONS,
        "bhk_values":    BHK_VALUES,
        "balcony_values": [0, 1, 2, 3],
        "bath_values":   list(range(1, 10)),
    }


# ── Prediction ────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    location:   str
    total_sqft: float = Field(..., gt=100, lt=50_000, description="Total area in sq ft")
    bhk:        int   = Field(..., ge=1,  le=20)
    bath:       int   = Field(..., ge=1,  le=20)
    balcony:    int   = Field(..., ge=0,  le=5)

    @field_validator("location")
    @classmethod
    def validate_location(cls, v):
        return v.strip()


class PredictResponse(BaseModel):
    predicted_price_lakhs: float
    predicted_price_crores: float
    price_per_sqft:         float
    location:               str
    bhk:                    int
    total_sqft:             float
    model_r2:               float


@app.post("/api/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    loc_key = req.location.lower()
    if loc_key not in _data_columns and "other" not in _data_columns:
        raise HTTPException(status_code=422, detail=f"Unknown location: {req.location!r}")

    x = np.zeros(len(_data_columns))
    for col, val in [
        ("total_sqft", req.total_sqft),
        ("bath",       float(req.bath)),
        ("balcony",    float(req.balcony)),
        ("bhk",        float(req.bhk)),
    ]:
        if col in _data_columns:
            x[_data_columns.index(col)] = val

    # One-hot location; fall back to "other" if unseen
    if loc_key in _data_columns:
        x[_data_columns.index(loc_key)] = 1
    elif "other" in _data_columns:
        x[_data_columns.index("other")] = 1

    price_lakhs = float(max(_model.predict([x])[0], 1.0))

    log.info(
        "predict | location=%s bhk=%d sqft=%.0f bath=%d balcony=%d → ₹%.2f L",
        req.location, req.bhk, req.total_sqft, req.bath, req.balcony, price_lakhs,
    )

    return PredictResponse(
        predicted_price_lakhs=round(price_lakhs, 2),
        predicted_price_crores=round(price_lakhs / 100, 4),
        price_per_sqft=round(price_lakhs * 1e5 / req.total_sqft, 0),
        location=req.location,
        bhk=req.bhk,
        total_sqft=req.total_sqft,
        model_r2=_meta["cv_r2_mean"],
    )
