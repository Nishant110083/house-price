"""Pytest integration tests for the prediction API."""
import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_options_structure():
    r = client.get("/api/options")
    data = r.json()
    assert "locations" in data and len(data["locations"]) > 10

def test_model_info():
    r = client.get("/api/model-info")
    assert r.json()["cv_r2_mean"] > 0.70

def test_predict_valid():
    r = client.post("/api/predict", json={"location":"Whitefield","total_sqft":1200,"bhk":3,"bath":2,"balcony":1})
    assert r.status_code == 200
    d = r.json()
    assert d["predicted_price_lakhs"] > 10
    assert d["price_per_sqft"] > 0

def test_predict_invalid_sqft():
    r = client.post("/api/predict", json={"location":"Whitefield","total_sqft":50,"bhk":2,"bath":2,"balcony":1})
    assert r.status_code == 422

def test_negative_price_guard():
    r = client.post("/api/predict", json={"location":"other","total_sqft":150,"bhk":1,"bath":1,"balcony":0})
    if r.status_code == 200:
        assert r.json()["predicted_price_lakhs"] >= 1.0
