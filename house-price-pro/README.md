# Bengaluru House Price Predictor

A production-grade ML web application that estimates residential property prices across 200+ Bengaluru neighbourhoods using a Lasso regression model trained on 10,000+ real listings.

**Live demo:** [Hugging Face Spaces](https://huggingface.co/spaces/nishant1906/house-price-prediction)

---

## Architecture

```
User (Browser)
    │
    ▼
Static Frontend  (HTML / CSS / JS)
    │  REST API calls
    ▼
FastAPI Backend  (/api/predict, /api/options, /health)
    │
    ▼
Scikit-learn Model  (Lasso, pre-trained, loaded at startup)
    │
    ▼
Docker Container  →  Hugging Face Spaces (port 7860)
```

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Vanilla HTML/CSS/JS, DM Sans + DM Serif Display |
| Backend | FastAPI, Pydantic v2, uvicorn |
| ML model | Scikit-learn (Lasso + StandardScaler pipeline) |
| Packaging | Docker (multi-stage, non-root, healthcheck) |
| CI/CD | GitHub Actions (lint → test → docker build) |
| Deployment | Hugging Face Spaces |

## Model performance

| Metric | Value |
|---|---|
| Algorithm | Lasso regression |
| CV R² (5-fold) | **0.82 ± 0.03** |
| Training rows | 10,316 |
| Features | 227 (4 numeric + 223 one-hot locations) |
| Best α | 0.1 (GridSearchCV) |

## Project structure

```
house-price-prediction/
├── app.py                  # FastAPI serving app
├── model/
│   ├── train.py            # Offline training script
│   ├── model.pkl           # Pre-built model artifact
│   └── model_meta.json     # Training metadata & options
├── static/
│   └── index.html          # Frontend
├── tests/
│   └── test_api.py         # Pytest integration tests
├── .github/workflows/
│   └── ci.yml              # GitHub Actions pipeline
├── Dockerfile              # Multi-stage build
├── requirements.txt        # Pinned production deps
├── requirements-dev.txt    # Dev/test deps
└── pyproject.toml          # Ruff + pytest config
```

## Local development

```bash
# 1. Train the model (once)
python model/train.py

# 2. Run the API
uvicorn app:app --reload --port 8000

# 3. Run tests
pytest tests/ -v --cov=app

# 4. Lint
ruff check .
```

## Docker

```bash
docker build -t house-price-predictor .
docker run -p 7860:7860 house-price-predictor
# → http://localhost:7860
```

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Health check |
| GET | `/api/options` | Available locations, BHK values |
| GET | `/api/model-info` | R², training stats |
| POST | `/api/predict` | Price prediction |
| GET | `/docs` | Swagger / OpenAPI |

### POST /api/predict

**Request:**
```json
{
  "location": "Whitefield",
  "total_sqft": 1200,
  "bhk": 3,
  "bath": 2,
  "balcony": 1
}
```

**Response:**
```json
{
  "predicted_price_lakhs": 87.45,
  "predicted_price_crores": 0.8745,
  "price_per_sqft": 72875.0,
  "location": "Whitefield",
  "bhk": 3,
  "total_sqft": 1200,
  "model_r2": 0.8169
}
```

## Key improvements over v1

| | Before | After |
|---|---|---|
| Model training | Inside Docker at build time | Offline, versioned artifact |
| Raw CSV in image | ✅ included | ❌ removed |
| Input validation | Types only | Business rules (Field bounds) |
| Error handling | bare `except` → leaks stack traces | `HTTPException` with clean messages |
| Logging | None | Structured per-request logging with latency |
| Tests | None | 6 pytest integration tests |
| CI/CD | Manual file upload | GitHub Actions (lint → test → docker) |
| Dockerfile | Single-stage | Multi-stage, non-root user, HEALTHCHECK |
| Dependencies | Unpinned | Fully pinned (reproducible) |
| API response | 4 fields | 7 fields incl. crores & price/sqft |
