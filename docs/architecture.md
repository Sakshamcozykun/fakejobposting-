# Architecture

## Overview

The project is a small, two-tier service: a static single-page dashboard and a
Flask JSON API. The API is packaged as the `fraud_detector` Python package;
`app.py` is only the WSGI/local-development entrypoint used by Gunicorn and
Vercel.

```mermaid
flowchart LR
    B[Browser dashboard\ntemplates/index.html] -->|GET /| V[Vercel static rewrite]
    V --> B
    B -->|POST /api/predict\nGET /api/health, /api/stats| A[Flask app\nfraud_detector.api.create_app]
    A --> M[fraud_detector.model.predict]
    M --> F[fraud_detector.features\nextract / score / explain]
    M --> C[(models/\nrandom_forest.pkl\ntfidf_vectorizer.pkl\nfeature_scaler.pkl\nfeature_config.json)]
    M -->|scaler missing or ML error| F
    F --> R[JSON: risk_score, label,\nconfidence, method,\nexplanation, features]
    R --> A --> B
```

## Modules

| Module | Responsibility |
| --- | --- |
| `app.py` | Thin entrypoint: `app = create_app()` and `app.run(debug=True, port=5000)`. |
| `fraud_detector/__init__.py` | Public package surface; exports `create_app`. |
| `fraud_detector/api.py` | Application factory, CORS configuration, and the four HTTP routes. |
| `fraud_detector/model.py` | Lazy joblib loading, ML inference with dimension guards, graceful heuristic fallback, and `predict()`. |
| `fraud_detector/features.py` | Pure feature extraction, rule-based scoring, and human-readable explanations. |
| `templates/index.html` | Dashboard UI (served at `/`). |
| `models/` | Serialized artifacts and their feature manifest; see `models/README.md`. |
| `notebooks/analysis.ipynb` | Exploratory analysis that motivated the feature set. |

## Request flow

1. `create_app()` builds the Flask app with project-root `templates/` and
   `static/` directories. `ALLOWED_ORIGINS` (comma-separated) overrides the
   default CORS allow-list of the Vercel frontend plus localhost.
2. `POST /api/predict` parses JSON, then calls `model.predict(data)`.
3. `predict()` extracts 14 engineered features and attempts the ML path:
   read `models/feature_config.json`, align engineered values with the scaler
   width, scale them, transform the combined text with TF-IDF, align the
   concatenated matrix with the classifier width, and read `predict_proba()`.
4. If any artifact is missing/unsafe or any ML step raises, the rule-based
   score is used and `method` becomes `heuristic`. Exceptions are logged, not
   propagated to the client (the route still returns HTTP 200).
5. Both paths produce the same response shape; `confidence` is the probability
   assigned to the returned label (percent at the HTTP boundary).
6. `GET /api/health` reports reachability and whether the random forest loads.
   It does **not** verify the scaler, so `mode: ml` there is not a guarantee
   that predictions use ML — check `method` on `/api/predict`.
7. `GET /api/stats` returns pre-baked dashboard figures. They are illustrative
   sample values, not computed from live predictions or a runtime evaluation.

## Deployment

`vercel.json` rewrites every path to `/templates/index.html`, so the browser
loads the dashboard from Vercel and calls the Flask API at the absolute URL
configured in `index.html`. The API itself can run under Gunicorn or
`python app.py`; it does not depend on the current working directory because
template, static, and model paths are resolved from the package location.

## Testing

`tests/test_api.py` uses only the standard-library `unittest` module and
Flask's test client. It covers health, safe and suspicious predictions, the
stats payload shape, and feature extraction/scoring. Run it with:

```sh
python -m unittest discover -s tests
```
