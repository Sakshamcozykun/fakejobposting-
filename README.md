# Fake Job Posting Detection

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-black)
![API](https://img.shields.io/badge/API-REST%2FJSON-green)
![Inference](https://img.shields.io/badge/inference-heuristic%20fallback-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

A Flask REST API plus a single-page dashboard that scores job postings for
fraud risk. Each request returns a 0–1 risk score, a `FAKE`/`REAL` label, a
confidence percentage, the inference `method`, the engineered features, and a
human-readable list of risk factors.

Inference has two paths: a TF-IDF + `RandomForestClassifier` pipeline when all
model artifacts are present, and a transparent rule-based scorer otherwise.
The current repository does **not** ship `feature_scaler.pkl`, so predictions
here use the heuristic path and report `method: "heuristic"`.

## API endpoints

| Method | Endpoint | Description | Response |
| --- | --- | --- | --- |
| `GET` | `/` | Serves the dashboard (`templates/index.html`). | HTML |
| `GET` | `/api/health` | Liveness plus random-forest load status. | `{ status, ml_model, mode }` |
| `POST` | `/api/predict` | Scores one job posting from a JSON body. | `{ risk_score, label, confidence, method, explanation, features }` |
| `GET` | `/api/stats` | Pre-baked dashboard statistics (illustrative). | Dataset, performance, and breakdown objects |

`mode` on `/api/health` reflects only whether `random_forest.pkl` loaded. The
authoritative inference method is `method` on `/api/predict`.

## Architecture

```mermaid
flowchart LR
    U[User / dashboard] -->|GET /| S[Static HTML\ntemplates/index.html]
    U -->|JSON over HTTPS| F[Flask app factory\nfraud_detector.api]
    F --> P[fraud_detector.model.predict]
    P --> FT[fraud_detector.features]
    P --> AR[(models/\nRF + TF-IDF + scaler\n+ feature_config.json)]
    P -.->|missing scaler or ML error| FT
    P --> J[JSON response\nscore + explanation]
```

See [`docs/architecture.md`](docs/architecture.md) for request flow details.

## Setup

Requires Python 3.9+ (3.10+ recommended).

```sh
git clone <your-repository-url>
cd fakejobposting
pip install -r requirements.txt
```

Dependencies include Flask, Flask-CORS, NumPy, pandas, scikit-learn, joblib,
and the notebook/plotting stack pinned in `requirements.txt`.

## Run

```sh
python app.py                       # http://localhost:5000
# or, for production-like serving:
gunicorn app:app
```

CORS defaults to `https://fakejobposting-two.vercel.app` plus localhost.
Override it with a comma-separated list:

```sh
ALLOWED_ORIGINS="https://dashboard.example.com,http://localhost:3000" python app.py
```

## Test

```sh
python -m unittest discover -s tests
```

On systems where `python` maps to Python 2, use `python3 -m unittest discover -s tests`.

## Example request

```sh
curl -X POST http://localhost:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Software Engineer",
    "company_profile": "Established software company with a detailed profile and a long history.",
    "description": "Join our product team to design and maintain reliable web services.",
    "requirements": "Bachelor degree in computer science and strong Python skills.",
    "benefits": "Competitive compensation.",
    "salary_range": "90000-120000",
    "telecommuting": 1,
    "has_company_logo": 1,
    "has_questions": 1
  }'
```

Example response (heuristic mode, abbreviated):

```json
{
  "risk_score": 0.0,
  "label": "REAL",
  "confidence": 100.0,
  "method": "heuristic",
  "explanation": [
    {"factor": "Company logo present", "impact": "medium", "direction": "safe", "detail": "..."}
  ],
  "features": {"desc_len": 74, "has_salary": 1, "suspicious_flag": 0}
}
```

## Feature engineering

`fraud_detector.features.extract_features()` combines `title`,
`company_profile`, `description`, `requirements`, and `benefits`, then derives
14 numeric/binary signals:

- **Text length** — `desc_len`, `req_len`, `profile_len`; very short postings or
  profiles are suspicious, while detailed ones are trust signals.
- **Language** — counts of urgency words (`urgent`, `ASAP`, …), money words,
  exclamation marks, ALL-CAPS characters, numbers, and URLs.
- **Phrase flag** — `suspicious_flag` matches patterns such as *wire transfer*,
  *bitcoin*, *no experience required*, and *guaranteed income*.
- **Metadata** — `has_salary`, `telecommuting`, `has_company_logo`,
  `has_questions`.

`heuristic_score()` turns these into a clipped 0–1 score (e.g. `+0.30` for a
suspicious phrase, `+0.12` per urgency word, `-0.15` for a company logo).
`explain_prediction()` maps the same features into plain-English risk and
trust factors shown in the dashboard.

The ML path concatenates TF-IDF text features with the scaled engineered
features listed in `models/feature_config.json` and calls the random forest.
Dimension guards pad or truncate arrays to the widths expected by the scaler
and classifier so a mismatch degrades to heuristics rather than crashing.

## Honest limitations

- **`feature_scaler.pkl` is not included.** Without it the ML branch is
  skipped, `method` is `heuristic`, and no scaler has been fabricated or
  approximated. See [`models/README.md`](models/README.md).
- **`/api/stats` is illustrative.** Its figures are pre-baked dashboard
  samples, not live counts, live model metrics, or a runtime evaluation. Do
  not cite them as measured results for this deployment.
- `/api/health` checks the random forest only; it can say `mode: ml` while
  predictions still use heuristics.

## Project structure

```text
fakejobposting/
├── app.py                     # thin Flask/Vercel entrypoint
├── fraud_detector/
│   ├── __init__.py            # exports create_app
│   ├── api.py                 # routes, CORS, app factory
│   ├── model.py               # lazy loading, ML + fallback, predict()
│   └── features.py            # extraction, heuristics, explanations
├── templates/index.html       # dashboard UI
├── static/.gitkeep
├── models/
│   ├── README.md              # artifact contract and fallback notes
│   ├── feature_config.json
│   ├── random_forest.pkl
│   └── tfidf_vectorizer.pkl   # feature_scaler.pkl intentionally absent
├── notebooks/analysis.ipynb
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── docs/architecture.md
├── requirements.txt
├── vercel.json
├── LICENSE
└── README.md
```

## Roadmap

- [ ] Supply a scaler fitted on the exact training feature order, or retrain
      and export a complete, versioned artifact bundle.
- [ ] Add real, reproducible evaluation metrics to replace the illustrative
      `/api/stats` values.
- [ ] Track inference method and drift in a lightweight logging/metrics layer.
- [ ] Add CI running `python -m unittest discover -s tests`.
- [ ] Add batch scoring and a small validation CLI for new postings.
- [ ] Document model versioning and artifact checksums.

## License

MIT © 2026 Sakshamcozykun. See [LICENSE](LICENSE).
