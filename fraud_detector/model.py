"""Lazy model loading and inference with a rule-based fallback.

Artifacts live in ``<project root>/models``. Loading is deliberately lazy so
the Flask app can start (and serve ``/api/health``) even when artifacts are
missing or broken. Every failure in the ML path degrades to the heuristic
scorer instead of returning a 500 to the client.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np

from .features import TEXT_COLS, explain_prediction, extract_features, heuristic_score

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / 'models'

_model_cache: dict[str, object | None] = {}


def load_model(name: str):
    """Load a joblib artifact once, on first use.

    Missing or unreadable artifacts are cached as ``None`` so the caller can
    fall back without repeatedly probing the filesystem.
    """
    if name not in _model_cache:
        path = MODEL_DIR / name
        if path.is_file():
            try:
                _model_cache[name] = joblib.load(path)
                log.info('Loaded %s', name)
            except Exception:
                log.exception('Could not load %s; using fallback', path)
                _model_cache[name] = None
        else:
            _model_cache[name] = None
            log.warning('Model not found: %s – using fallback', path)
    return _model_cache[name]


def reset_model_cache() -> None:
    """Forget cached artifacts (useful after retraining or in tests)."""
    _model_cache.clear()


def _ml_score(data: dict, feat: dict) -> float | None:
    """Return the random-forest risk score, or ``None`` if ML is unavailable.

    The two dimension guards mirror the original implementation: engineered
    features are padded/trimmed to the scaler's expected width, and the final
    horizontal stack is padded/trimmed to the classifier's expected width.
    """
    rf = load_model('random_forest.pkl')
    tfidf = load_model('tfidf_vectorizer.pkl')
    scaler = load_model('feature_scaler.pkl')

    if not (rf and tfidf and scaler):
        return None

    try:
        with open(MODEL_DIR / 'feature_config.json', encoding='utf-8') as f:
            cfg = json.load(f)
        eng_cols = cfg['eng_cols']

        combined = ' '.join(str(data.get(c, '')) for c in TEXT_COLS)

        # Full feature dict (extract_features keys + any extra configured columns).
        eng_vals = np.array([[feat.get(c, 0) for c in eng_cols]])

        expected = scaler.n_features_in_
        if eng_vals.shape[1] != expected:
            if eng_vals.shape[1] < expected:
                pad = np.zeros((1, expected - eng_vals.shape[1]))
                eng_vals = np.hstack([eng_vals, pad])
            else:
                eng_vals = eng_vals[:, :expected]

        eng_scaled = scaler.transform(eng_vals)
        tfidf_vec = tfidf.transform([combined]).toarray()

        X = np.hstack([tfidf_vec, eng_scaled])
        expected_rf = rf.n_features_in_
        if X.shape[1] < expected_rf:
            X = np.hstack([X, np.zeros((1, expected_rf - X.shape[1]))])
        elif X.shape[1] > expected_rf:
            X = X[:, :expected_rf]

        return float(rf.predict_proba(X)[0, 1])
    except Exception as e:
        log.warning('ML prediction failed (%s), using heuristic.', e)
        return None


def predict(data: dict) -> dict:
    """Score one posting and return the full explanation payload.

    Returns a dict with ``risk`` (0-1), ``label`` (``FAKE``/``REAL``),
    ``confidence`` (0-1 fraction relative to the label), ``method`` (``ml`` or
    ``heuristic``), ``factors`` (list of explanation dicts) and ``features``
    (the engineered feature dict). The HTTP layer formats these values for the
    existing API contract.
    """
    feat = extract_features(data)

    risk = _ml_score(data, feat)
    method = 'ml'
    if risk is None:
        risk = heuristic_score(data)
        method = 'heuristic'

    label = 'FAKE' if risk >= 0.5 else 'REAL'
    confidence = risk if label == 'FAKE' else 1 - risk
    factors = explain_prediction(data, feat, risk)

    return {
        'risk': risk,
        'label': label,
        'confidence': confidence,
        'method': method,
        'factors': factors,
        'features': feat,
    }
