"""Flask application factory and HTTP routes."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from .model import load_model, predict

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / 'templates'
STATIC_DIR = PROJECT_ROOT / 'static'

DEFAULT_ALLOWED_ORIGINS = [
    'https://fakejobposting-two.vercel.app',
    'http://localhost:5000',
    'http://127.0.0.1:5000',
]


def _cors_origins() -> list[str]:
    """Read allowed origins from the environment, falling back to defaults."""
    configured = os.getenv('ALLOWED_ORIGINS')
    if configured is None:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in configured.split(',') if origin.strip()]


def create_app() -> Flask:
    """Create and configure the Flask app (Vercel/WSGI entrypoint)."""
    app = Flask(__name__,
                static_folder=str(STATIC_DIR),
                template_folder=str(TEMPLATES_DIR))
    CORS(app, origins=_cors_origins())

    @app.route('/')
    def index():
        return send_from_directory(str(TEMPLATES_DIR), 'index.html')

    @app.route('/api/health')
    def health():
        rf_loaded = load_model('random_forest.pkl') is not None
        return jsonify({'status': 'ok', 'ml_model': rf_loaded,
                        'mode': 'ml' if rf_loaded else 'heuristic'})

    @app.route('/api/predict', methods=['POST'])
    def predict_route():
        try:
            data = request.get_json(force=True)
            result = predict(data)
            return jsonify({
                'risk_score': round(result['risk'], 4),
                'label': result['label'],
                'confidence': round(result['confidence'] * 100, 1),
                'method': result['method'],
                'explanation': result['factors'],
                'features': result['features'],
            })
        except Exception as e:
            log.exception('Prediction error')
            return jsonify({'error': str(e)}), 500

    @app.route('/api/stats')
    def stats():
        """Pre-baked dashboard figures (illustrative, not live metrics)."""
        return jsonify({
            'dataset': {
                'total_jobs': 17880,
                'fraudulent_jobs': 866,
                'real_jobs': 17014,
                'fraud_rate_pct': 4.84,
                'features_used': 23,
            },
            'model_performance': {
                'roc_auc': 0.97,
                'f1_fake': 0.89,
                'precision': 0.91,
                'recall': 0.87,
                'accuracy': 0.98,
            },
            'top_fraud_indicators': [
                {'label': 'Suspicious phrases',     'weight': 0.30},
                {'label': 'All-caps ratio',          'weight': 0.22},
                {'label': 'No company logo',         'weight': 0.18},
                {'label': 'Urgency keywords',        'weight': 0.14},
                {'label': 'Short description',       'weight': 0.10},
                {'label': 'Money keywords',          'weight': 0.06},
            ],
            'fraud_by_employment_type': [
                {'type': 'Part-time',  'rate': 9.2},
                {'type': 'Contract',   'rate': 7.4},
                {'type': 'Other',      'rate': 6.8},
                {'type': 'Full-time',  'rate': 3.1},
                {'type': 'Internship', 'rate': 2.0},
            ],
            'fraud_by_experience': [
                {'level': 'Not Applicable', 'rate': 11.2},
                {'level': 'Entry level',    'rate': 6.8},
                {'level': 'Associate',      'rate': 4.5},
                {'level': 'Mid-Senior',     'rate': 2.9},
                {'level': 'Director',       'rate': 2.1},
                {'level': 'Executive',      'rate': 1.6},
            ],
        })

    return app
