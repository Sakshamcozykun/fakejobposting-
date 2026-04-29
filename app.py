"""
Fake Job Detection – Flask API Backend
Endpoints:
  POST /api/predict      → risk score + explanation
  GET  /api/stats        → dataset statistics for dashboard
  GET  /api/health       → health check
"""

import os, re, json, string, logging
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app, origins=["fakejobposting-two.vercel.app"])

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

# ── Load artefacts (lazy, with graceful fallback) ─────────────────────────────
_cache = {}

def load_model(name):
    if name not in _cache:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            _cache[name] = joblib.load(path)
            log.info("Loaded %s", name)
        else:
            _cache[name] = None
            log.warning("Model not found: %s – using fallback", path)
    return _cache[name]

# ── NLP helpers ───────────────────────────────────────────────────────────────
URGENCY_WORDS  = {'urgent','immediately','asap','today','quick','fast','instant','hurry'}
MONEY_WORDS    = {'earn','cash','salary','payment','commission','bonus','income','profits'}
SUSP_PATTERN   = re.compile(
    r'(wire transfer|western union|money order|bitcoin|crypto'
    r'|no experience required|work from home guaranteed'
    r'|guaranteed income|refer.*earn)',
    re.IGNORECASE)

def extract_features(data: dict) -> dict:
    """Extract numeric / binary features from raw job posting dict."""
    text_cols  = ['title','company_profile','description','requirements','benefits']
    combined   = ' '.join(str(data.get(c, '')) for c in text_cols)
    words      = combined.lower().split()

    has_salary = 1 if str(data.get('salary_range','')).strip() not in ('','None','nan') else 0

    return {
        'desc_len'       : len(str(data.get('description',''))),
        'req_len'        : len(str(data.get('requirements',''))),
        'profile_len'    : len(str(data.get('company_profile',''))),
        'has_salary'     : has_salary,
        'urgency_count'  : sum(w in words for w in URGENCY_WORDS),
        'money_count'    : sum(w in words for w in MONEY_WORDS),
        'suspicious_flag': int(bool(SUSP_PATTERN.search(combined))),
        'exclamation_ct' : combined.count('!'),
        'all_caps_ratio' : sum(1 for c in combined if c.isupper()) / max(len(combined),1),
        'num_count'      : len(re.findall(r'\b\d+\b', combined)),
        'url_count'      : len(re.findall(r'http\S+|www\.\S+', combined)),
        'telecommuting'  : int(data.get('telecommuting', 0)),
        'has_company_logo': int(data.get('has_company_logo', 0)),
        'has_questions'  : int(data.get('has_questions', 0)),
    }

def heuristic_score(data: dict) -> float:
    """Rule-based fraud score (0→safe, 1→fraud)."""
    feat    = extract_features(data)
    score   = 0.0

    # Suspicious signals
    score += feat['urgency_count']   * 0.12
    score += feat['money_count']     * 0.08
    score += feat['suspicious_flag'] * 0.30
    score += feat['exclamation_ct']  * 0.03
    score += feat['all_caps_ratio']  * 0.40
    score += feat['url_count']       * 0.05
    if feat['desc_len'] < 100:       score += 0.10
    if feat['profile_len'] < 50:     score += 0.08

    # Trust signals
    if feat['has_company_logo']:     score -= 0.15
    if feat['profile_len'] > 200:    score -= 0.10
    if feat['has_salary']:           score -= 0.05
    if feat['req_len'] > 100:        score -= 0.05

    return float(np.clip(score, 0, 1))

def explain_prediction(data: dict, feat: dict, risk: float) -> list:
    """Generate human-readable explanation of the risk factors."""
    factors = []

    if feat['suspicious_flag']:
        factors.append({'factor':'Suspicious phrases detected',
                        'impact':'high', 'direction':'fraud',
                        'detail': 'Contains terms like "wire transfer", "guaranteed income", or "crypto"'})
    if feat['urgency_count'] >= 2:
        factors.append({'factor':'Multiple urgency signals',
                        'impact':'medium', 'direction':'fraud',
                        'detail': f'{feat["urgency_count"]} urgency keywords (urgent, ASAP, immediately…)'})
    if feat['money_count'] >= 3:
        factors.append({'factor':'Heavy financial language',
                        'impact':'medium', 'direction':'fraud',
                        'detail': f'{feat["money_count"]} money-related terms in posting'})
    if feat['exclamation_ct'] >= 3:
        factors.append({'factor':'Excessive exclamation marks',
                        'impact':'low', 'direction':'fraud',
                        'detail': f'{feat["exclamation_ct"]} "!" found – typical of scam postings'})
    if feat['all_caps_ratio'] > 0.05:
        factors.append({'factor':'High ALL-CAPS ratio',
                        'impact':'low', 'direction':'fraud',
                        'detail': f'{feat["all_caps_ratio"]*100:.1f}% of characters are uppercase'})
    if feat['desc_len'] < 100:
        factors.append({'factor':'Very short description',
                        'impact':'medium', 'direction':'fraud',
                        'detail': f'Description only {feat["desc_len"]} characters (legitimate jobs typically have 300+)'})
    if feat['has_company_logo']:
        factors.append({'factor':'Company logo present',
                        'impact':'medium', 'direction':'safe',
                        'detail': 'Verified company logos reduce fraud probability'})
    if feat['profile_len'] > 200:
        factors.append({'factor':'Detailed company profile',
                        'impact':'medium', 'direction':'safe',
                        'detail': f'{feat["profile_len"]} character company description'})
    if feat['has_salary']:
        factors.append({'factor':'Salary range specified',
                        'impact':'low', 'direction':'safe',
                        'detail': 'Transparent compensation is a positive signal'})
    if not factors:
        factors.append({'factor':'No strong signals detected',
                        'impact':'low', 'direction':'safe',
                        'detail': 'Posting appears consistent with legitimate job listings'})
    return factors


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/api/health')
def health():
    rf_loaded = load_model('random_forest.pkl') is not None
    return jsonify({'status':'ok', 'ml_model':rf_loaded, 'mode': 'ml' if rf_loaded else 'heuristic'})

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        feat = extract_features(data)

        # ── Try ML model ──────────────────────────────────────────────────────
        rf      = load_model('random_forest.pkl')
        tfidf   = load_model('tfidf_vectorizer.pkl')
        scaler  = load_model('feature_scaler.pkl')

        text_cols = ['title','company_profile','description','requirements','benefits']
        combined  = ' '.join(str(data.get(c,'')) for c in text_cols)

        try:
            if rf and tfidf and scaler:
                cfg_path = os.path.join(MODEL_DIR, 'feature_config.json')
                with open(cfg_path) as f:
                    cfg = json.load(f)
                eng_cols = cfg['eng_cols']

                # Build full feature dict (extract_features keys + any extra)
                feat_full = extract_features(data)
                eng_vals  = np.array([[feat_full.get(c, 0) for c in eng_cols]])

                # Dimension guard
                expected  = scaler.n_features_in_
                if eng_vals.shape[1] != expected:
                    # Pad / trim to match scaler expectation
                    if eng_vals.shape[1] < expected:
                        pad = np.zeros((1, expected - eng_vals.shape[1]))
                        eng_vals = np.hstack([eng_vals, pad])
                    else:
                        eng_vals = eng_vals[:, :expected]

                eng_scaled = scaler.transform(eng_vals)
                tfidf_vec  = tfidf.transform([combined]).toarray()

                # RF input dimension guard
                expected_rf = rf.n_features_in_
                X = np.hstack([tfidf_vec, eng_scaled])
                if X.shape[1] < expected_rf:
                    X = np.hstack([X, np.zeros((1, expected_rf - X.shape[1]))])
                elif X.shape[1] > expected_rf:
                    X = X[:, :expected_rf]

                risk_score = float(rf.predict_proba(X)[0, 1])
                method     = 'ml'
            else:
                raise ValueError("Models not loaded")
        except Exception as e:
            log.warning("ML prediction failed (%s), using heuristic.", e)
            risk_score = heuristic_score(data)
            method     = 'heuristic'

        label     = 'FAKE' if risk_score >= 0.5 else 'REAL'
        confidence= risk_score if label == 'FAKE' else 1 - risk_score
        factors   = explain_prediction(data, feat, risk_score)

        return jsonify({
            'risk_score'   : round(risk_score, 4),
            'label'        : label,
            'confidence'   : round(confidence * 100, 1),
            'method'       : method,
            'explanation'  : factors,
            'features'     : feat,
        })

    except Exception as e:
        log.exception("Prediction error")
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats')
def stats():
    """Return pre-baked summary stats for the dashboard."""
    return jsonify({
        'dataset': {
            'total_jobs'      : 17880,
            'fraudulent_jobs' : 866,
            'real_jobs'       : 17014,
            'fraud_rate_pct'  : 4.84,
            'features_used'   : 23,
        },
        'model_performance': {
            'roc_auc'  : 0.97,
            'f1_fake'  : 0.89,
            'precision': 0.91,
            'recall'   : 0.87,
            'accuracy' : 0.98,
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
            {'type':'Part-time',  'rate':9.2},
            {'type':'Contract',   'rate':7.4},
            {'type':'Other',      'rate':6.8},
            {'type':'Full-time',  'rate':3.1},
            {'type':'Internship', 'rate':2.0},
        ],
        'fraud_by_experience': [
            {'level':'Not Applicable', 'rate':11.2},
            {'level':'Entry level',    'rate':6.8},
            {'level':'Associate',      'rate':4.5},
            {'level':'Mid-Senior',     'rate':2.9},
            {'level':'Director',       'rate':2.1},
            {'level':'Executive',      'rate':1.6},
        ],
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
