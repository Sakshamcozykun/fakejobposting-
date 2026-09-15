"""Feature engineering and rule-based scoring for job-posting fraud detection.

The functions in this module are intentionally dependency-light (only NumPy is
needed for clipping) and side-effect free so they can be reused by the ML
pipeline, the API, and tests. Behaviour is preserved from the original
``app.py`` implementation.
"""

from __future__ import annotations

import re

import numpy as np

# Text fields that are concatenated before searching for signals.
TEXT_COLS = ['title', 'company_profile', 'description', 'requirements', 'benefits']

URGENCY_WORDS = {'urgent', 'immediately', 'asap', 'today', 'quick', 'fast', 'instant', 'hurry'}
MONEY_WORDS = {'earn', 'cash', 'salary', 'payment', 'commission', 'bonus', 'income', 'profits'}
SUSP_PATTERN = re.compile(
    r'(wire transfer|western union|money order|bitcoin|crypto'
    r'|no experience required|work from home guaranteed'
    r'|guaranteed income|refer.*earn)',
    re.IGNORECASE,
)


def extract_features(data: dict) -> dict:
    """Extract numeric / binary features from a raw job posting dict."""
    combined = ' '.join(str(data.get(c, '')) for c in TEXT_COLS)
    words = combined.lower().split()

    has_salary = 1 if str(data.get('salary_range', '')).strip() not in ('', 'None', 'nan') else 0

    return {
        'desc_len': len(str(data.get('description', ''))),
        'req_len': len(str(data.get('requirements', ''))),
        'profile_len': len(str(data.get('company_profile', ''))),
        'has_salary': has_salary,
        'urgency_count': sum(w in words for w in URGENCY_WORDS),
        'money_count': sum(w in words for w in MONEY_WORDS),
        'suspicious_flag': int(bool(SUSP_PATTERN.search(combined))),
        'exclamation_ct': combined.count('!'),
        'all_caps_ratio': sum(1 for c in combined if c.isupper()) / max(len(combined), 1),
        'num_count': len(re.findall(r'\b\d+\b', combined)),
        'url_count': len(re.findall(r'http\S+|www\.\S+', combined)),
        'telecommuting': int(data.get('telecommuting', 0)),
        'has_company_logo': int(data.get('has_company_logo', 0)),
        'has_questions': int(data.get('has_questions', 0)),
    }


def heuristic_score(data: dict) -> float:
    """Rule-based fraud score (0 -> safe, 1 -> fraud)."""
    feat = extract_features(data)
    score = 0.0

    # Suspicious signals
    score += feat['urgency_count'] * 0.12
    score += feat['money_count'] * 0.08
    score += feat['suspicious_flag'] * 0.30
    score += feat['exclamation_ct'] * 0.03
    score += feat['all_caps_ratio'] * 0.40
    score += feat['url_count'] * 0.05
    if feat['desc_len'] < 100:
        score += 0.10
    if feat['profile_len'] < 50:
        score += 0.08

    # Trust signals
    if feat['has_company_logo']:
        score -= 0.15
    if feat['profile_len'] > 200:
        score -= 0.10
    if feat['has_salary']:
        score -= 0.05
    if feat['req_len'] > 100:
        score -= 0.05

    return float(np.clip(score, 0, 1))


def explain_prediction(data: dict, feat: dict, risk: float) -> list:
    """Generate a human-readable explanation of the risk factors.

    ``data`` and ``risk`` are accepted for API compatibility with the original
    implementation; the explanation itself is derived from ``feat``.
    """
    factors = []

    if feat['suspicious_flag']:
        factors.append({'factor': 'Suspicious phrases detected',
                        'impact': 'high', 'direction': 'fraud',
                        'detail': 'Contains terms like "wire transfer", "guaranteed income", or "crypto"'})
    if feat['urgency_count'] >= 2:
        factors.append({'factor': 'Multiple urgency signals',
                        'impact': 'medium', 'direction': 'fraud',
                        'detail': f'{feat["urgency_count"]} urgency keywords (urgent, ASAP, immediately…)'})
    if feat['money_count'] >= 3:
        factors.append({'factor': 'Heavy financial language',
                        'impact': 'medium', 'direction': 'fraud',
                        'detail': f'{feat["money_count"]} money-related terms in posting'})
    if feat['exclamation_ct'] >= 3:
        factors.append({'factor': 'Excessive exclamation marks',
                        'impact': 'low', 'direction': 'fraud',
                        'detail': f'{feat["exclamation_ct"]} "!" found – typical of scam postings'})
    if feat['all_caps_ratio'] > 0.05:
        factors.append({'factor': 'High ALL-CAPS ratio',
                        'impact': 'low', 'direction': 'fraud',
                        'detail': f'{feat["all_caps_ratio"]*100:.1f}% of characters are uppercase'})
    if feat['desc_len'] < 100:
        factors.append({'factor': 'Very short description',
                        'impact': 'medium', 'direction': 'fraud',
                        'detail': f'Description only {feat["desc_len"]} characters (legitimate jobs typically have 300+)'})
    if feat['has_company_logo']:
        factors.append({'factor': 'Company logo present',
                        'impact': 'medium', 'direction': 'safe',
                        'detail': 'Verified company logos reduce fraud probability'})
    if feat['profile_len'] > 200:
        factors.append({'factor': 'Detailed company profile',
                        'impact': 'medium', 'direction': 'safe',
                        'detail': f'{feat["profile_len"]} character company description'})
    if feat['has_salary']:
        factors.append({'factor': 'Salary range specified',
                        'impact': 'low', 'direction': 'safe',
                        'detail': 'Transparent compensation is a positive signal'})
    if not factors:
        factors.append({'factor': 'No strong signals detected',
                        'impact': 'low', 'direction': 'safe',
                        'detail': 'Posting appears consistent with legitimate job listings'})
    return factors
