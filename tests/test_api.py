"""Tests for the fraud-detection API and feature engineering helpers.

Run from the repository root with::

    python -m unittest discover -s tests
"""

import unittest

from fraud_detector.api import create_app
from fraud_detector.features import extract_features, heuristic_score

SAFE_POSTING = {
    'title': 'Software Engineer',
    'company_profile': (
        'Example Corp is an established software company with a long history '
        'of building reliable products for customers across many industries '
        'and communities around the world.'
    ),
    'description': (
        'We are hiring a software engineer to join our product team. You will '
        'design and maintain web services, collaborate with colleagues, review '
        'code, and help deliver high quality features to our customers on a '
        'consistent basis.'
    ),
    'requirements': (
        'Bachelor degree in computer science or equivalent experience. '
        'Candidates should have strong Python skills, familiarity with web '
        'frameworks, testing practices, databases, and clear written '
        'communication.'
    ),
    'benefits': 'Competitive compensation and flexible working arrangements.',
    'salary_range': '90000-120000',
    'telecommuting': 1,
    'has_company_logo': 1,
    'has_questions': 1,
}

SUSPICIOUS_POSTING = {
    'title': 'Work from home guaranteed',
    'company_profile': '',
    'description': (
        'URGENT wire transfer bitcoin crypto. Earn cash guaranteed income '
        'ASAP immediately today.'
    ),
    'requirements': 'No experience required',
    'benefits': 'Quick instant money order referral earn!!!',
    'salary_range': '',
    'telecommuting': 1,
    'has_company_logo': 0,
    'has_questions': 0,
}

EXPECTED_FEATURES = {
    'desc_len', 'req_len', 'profile_len', 'has_salary', 'urgency_count',
    'money_count', 'suspicious_flag', 'exclamation_ct', 'all_caps_ratio',
    'num_count', 'url_count', 'telecommuting', 'has_company_logo',
    'has_questions',
}


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_health(self):
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body['status'], 'ok')
        self.assertIn(body['mode'], {'ml', 'heuristic'})
        self.assertIsInstance(body['ml_model'], bool)
        self.assertEqual(body['ml_model'], body['mode'] == 'ml')

    def test_predict_safe_posting(self):
        response = self.client.post('/api/predict', json=SAFE_POSTING)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(set(body), {
            'risk_score', 'label', 'confidence', 'method', 'explanation', 'features',
        })
        self.assertIn(body['method'], {'ml', 'heuristic'})
        self.assertGreaterEqual(body['risk_score'], 0)
        self.assertLessEqual(body['risk_score'], 1)
        self.assertGreaterEqual(body['confidence'], 0)
        self.assertLessEqual(body['confidence'], 100)
        self.assertTrue(body['explanation'])
        self.assertEqual(set(body['features']), EXPECTED_FEATURES)
        if body['method'] == 'heuristic':
            self.assertEqual(body['label'], 'REAL')

    def test_predict_suspicious_posting(self):
        response = self.client.post('/api/predict', json=SUSPICIOUS_POSTING)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn(body['method'], {'ml', 'heuristic'})
        self.assertIn(body['label'], {'FAKE', 'REAL'})
        self.assertTrue(body['explanation'])
        if body['method'] == 'heuristic':
            self.assertEqual(body['label'], 'FAKE')
            self.assertGreaterEqual(body['risk_score'], 0.5)

    def test_stats_shape(self):
        response = self.client.get('/api/stats')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(set(body), {
            'dataset', 'model_performance', 'top_fraud_indicators',
            'fraud_by_employment_type', 'fraud_by_experience',
        })
        self.assertEqual(set(body['dataset']), {
            'total_jobs', 'fraudulent_jobs', 'real_jobs',
            'fraud_rate_pct', 'features_used',
        })
        self.assertEqual(set(body['model_performance']), {
            'roc_auc', 'f1_fake', 'precision', 'recall', 'accuracy',
        })
        self.assertEqual(len(body['top_fraud_indicators']), 6)
        self.assertEqual(len(body['fraud_by_employment_type']), 5)
        self.assertEqual(len(body['fraud_by_experience']), 6)


class FeaturesTestCase(unittest.TestCase):
    def test_extract_features(self):
        features = extract_features(SUSPICIOUS_POSTING)
        self.assertEqual(set(features), EXPECTED_FEATURES)
        self.assertEqual(features['suspicious_flag'], 1)
        self.assertGreaterEqual(features['urgency_count'], 2)
        self.assertEqual(features['has_salary'], 0)
        self.assertEqual(features['desc_len'], len(SUSPICIOUS_POSTING['description']))

    def test_heuristic_score_separates_safe_and_suspicious(self):
        safe_score = heuristic_score(SAFE_POSTING)
        suspicious_score = heuristic_score(SUSPICIOUS_POSTING)
        self.assertGreaterEqual(safe_score, 0)
        self.assertLessEqual(suspicious_score, 1)
        self.assertLess(safe_score, suspicious_score)


if __name__ == '__main__':
    unittest.main()
