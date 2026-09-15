# Model artifacts

This directory holds the serialized artifacts used by `fraud_detector.model`.
Artifacts are loaded **lazily** on the first prediction request; a missing or
unreadable artifact never prevents the API from starting.

| File | Status in this repo | Purpose |
| --- | --- | --- |
| `random_forest.pkl` | Included | Trained `RandomForestClassifier`; supplies `predict_proba()` risk scores. |
| `tfidf_vectorizer.pkl` | Included | Fitted TF-IDF vectorizer for the combined text fields. |
| `feature_scaler.pkl` | **Not included** | Scaler for the engineered numeric features (`StandardScaler`-style, with `n_features_in_`). |
| `feature_config.json` | Included | Text columns, ordered engineered feature columns (`eng_cols`), and configured TF-IDF width. |

## Actual inference behaviour

The ML path in `fraud_detector.model.predict()` requires **all three** artifacts:
the random forest, the TF-IDF vectorizer, and the feature scaler. Because
`feature_scaler.pkl` is absent here, the ML branch is skipped and predictions
are produced by the transparent rule-based scorer in
`fraud_detector.features.heuristic_score()`.

The API reports this honestly in every prediction response:

```json
{ "method": "heuristic", "risk_score": 0.82, "label": "FAKE", ... }
```

A scaler has **not** been synthesized or approximated. Do not treat the current
`method: ml` code path as active in this checkout. Note also that `/api/health`
checks only for `random_forest.pkl`: it can report `"ml_model": true` and
`"mode": "ml"` even when the scaler is missing and predictions fall back to
heuristics. Inspect `method` on `/api/predict` for the authoritative answer.

## Adding the missing scaler

1. Fit a scaler on the engineered features from the **training data** used for
   the forest, in the exact `eng_cols` order from `feature_config.json`.
2. Serialize it with `joblib.dump(scaler, 'models/feature_scaler.pkl')`.
3. Call `fraud_detector.model.reset_model_cache()` if the process is already
   running, then restart the app.

The classifier input is `hstack([tfidf_vectorizer.transform(text),
scaler.transform(engineered_features)])`. The original dimension guards pad
with zeros or truncate to `scaler.n_features_in_` and `rf.n_features_in_`;
they keep the service alive when dimensions drift, but they are **not** a
substitute for artifacts trained with a consistent feature order and width.

The exploratory analysis that produced these artifacts is in
`notebooks/analysis.ipynb`.
