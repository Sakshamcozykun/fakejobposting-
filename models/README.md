# model artifacts

this folder holds the files `fraud_detector.model` loads on the first
prediction. loading is lazy, so a broken or missing file does not stop
the flask api from starting.

## what belongs here

- `random_forest.pkl` the trained classifier, used for `predict_proba()`
- `tfidf_vectorizer.pkl` the fitted vectorizer for the combined text fields
- `feature_scaler.pkl` the scaler for the engineered numeric features
- `feature_config.json` the text columns, `eng_cols` order, and tfidf width

the first two and the json config are present here. the scaler is
not. i did not invent one.

## what happens now

the ml path needs all three pickle files. without `feature_scaler.pkl`
it bails out and `fraud_detector.features.heuristic_score()` scores the
posting instead. you can see it in every response

```json
{"method": "heuristic", "label": "FAKE", "risk_score": 0.82}
```

`/api/health` only checks for the forest. it can say `mode: ml` even
when predictions fall back. look at `method` on `/api/predict` for the
real answer.

## if you add the scaler

fit it on the training features in the exact `eng_cols` order from
`feature_config.json`, then save it as `models/feature_scaler.pkl` with
`joblib.dump`. call `reset_model_cache()` in a running process, or just
restart the app. the ml code scales the engineered columns, stacks them
with the tfidf vector, and pads or trims to the widths the artifacts
expect. those guards keep the service up, they do not replace artifacts
trained in the same feature order.

the analysis that led to these features is in
`notebooks/analysis.ipynb`.
