# fakejobhellna

a small flask api that reads a job posting and guesses if it is fake.
it comes with a one page dashboard in `templates/index.html`.

## what it is

you post some json about a job and get back a score from 0 to 1, a
`FAKE` or `REAL` label, a confidence, the `method` used, a few plain
english factors, and the features that were extracted.

there are two ways to get a score. the ml path uses a scikit-learn
random forest with tfidf on the text. the other path is a hand written
heuristic. this checkout takes the heuristic path because the scaler
is missing. more on that below.

the flask api is packaged in `fraud_detector/`. `app.py` is a thin
entrypoint that just calls `create_app()`. model files used to live
elsewhere and now sit in `models/`.

## why i made it

i wanted a demo i could read in one sitting. a POST, a score, and a
short reason for that score. no queue, no database, no login.

i also wanted the api to be honest about how it answered. a lot of
demos look like they are running a model when they are really running
rules. so every prediction says `ml` or `heuristic` in `method`.

the dashboard was the fun part. it makes the numbers feel less like a
terminal exercise.

## run it

from the repo root

```sh
pip install -r requirements.txt
python app.py
```

that serves on port 5000 at `http://localhost:5000`. requirements
include flask, flask-cors, numpy, pandas, scikit-learn, joblib, and a
few notebook and plotting packages.

tests use the standard library runner

```sh
python -m unittest discover -s tests
```

if your `python` is python 2, use
`python3 -m unittest discover -s tests`. the tests cover health, two
predictions, the stats shape, and the feature helpers.

cors defaults to the vercel app `https://fakejobposting-two.vercel.app`
plus `http://localhost:5000` and `http://127.0.0.1:5000`. override
that with a comma separated `ALLOWED_ORIGINS`

```sh
ALLOWED_ORIGINS="https://dashboard.example.com,http://localhost:3000" python app.py
```

a short curl example

```sh
curl -X POST http://localhost:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"title": "Software Engineer", "description": "We build web services.", "has_company_logo": 1}'
```

## the endpoints

- `/` serves the dashboard from `templates/index.html`
- `/api/health` says the service is up and whether the forest loaded
- `/api/predict` takes a json posting and returns the score payload
- `/api/stats` returns pre-baked numbers for the dashboard charts

for layout, request flow, and deployment notes see
[docs/architecture.md](docs/architecture.md).

one thing to know. the dashboard in `templates/index.html` points at
a hosted api url. running `python app.py` locally does not rewire the
page by itself.

## how it decides

`fraud_detector/features.py` concatenates `title`, `company_profile`,
`description`, `requirements`, and `benefits`. it then derives 14
numeric or binary signals. things like text lengths, salary present,
urgency words, money words, exclamation marks, all caps ratio, urls,
and a flag for phrases such as wire transfer or guaranteed income.

`fraud_detector/model.py` loads artifacts lazily from `models/`. if
`random_forest.pkl`, `tfidf_vectorizer.pkl`, and `feature_scaler.pkl`
are all readable, it scales the engineered columns listed in
`models/feature_config.json`, joins them with tfidf text features, and
asks the forest for `predict_proba()`. dimension guards pad or trim
arrays so a width mismatch does not crash the request.

if any of that fails, `heuristic_score()` takes over. it adds weight
for suspicious phrases, urgency, short profiles, and shouting. it
subtracts for a company logo, a salary range, and a detailed profile.
`explain_prediction()` turns the same signals into the factors you see
in the dashboard. label is `FAKE` at 0.5 and above, otherwise `REAL`.

older notes and `/api/stats` talk about 23 engineered features. the
stats payload reports `features_used: 23`. the code here extracts 14
engineered features and adds tfidf text features on the ml path. i
kept the 23 because that is what the endpoint sends, not because i
can verify that count in this checkout.

the exploratory notebook is in `notebooks/analysis.ipynb`.

## honest bits

`feature_scaler.pkl` is not in this repo. that means the ml branch is
skipped and predictions report `method: "heuristic"`. i did not make
up a scaler or approximate one. `models/README.md` has the file
contract if you want to add it.

`/api/health` only checks the random forest. it can say `mode: ml`
while `/api/predict` still says `method: heuristic`. trust `method`
on the prediction.

`/api/stats` is illustrative. the figures are pre-baked, not live
counts or a runtime evaluation. it says 17880 total jobs, 866 fake,
a 4.84% fraud rate, `roc_auc` 0.97, and `f1_fake` 0.89. fine for
dashboard charts. do not quote them as measured results here.

the heuristic is a rule list, not a trained model. it will be wrong
on posts that happen to use the wrong words.

## license

MIT. copyright 2026 Sakshamcozykun. see [LICENSE](LICENSE).
