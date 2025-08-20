# Fake News Detector (Flask + scikit-learn)

A simple web application to **train** and **serve** a fake-news detection model.

## Features
- Upload your own CSV or use a bundled sample dataset.
- Train TF‑IDF + Logistic Regression model with class balancing.
- Web UI to paste text and get predictions + confidence.
- REST API: `POST /api/predict` with `{"text": "..."}`.
- Health endpoint: `/health`.

## Project Structure
```
fake-news-detector/
  app.py
  train.py
  requirements.txt
  data/sample_news.csv
  model/                         # created after training
  static/style.css
  templates/
    base.html
    index.html
    train.html
```
## Quickstart
```bash
cd fake-news-detector
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:5000
```
Go to **Train** → tick **Use sample dataset** → Train. Then return to **Predict** and test.
Or upload your own CSV with columns: `text,label` (labels like `fake` or `real`).

## CLI Training
```bash
python train.py --csv data/sample_news.csv --out model/fake_news_model.joblib
```

## API Example
```bash
curl -X POST http://127.0.0.1:5000/api/predict   -H "Content-Type: application/json"   -d '{"text":"Breaking: celebrity adopts dragon on Mars!"}'
```

## Notes
- This is a baseline. Improve by cleaning text, adding more data, and tuning hyperparameters.
- Consider LinearSVC or CalibratedClassifierCV for stronger baselines; add calibration to get probabilities.
```
