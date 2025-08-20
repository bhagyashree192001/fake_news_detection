import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import joblib
from pathlib import Path

def train_model(csv_path: str, model_out: str = "model/fake_news_model.joblib"):
    df = pd.read_csv(csv_path)
    if not {"text","label"}.issubset(df.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")
    df = df.dropna(subset=["text","label"])
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    classes = sorted(y.unique())
    weights = compute_class_weight("balanced", classes=classes, y=y)
    class_weight = {c:w for c,w in zip(classes, weights)}

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=1, max_df=0.95, ngram_range=(1,2), strip_accents="unicode", stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight))
    ])

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    acc = float(accuracy_score(yte, pred))
    report = classification_report(yte, pred, output_dict=True)

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_out)

    return {
        "model_path": model_out,
        "accuracy": acc,
        "classes": classes,
        "report": report
    }

if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV with columns: text,label")
    ap.add_argument("--out", default="model/fake_news_model.joblib", help="Where to save model")
    args = ap.parse_args()

    metrics = train_model(args.csv, args.out)
    print(json.dumps(metrics, indent=2))
