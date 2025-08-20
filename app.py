from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
import os, joblib, json
from werkzeug.utils import secure_filename
from train import train_model

UPLOAD_FOLDER = "uploads"
MODEL_PATH = "model/fake_news_model.joblib"
ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

@app.route("/", methods=["GET"])
def index():
    has_model = model is not None
    return render_template("index.html", has_model=has_model)

@app.route("/predict", methods=["POST"])
def predict():
    global model
    text = request.form.get("text","").strip()
    if not text:
        flash("Please paste some text.", "warning")
        return redirect(url_for("index"))
    if model is None:
        flash("No model found. Train one first on the Train page.", "danger")
        return redirect(url_for("train_page"))
    label = model.predict([text])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba([text])[0].max())
    return render_template("index.html", result={"label": label, "confidence": proba}, has_model=True, text=text)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    global model
    data = request.get_json(force=True) or {}
    text = data.get("text","").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    if model is None:
        return jsonify({"error": "model not trained"}), 400
    label = model.predict([text])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba([text])[0].max())
    return jsonify({"label": label, "confidence": proba})

@app.route("/train", methods=["GET", "POST"])
def train_page():
    global model
    if request.method == "POST":
        # Either use uploaded CSV or sample
        use_sample = request.form.get("use_sample") == "on"
        csv_path = None
        if use_sample:
            csv_path = "data/sample_news.csv"
        else:
            file = request.files.get("file")
            if not file or file.filename == "":
                flash("Upload a CSV or tick 'Use sample dataset'.", "warning")
                return redirect(url_for("train_page"))
            if not allowed_file(file.filename):
                flash("Only .csv files are allowed.", "warning")
                return redirect(url_for("train_page"))
            filename = secure_filename(file.filename)
            csv_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(csv_path)

        try:
            metrics = train_model(csv_path, MODEL_PATH)
            model = load_model()
            flash("Training completed successfully.", "success")
            return render_template("train.html", trained=True, metrics=json.dumps(metrics, indent=2))
        except Exception as e:
            flash(f"Training failed: {e}", "danger")
            return redirect(url_for("train_page"))
    return render_template("train.html", trained=False)

@app.route("/health")
def health():
    return jsonify({"status": "ok", "has_model": os.path.exists(MODEL_PATH)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
