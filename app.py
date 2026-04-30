from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__, static_folder=".")
CORS(app)

# ── Load model once at startup ────────────────────────────────────────────────
MODEL_PATH = "salary_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "salary_model.pkl not found. Run 'python model.py' first to train and save the model."
    )

with open(MODEL_PATH, "rb") as f:
    saved = pickle.load(f)

pipeline      = saved["pipeline"]
label_encoder = saved["label_encoder"]

# ── Serve index.html ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

# ── Prediction endpoint ───────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        experience = float(data["experience"])
        age        = float(data["age"])
        gender     = data["gender"]          # "Male" or "Female"
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    # Encode gender
    gender_enc = 1.0 if gender == "Male" else 0.0

    # Feature engineering (must match model.py)
    exp_x_age   = experience * age
    exp_per_age = experience / age if age != 0 else 0

    features = np.array([[experience, age, gender_enc, exp_x_age, exp_per_age]])

    prediction   = pipeline.predict(features)[0]
    probabilities = pipeline.predict_proba(features)[0]
    classes       = pipeline.classes_.tolist()

    prob_dict = {cls: round(float(prob) * 100, 1)
                 for cls, prob in zip(classes, probabilities)}

    return jsonify({
        "prediction":    prediction,
        "probabilities": prob_dict
    })

if __name__ == "__main__":
    print("Starting Flask server at http://localhost:5000")
    app.run(debug=True, port=5000)
