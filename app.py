import os
import pickle
from typing import Optional, Tuple

from flask import Flask, render_template, request, flash

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret")  # for flash messages

MODEL_PATH = os.environ.get("MODEL_PATH", "stacking_catboost_model.pkl")

# Map numeric labels to friendly strings
LABEL_MAP = {0: "Negative", 1: "Positive"}

# Try to load the model once at startup
model = None
load_error = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    load_error = str(e)


def _predict_with_model(text: str) -> Tuple[Optional[int], Optional[float], Optional[str]]:
    """
    Returns (pred_label_int, pred_confidence_for_pred_label, error_message)
    Tries common input shapes: list[str] and DataFrame with column name 'review'.
    """
    if model is None:
        return None, None, f"Model not loaded: {load_error}"

    # Attempt 1: assume pipeline handles list of strings
    try:
        pred = model.predict([text])[0]
        proba = None
        try:
            # pick probability of the predicted class if available
            probs = model.predict_proba([text])[0]
            pred_idx = int(pred)
            if 0 <= pred_idx < len(probs):
                proba = float(probs[pred_idx])
        except Exception:
            pass
        return int(pred), proba, None
    except Exception:
        pass

    # Attempt 2: some pipelines expect a DataFrame with a 'review' column
    try:
        import pandas as pd
        df = pd.DataFrame({"review": [text]})
        pred = model.predict(df)[0]
        proba = None
        try:
            probs = model.predict_proba(df)[0]
            pred_idx = int(pred)
            if 0 <= pred_idx < len(probs):
                proba = float(probs[pred_idx])
        except Exception:
            pass
        return int(pred), proba, None
    except Exception as e:
        return None, None, f"Prediction failed: {e}"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None  # default for GET

    if request.method == "POST":
        review_text = (request.form.get("review") or "").strip()
        actual = request.form.get("actual")

        if not review_text:
            flash("Please enter a review before submitting.", "error")
        else:
            pred_label_int, proba, err = _predict_with_model(review_text)
            if err:
                flash(err, "error")
            else:
                pred_label_name = LABEL_MAP.get(pred_label_int, str(pred_label_int))
                result = {
                    "review": review_text,
                    "pred_label_int": pred_label_int,
                    "pred_label_name": pred_label_name,
                    "confidence": None if proba is None else round(proba * 100, 2),
                    "actual_int": int(actual) if actual in ("0", "1") else None,
                    "actual_name": LABEL_MAP.get(int(actual)) if actual in ("0", "1") else None,
                }
                if result["actual_int"] is not None:
                    result["is_correct"] = (result["actual_int"] == result["pred_label_int"])
                else:
                    result["is_correct"] = None

                print("DEBUG PRED:", result)  # For console debug

    return render_template("index.html", result=result)



if __name__ == "__main__":
    # Run the dev server
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)