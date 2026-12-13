"""
FLASK WEB APPLICATION - Disaster Tweet Classifier
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

System architecture (IT414 Phase 5 requirement):
  1. User interface   - templates/index.html: the user types a tweet
  2. API request      - static/script.js sends it to POST /api/predict as JSON
  3. Preprocessing    - src/preprocessing.py clean_text() (same code used in training)
  4. Trained ML model - TF-IDF vectorizer + LinearSVC loaded from models/
  5. System output    - the predicted category is returned as JSON and shown on the page

Endpoints:
  GET  /              web page
  POST /api/predict   {"text": "..."} -> prediction JSON
  GET  /api/health    model status

Run from the project root folder:
    python app/app.py
then open http://127.0.0.1:5000
"""

import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import MAX_CHARS, DisasterPredictor, InvalidTweetError  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("disaster-app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024   # reject request bodies larger than 16 KB
app.json.sort_keys = False

# Load the saved model, vectorizer and model info ONCE when the server starts.
predictor = DisasterPredictor()
log.info("Loaded model: %s (%d TF-IDF features)", predictor.model_name, len(predictor.feature_names))


def error_response(message, status):
    return jsonify({"success": False, "error": message}), status


@app.route("/")
def index():
    return render_template("index.html",
                           model_name=predictor.model_name,
                           metrics=predictor.info["test_metrics"],
                           max_chars=MAX_CHARS)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": predictor.model_name,
        "features": len(predictor.feature_names),
        "labels": predictor.labels,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "text" not in data:
        return error_response('Send JSON like {"text": "your tweet"}.', 400)
    try:
        result = predictor.predict(data["text"])
    except InvalidTweetError as e:
        return error_response(str(e), 400)
    log.info("Prediction: %s (score %+.4f)", result["label_name"], result["decision_score"])
    return jsonify({"success": True, "input": data["text"].strip(), **result})


# ---------------------------------------------------------------------------
# Error handling: API routes always answer with JSON, never an HTML error page
# ---------------------------------------------------------------------------
@app.errorhandler(HTTPException)
def handle_http_error(e):
    if request.path.startswith("/api/"):
        messages = {404: "API endpoint not found.",
                    405: "Method not allowed. Use POST for /api/predict.",
                    413: "Request is too large."}
        return error_response(messages.get(e.code, e.description), e.code)
    return e


@app.errorhandler(Exception)
def handle_unexpected_error(e):
    log.exception("Unexpected error")
    if request.path.startswith("/api/"):
        return error_response("Something went wrong on the server. Please try again.", 500)
    return "Internal server error", 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))   # tests run the app on a different port
    print(f"\n  Disaster Tweet Classifier running at http://127.0.0.1:{port}  (press CTRL+C to stop)\n")
    app.run(host="127.0.0.1", port=port, debug=False)
