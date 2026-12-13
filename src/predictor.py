"""
PREDICTOR - loads the saved model and makes predictions for new tweets.
IT414 Final Project: Disaster Tweet Classification

Used by the Flask app (app/app.py) and verified in Phase 6.
The prediction pipeline is exactly the one used in training:

    raw tweet --> preprocessing.clean_text()        (same code as Phase 2)
              --> tfidf_vectorizer.transform()      (vectorizer fitted in Phase 3)
              --> best_model.predict()              (LinearSVC trained in Phase 4)

Nothing is hardcoded: every label comes from the saved model.
"""

import json
import sys
from pathlib import Path

import joblib

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from preprocessing import clean_text  # noqa: E402

MODELS_DIR = ROOT / "models"
MAX_CHARS = 1000   # tweets are at most 280 characters; anything far longer is rejected


class InvalidTweetError(ValueError):
    """Raised when the input cannot be classified (wrong type, empty, too long, no words)."""


class DisasterPredictor:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        self.model = joblib.load(models_dir / "best_model.pkl")
        self.vectorizer = joblib.load(models_dir / "tfidf_vectorizer.pkl")
        self.info = json.loads((models_dir / "best_model_info.json").read_text(encoding="utf-8"))
        self.labels = {int(k): v for k, v in self.info["labels"].items()}
        self.feature_names = self.vectorizer.get_feature_names_out()
        n_vocab = len(self.feature_names)
        if self.model.n_features_in_ != n_vocab:
            raise RuntimeError(f"Model expects {self.model.n_features_in_} features but the "
                               f"vectorizer produces {n_vocab}. Files do not belong together.")

    @property
    def model_name(self):
        return self.info["best_model_name"]

    def validate(self, text):
        """Return the stripped text, or raise InvalidTweetError with a user-friendly message."""
        if text is None:
            raise InvalidTweetError("Please enter a tweet.")
        if not isinstance(text, str):
            raise InvalidTweetError("The tweet must be text.")
        text = text.strip()
        if not text:
            raise InvalidTweetError("Please enter a tweet.")
        if len(text) > MAX_CHARS:
            raise InvalidTweetError(f"The tweet is too long ({len(text)} characters). "
                                    f"Maximum is {MAX_CHARS}.")
        return text

    def predict(self, text):
        """Classify one tweet. Returns a dict; raises InvalidTweetError for bad input."""
        text = self.validate(text)
        cleaned = clean_text(text)
        if not cleaned:
            raise InvalidTweetError("The tweet has no meaningful words after cleaning "
                                    "(only links, mentions, numbers, emojis or very common words).")
        features = self.vectorizer.transform([cleaned])
        known_terms = sorted(self.feature_names[i] for i in features.indices)
        label = int(self.model.predict(features)[0])
        score = float(self.model.decision_function(features)[0])
        return {
            "label": label,
            "label_name": self.labels[label],
            "is_disaster": label == 1,
            "decision_score": round(score, 4),
            "clean_text": cleaned,
            "known_terms": known_terms,          # words/phrases the model recognised
            "model": self.model_name,
        }


if __name__ == "__main__":
    # Usage: python src/predictor.py "your tweet here"
    p = DisasterPredictor()
    tweet = " ".join(sys.argv[1:]) or input("Tweet: ")
    try:
        print(p.predict(tweet))
    except InvalidTweetError as e:
        print("Invalid input:", e)
