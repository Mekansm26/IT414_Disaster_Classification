"""
PHASE 6 - MODEL SAVING AND LOADING VERIFICATION
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

Nothing is trained, retrained or overwritten here. The script only READS saved files and
checks that they work together exactly like during training, so they are ready for Flask.

What this script checks:
  1. All saved files exist; records their size and SHA-256 fingerprint
  2. best_model.pkl, tfidf_vectorizer.pkl and src/preprocessing.py load successfully
  3. Model and vectorizer are compatible (same number of features, labels 0/1)
  4. Preprocessing still reproduces Phase 2 exactly (all processed tweets)
  5. TF-IDF transform still reproduces the Phase 3 test matrix exactly
  6. The full pipeline (raw tweet -> clean -> TF-IDF -> model) reproduces the Phase 5
     predictions for every test tweet
  7. Predictions really come from the model: manual calculation w.x + b equals the
     model's decision score, and the label is simply the sign of that score
  8. Predictions on real test tweets and on new example tweets
  9. Invalid input is rejected with a clear message
 10. Files were not modified by this script; original dataset unchanged
 11. Writes results/phase6/phase6_verification_report.md

Run from the project root folder:
    python src/phase6_model_verification.py
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "phase6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

checks = []


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Files
# ---------------------------------------------------------------------------
heading("1. SAVED FILES")
files = {
    "Best model (LinearSVC)": MODELS_DIR / "best_model.pkl",
    "TF-IDF vectorizer": MODELS_DIR / "tfidf_vectorizer.pkl",
    "Best model info": MODELS_DIR / "best_model_info.json",
    "Preprocessing module": SRC / "preprocessing.py",
    "Predictor module": SRC / "predictor.py",
    "LinearSVC (Phase 4 copy)": MODELS_DIR / "linear_svc.pkl",
}
before = {}
rows = []
for name, path in files.items():
    exists = path.exists()
    stat = path.stat() if exists else None
    before[path] = (stat.st_mtime_ns, sha256(path)) if exists else None
    rows.append({"file": name, "path": str(path.relative_to(ROOT)), "exists": exists,
                 "size_KB": round(stat.st_size / 1024, 1) if exists else None,
                 "sha256 (first 16)": before[path][1][:16] if exists else None})
file_tbl = pd.DataFrame(rows)
print(file_tbl.to_string(index=False))
check("All required files exist", file_tbl["exists"].all())

# ---------------------------------------------------------------------------
# 2. Load
# ---------------------------------------------------------------------------
heading("2. LOAD SAVED OBJECTS")
import joblib  # noqa: E402
import preprocessing  # noqa: E402
from predictor import DisasterPredictor, InvalidTweetError  # noqa: E402

t0 = time.perf_counter()
model = joblib.load(files["Best model (LinearSVC)"])
vectorizer = joblib.load(files["TF-IDF vectorizer"])
info = json.loads(files["Best model info"].read_text(encoding="utf-8"))
load_time = time.perf_counter() - t0
print(f"Model:      {type(model).__module__}.{type(model).__name__}")
print(f"Vectorizer: {type(vectorizer).__module__}.{type(vectorizer).__name__}")
print(f"Preprocessing module: {preprocessing.__file__}")
print(f"Load time: {load_time:.3f} s")
check("best_model.pkl loads as LinearSVC", type(model).__name__ == "LinearSVC")
check("tfidf_vectorizer.pkl loads as TfidfVectorizer", type(vectorizer).__name__ == "TfidfVectorizer")
check("preprocessing.clean_text is available", callable(preprocessing.clean_text))
check("best_model_info.json names LinearSVC", "LinearSVC" in info["best_model_name"], info["best_model_name"])

# ---------------------------------------------------------------------------
# 3. Compatibility
# ---------------------------------------------------------------------------
heading("3. MODEL / VECTORIZER COMPATIBILITY")
vocab_size = len(vectorizer.vocabulary_)
print(f"Vectorizer vocabulary size: {vocab_size:,}   ngram_range: {vectorizer.ngram_range}")
print(f"Model n_features_in_:       {model.n_features_in_:,}")
print(f"Model coefficient shape:    {model.coef_.shape}")
print(f"Model classes_:             {model.classes_.tolist()}  labels: {info['labels']}")
check("Model expects exactly as many features as the vectorizer produces",
      model.n_features_in_ == vocab_size == model.coef_.shape[1], f"{vocab_size:,}")
check("Model classes are [0, 1]", model.classes_.tolist() == [0, 1])
check("best_model.pkl is identical to Phase 4 linear_svc.pkl",
      np.array_equal(model.coef_, joblib.load(files["LinearSVC (Phase 4 copy)"]).coef_)
      and np.array_equal(model.intercept_, joblib.load(files["LinearSVC (Phase 4 copy)"]).intercept_))

# ---------------------------------------------------------------------------
# 4. Preprocessing reproduces Phase 2
# ---------------------------------------------------------------------------
heading("4. PREPROCESSING REPRODUCES PHASE 2")
processed = pd.read_csv(ROOT / "dataset" / "processed_tweets.csv", encoding="utf-8-sig", keep_default_na=False)
recleaned = processed["text"].apply(preprocessing.clean_text)
mismatch = (recleaned != processed["clean_text"]).sum()
print(f"Re-cleaned {len(processed):,} original tweets; differences from processed_tweets.csv: {mismatch}")
check("clean_text() output identical to Phase 2 for all tweets", mismatch == 0)

# ---------------------------------------------------------------------------
# 5. TF-IDF reproduces Phase 3
# ---------------------------------------------------------------------------
heading("5. TF-IDF TRANSFORM REPRODUCES PHASE 3")
feat = joblib.load(MODELS_DIR / "tfidf_features.joblib")
test_ids = feat["id_test"]
test_raw = processed.set_index("id").loc[test_ids]
X_test_now = vectorizer.transform(test_raw["text"].apply(preprocessing.clean_text))
max_diff = abs(X_test_now - feat["X_test"]).max()
print(f"Transformed {X_test_now.shape[0]:,} test tweets from RAW text -> matrix {X_test_now.shape}")
print(f"Largest difference from the saved Phase 3 test matrix: {max_diff}")
check("TF-IDF matrix identical to Phase 3", X_test_now.shape == feat["X_test"].shape and max_diff < 1e-12)

# ---------------------------------------------------------------------------
# 6. Full pipeline reproduces Phase 5 predictions
# ---------------------------------------------------------------------------
heading("6. FULL PIPELINE REPRODUCES PHASE 5 PREDICTIONS")
predictor = DisasterPredictor()
p5 = pd.read_csv(ROOT / "results" / "phase5" / "test_predictions_linear_svc.csv", encoding="utf-8-sig",
                 keep_default_na=False)
t0 = time.perf_counter()
pipe_out = [predictor.predict(t) for t in test_raw["text"]]
per_tweet_ms = (time.perf_counter() - t0) / len(pipe_out) * 1000
pipe_labels = np.array([o["label"] for o in pipe_out])
pipe_scores = np.array([o["decision_score"] for o in pipe_out])
same_labels = (pipe_labels == p5["predicted"].to_numpy()).sum()
score_diff = np.abs(pipe_scores - p5["decision_score"].to_numpy()).max()
acc_now = (pipe_labels == feat["y_test"]).mean()
print(f"Predicted {len(pipe_out):,} test tweets from raw text with predictor.py "
      f"({per_tweet_ms:.2f} ms per tweet)")
print(f"Labels identical to Phase 5: {same_labels} / {len(pipe_out)}")
print(f"Largest decision-score difference (predictor rounds to 4 dp): {score_diff:.6f}")
print(f"Accuracy recomputed through the full pipeline: {acc_now:.4f} (Phase 4/5: {info['test_metrics']['Accuracy']})")
check("Full pipeline gives identical labels for all test tweets", same_labels == len(pipe_out))
check("Full pipeline decision scores match Phase 5", score_diff <= 0.00005 + 1e-12)
check("Accuracy through the pipeline equals reported accuracy",
      round(acc_now, 4) == info["test_metrics"]["Accuracy"])

# ---------------------------------------------------------------------------
# 7. Predictions come from the trained model
# ---------------------------------------------------------------------------
heading("7. PROOF THAT PREDICTIONS COME FROM THE TRAINED MODEL")
demo = "Wildfire spreads near the highway, residents evacuated as firefighters battle the flames"
cleaned = preprocessing.clean_text(demo)
x = vectorizer.transform([cleaned])
manual = float(x.toarray()[0] @ model.coef_[0] + model.intercept_[0])
model_score = float(model.decision_function(x)[0])
contrib = pd.Series(x.toarray()[0] * model.coef_[0], index=vectorizer.get_feature_names_out())
contrib = contrib[contrib != 0].sort_values(ascending=False)
print(f"Tweet:      {demo}")
print(f"Cleaned:    {cleaned}")
print(f"Non-zero TF-IDF features: {x.nnz}")
print("Contribution of each term (TF-IDF weight x learned coefficient):")
print(contrib.round(4).to_string())
print(f"Intercept (bias):                      {model.intercept_[0]:+.4f}")
print(f"Manual score = sum(contributions) + b: {manual:+.6f}")
print(f"model.decision_function():             {model_score:+.6f}")
print(f"Score > 0 -> Disaster, otherwise Not Disaster -> {'Disaster' if manual > 0 else 'Not Disaster'}; "
      f"model.predict() -> {info['labels'][str(int(model.predict(x)[0]))]}")
check("Manual w.x + b equals the model's decision score", abs(manual - model_score) < 1e-9)
check("Predicted label equals the sign of the score (no hardcoded rules)",
      int(model.predict(x)[0]) == int(manual > 0))
all_labels_from_sign = ((model.decision_function(feat["X_test"]) > 0).astype(int) == model.predict(feat["X_test"])).all()
check("Label = sign of score for all 2,156 test tweets", all_labels_from_sign)

# ---------------------------------------------------------------------------
# 8. Sample predictions
# ---------------------------------------------------------------------------
heading("8A. SAMPLE PREDICTIONS - REAL TEST-SET TWEETS (with true labels)")
rng = np.random.RandomState(42)
pos = np.concatenate([rng.choice(np.flatnonzero(feat["y_test"] == 1), 5, replace=False),
                      rng.choice(np.flatnonzero(feat["y_test"] == 0), 5, replace=False)])
real_rows = []
for i in pos:
    out = pipe_out[i]
    real_rows.append({"tweet": test_raw["text"].iloc[i][:85],
                      "true label": info["labels"][str(int(feat["y_test"][i]))],
                      "prediction": out["label_name"], "score": out["decision_score"],
                      "correct": "yes" if out["label"] == feat["y_test"][i] else "NO"})
real_df = pd.DataFrame(real_rows)
print(real_df.to_string(index=False))
print(f"Correct: {(real_df['correct'] == 'yes').sum()} / {len(real_df)}")

heading("8B. SAMPLE PREDICTIONS - NEW TWEETS WRITTEN FOR THIS TEST (not in the dataset)")
new_tweets = [
    ("expected Disaster", "BREAKING: 6.8 magnitude earthquake strikes off the coast, buildings collapsed and dozens trapped #earthquake"),
    ("expected Disaster", "Flash flood warning in effect until 9 PM. Roads underwater, residents told to evacuate immediately"),
    ("expected Disaster", "Train derailed near the station this morning, several passengers injured and taken to hospital"),
    ("expected Disaster", "Wildfire spreads near the highway, residents evacuated as firefighters battle the flames"),
    ("expected Disaster", "Typhoon makes landfall, thousands displaced and power out across the province"),
    ("expected Not Disaster", "This new album is absolute fire, I can't stop listening"),
    ("expected Not Disaster", "My exam today was a total disaster lol"),
    ("expected Not Disaster", "Going to the beach this weekend with friends, can't wait!"),
    ("expected Not Disaster", "Our team got crushed in the finals, what a massacre on the court"),
    ("expected Not Disaster", "Just finished a great book about the history of volcanoes, highly recommend it"),
]
new_rows = []
for expected, t in new_tweets:
    out = predictor.predict(t)
    new_rows.append({"my expectation": expected.replace("expected ", ""), "tweet": t[:80],
                     "prediction": out["label_name"], "score": out["decision_score"],
                     "agrees": "yes" if out["label_name"] == expected.replace("expected ", "") else "NO"})
new_df = pd.DataFrame(new_rows)
print(new_df.to_string(index=False))
print(f"Agrees with my expectation: {(new_df['agrees'] == 'yes').sum()} / {len(new_df)}")
print("(These are informal sanity checks written by hand, not part of the official evaluation.)")
check("Different inputs produce different scores (model responds to text)", new_df["score"].nunique() > 1)
check("Model produces both labels on new tweets", new_df["prediction"].nunique() == 2)

# ---------------------------------------------------------------------------
# 9. Invalid input
# ---------------------------------------------------------------------------
heading("9. INVALID INPUT HANDLING (predictor.py)")
invalid_cases = [
    ("Empty string", ""),
    ("Only spaces", "     "),
    ("None", None),
    ("Number instead of text", 12345),
    ("Only a link", "https://t.co/abc123"),
    ("Only emojis", "😂😂🔥🔥"),
    ("Only symbols/numbers", "!!! ??? 123 ###"),
    ("Only stopwords", "the and is it was"),
    ("Too long (about 1,500 chars)", "flood " * 250),
]
inv_rows = []
for name, value in invalid_cases:
    try:
        out = predictor.predict(value)
        inv_rows.append({"case": name, "result": f"ACCEPTED -> {out['label_name']}"})
    except InvalidTweetError as e:
        inv_rows.append({"case": name, "result": f"rejected: {e}"})
inv_df = pd.DataFrame(inv_rows)
print(inv_df.to_string(index=False))
check("All invalid inputs are rejected with a message", inv_df["result"].str.startswith("rejected").all())
edge = predictor.predict("  EARTHQUAKE!!! https://t.co/x @user #Earthquake 😱  ")
print(f"\nMessy but valid tweet -> cleaned '{edge['clean_text']}' -> {edge['label_name']} ({edge['decision_score']})")
check("Messy but valid tweet (caps, link, mention, emoji) is accepted", edge["clean_text"] != "")

# ---------------------------------------------------------------------------
# 10. Nothing was modified
# ---------------------------------------------------------------------------
heading("10. FILES UNCHANGED BY THIS SCRIPT")
unchanged = all(before[p] == (p.stat().st_mtime_ns, sha256(p)) for p in before if before[p])
check("Model, vectorizer and modules unchanged (time stamp + SHA-256)", unchanged)
orig = Path.home() / "Downloads" / "tweets.csv" / "tweets.csv"
ds_hash = sha256(ROOT / "dataset" / "tweets.csv")
if orig.exists():
    check("dataset/tweets.csv identical to the original download", ds_hash == sha256(orig))
else:
    print(f"(Original download not found at {orig}; dataset hash: {ds_hash[:16]})")
check("Original dataset still has 11,370 rows",
      len(pd.read_csv(ROOT / "dataset" / "tweets.csv", encoding="utf-8-sig")) == 11370)

# ---------------------------------------------------------------------------
# 11. Report
# ---------------------------------------------------------------------------
n_pass = sum(ok for _, ok, _ in checks)
all_ok = n_pass == len(checks)
manifest = {
    "model": info["best_model_name"],
    "files": {str(p.relative_to(ROOT)).replace("\\", "/"): before[p][1] for p in before if before[p]},
    "vocabulary_size": vocab_size, "ngram_range": list(vectorizer.ngram_range),
    "labels": info["labels"], "verified": all_ok,
}
(OUT_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
real_df.to_csv(OUT_DIR / "sample_predictions_test_tweets.csv", index=False, encoding="utf-8-sig")
new_df.to_csv(OUT_DIR / "sample_predictions_new_tweets.csv", index=False, encoding="utf-8-sig")

report = f"""# Phase 6 Report - Model Saving and Loading Verification

Generated by `src/phase6_model_verification.py`. No model was trained or modified; the script
only loads the saved files and checks them. Result: **{n_pass} / {len(checks)} checks passed.**

## 1. Saved files

{file_tbl.to_markdown(index=False)}

Full SHA-256 fingerprints are stored in `results/phase6/model_manifest.json`.

## 2. Prediction pipeline used by Flask (`src/predictor.py`)

```
raw tweet
  -> validate input (not empty, text, max 1,000 characters)
  -> preprocessing.clean_text()       same code as Phase 2
  -> tfidf_vectorizer.transform()     vectorizer fitted on training data in Phase 3
  -> best_model.decision_function()   LinearSVC trained in Phase 4
  -> label = Disaster if score > 0 else Not Disaster
```

## 3. Compatibility

- Vectorizer vocabulary: {vocab_size:,} features, n-grams {vectorizer.ngram_range}
- Model expects: {model.n_features_in_:,} features, coefficient shape {model.coef_.shape}, classes {model.classes_.tolist()}
- Labels: {info['labels']}

## 4. Reproduction of earlier phases

- Preprocessing: re-cleaned {len(processed):,} tweets, differences from Phase 2 = **{mismatch}**
- TF-IDF: test matrix rebuilt from raw text, largest difference from Phase 3 = **{max_diff}**
- Full pipeline: **{same_labels} / {len(pipe_out)}** test predictions identical to Phase 5;
  accuracy through the pipeline = {acc_now:.4f}; about {per_tweet_ms:.2f} ms per tweet

## 5. Proof that predictions come from the model

Example tweet: *{demo}*
Cleaned: `{cleaned}`

| Term | Contribution (TF-IDF x coefficient) |
|---|---|
""" + "\n".join(f"| {t} | {v:+.4f} |" for t, v in contrib.items()) + f"""
| intercept (bias) | {model.intercept_[0]:+.4f} |
| **total score** | **{manual:+.4f}** |

`model.decision_function()` returned {model_score:+.6f}, identical to the manual calculation.
Score > 0, so the prediction is **{'Disaster' if manual > 0 else 'Not Disaster'}**. The label is always the sign of
this learned score - there are no hardcoded keyword rules.

## 6. Sample predictions - real test tweets

{real_df.to_markdown(index=False)}

## 7. Sample predictions - new tweets written for this check

{new_df.to_markdown(index=False)}

These are informal sanity checks (expectations written by hand), not part of the official
evaluation. Disagreements are reported as they are and show the model's limitations.

## 8. Invalid input handling

{inv_df.to_markdown(index=False)}

## 9. All checks

""" + "\n".join(f"- [{'PASS' if ok else 'FAIL'}] {n}" + (f" ({d})" if d else "") for n, ok, d in checks) + f"""

## 10. Ready for Flask

The Flask app only needs `src/predictor.py` (which imports `src/preprocessing.py`) and three files
in `models/`: `best_model.pkl`, `tfidf_vectorizer.pkl`, `best_model_info.json`.
"""
(OUT_DIR / "phase6_verification_report.md").write_text(report, encoding="utf-8")
heading("SUMMARY")
print(f"{n_pass} / {len(checks)} checks passed")
for f in sorted(OUT_DIR.glob("*")):
    print(f"Saved: {f.relative_to(ROOT)}")
print("\nPhase 6 complete - files are ready for Flask." if all_ok else "\nPhase 6 has FAILED checks.")
