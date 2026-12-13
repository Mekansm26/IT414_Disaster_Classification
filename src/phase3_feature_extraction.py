"""
PHASE 3 - TF-IDF FEATURE EXTRACTION AND TRAIN/TEST SPLIT
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

What this script does:
  1. Loads dataset/processed_tweets.csv (output of Phase 2)
  2. X = clean_text (input feature), y = target (label)
  3. Splits 80% train / 20% test, stratified, random_state = 42
  4. Compares TF-IDF settings: unigrams (1,1) vs unigrams + bigrams (1,2)
     (vocabulary size, matrix size, sparsity, example bigrams).
     NO models are trained here - model training is Phase 4.
  5. Fits the final TfidfVectorizer on the TRAINING text only (fit_transform)
     and transforms the TEST text with transform() only
  6. Displays vocabulary size, matrix dimensions and class distributions
  7. Saves the split, the fitted vectorizer and the feature matrices
  8. Demonstrates why this prevents data leakage
  9. Verifies every Phase 3 requirement and writes a report

Run from the project root folder:
    python src/phase3_feature_extraction.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = ROOT / "dataset" / "processed_tweets.csv"
SPLIT_DIR = ROOT / "dataset" / "splits"
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "phase3"
for d in (SPLIT_DIR, MODELS_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings (all in one place so they are easy to explain and change)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42      # fixed seed -> the same split every time the script runs
TEST_SIZE = 0.20       # 80% training, 20% testing
LABEL_NAMES = {0: "Not Disaster", 1: "Disaster"}

# Final TF-IDF configuration (justified in the printed output and report)
TFIDF_PARAMS = dict(
    ngram_range=(1, 2),   # single words AND two-word phrases ("forest fire", "not safe")
    min_df=2,             # ignore terms seen in fewer than 2 training tweets (typos, one-off names)
    max_df=0.95,          # ignore terms in more than 95% of tweets (carry no information)
    sublinear_tf=True,    # use 1 + log(tf) so a word repeated 3x does not count 3x as much
    lowercase=False,      # text is already lowercased in Phase 2
    token_pattern=r"(?u)\b\w\w+\b",
)

sns.set_theme(style="whitegrid")
report = []  # lines collected for results/phase3/phase3_report.md


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def class_table(series):
    counts = series.value_counts().sort_index()
    return pd.DataFrame({
        "label": [LABEL_NAMES[i] for i in counts.index],
        "count": counts.values,
        "percent": (counts.values / counts.sum() * 100).round(2),
    }, index=counts.index)


def sparsity(matrix):
    return 100 * (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1]))


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
heading("1. LOAD PROCESSED DATASET")
df = pd.read_csv(PROCESSED_PATH, encoding="utf-8-sig", keep_default_na=False)
df["target"] = df["target"].astype(int)
print(f"Rows: {len(df):,}   Columns: {list(df.columns)}")
X = df["clean_text"]          # input feature
y = df["target"]              # label
print("Input feature X = 'clean_text'   |   Target y = 'target' (0 = Not Disaster, 1 = Disaster)")

# ---------------------------------------------------------------------------
# 2. Stratified train/test split
# ---------------------------------------------------------------------------
heading("2. STRATIFIED TRAIN/TEST SPLIT (80/20, random_state=42)")
X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, df["id"],
    test_size=TEST_SIZE,
    stratify=y,                 # keep the same Disaster/Not Disaster ratio in both sets
    random_state=RANDOM_STATE,
)
print(f"Training set: {len(X_train):,} tweets ({len(X_train) / len(df):.0%})")
print(f"Testing set:  {len(X_test):,} tweets ({len(X_test) / len(df):.0%})")
dist_all, dist_train, dist_test = class_table(y), class_table(y_train), class_table(y_test)
dist_compare = pd.DataFrame({
    "label": dist_all["label"],
    "full_count": dist_all["count"], "full_%": dist_all["percent"],
    "train_count": dist_train["count"], "train_%": dist_train["percent"],
    "test_count": dist_test["count"], "test_%": dist_test["percent"],
})
print("\nClass distribution (stratification check):")
print(dist_compare.to_string())

# ---------------------------------------------------------------------------
# 3. N-gram experiment (feature-level comparison only, no models)
# ---------------------------------------------------------------------------
heading("3. N-GRAM EXPERIMENT: UNIGRAMS vs UNIGRAMS + BIGRAMS")
print("Both vectorizers are fitted on the TRAINING set only.\n")
experiments = []
for name, ngram in [("Unigrams (1,1)", (1, 1)), ("Unigrams + Bigrams (1,2)", (1, 2))]:
    params = {**TFIDF_PARAMS, "ngram_range": ngram}
    vec = TfidfVectorizer(**params)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)
    vocab = vec.get_feature_names_out()
    n_bigrams = int(sum(" " in t for t in vocab))
    experiments.append({
        "setting": name,
        "vocabulary_size": len(vocab),
        "unigram_features": len(vocab) - n_bigrams,
        "bigram_features": n_bigrams,
        "train_matrix": f"{Xtr.shape[0]} x {Xtr.shape[1]}",
        "test_matrix": f"{Xte.shape[0]} x {Xte.shape[1]}",
        "avg_nonzero_per_tweet": round(Xtr.nnz / Xtr.shape[0], 2),
        "sparsity_%": round(sparsity(Xtr), 3),
    })
exp_df = pd.DataFrame(experiments).set_index("setting")
print(exp_df.T.to_string())
exp_df.to_csv(OUT_DIR / "ngram_experiment.csv", encoding="utf-8-sig")

candidate_bigrams = ["forest fire", "bush fire", "set ablaze", "burn down", "blow up",
                     "suicide bomb", "not safe", "body bag", "severe thunderstorm", "train derail"]
bigram_vocab = set(TfidfVectorizer(**TFIDF_PARAMS).fit(X_train).get_feature_names_out())
found = [b for b in candidate_bigrams if b in bigram_vocab]
print("\nDecision: use (1,2). Bigrams capture meaning that single words miss.")
print(f"Examples found in the training vocabulary: {found}")
print("Their effect on actual model scores will be measured in Phase 4")
print("using the same training/testing split.")

# ---------------------------------------------------------------------------
# 4. Final TF-IDF: fit on TRAIN only, transform TEST only
# ---------------------------------------------------------------------------
heading("4. FINAL TF-IDF VECTORIZER (fit on training data ONLY)")
print("Parameters:")
for k, v in TFIDF_PARAMS.items():
    print(f"  {k:13} = {v!r}")
vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
X_train_tfidf = vectorizer.fit_transform(X_train)   # learn vocabulary + IDF from TRAINING text
X_test_tfidf = vectorizer.transform(X_test)          # only APPLY what was learned to TEST text
vocab = vectorizer.get_feature_names_out()
print(f"\nVocabulary size (learned from training set): {len(vocab):,}")
print(f"  unigrams: {sum(' ' not in t for t in vocab):,}   bigrams: {sum(' ' in t for t in vocab):,}")
print(f"X_train_tfidf shape: {X_train_tfidf.shape}  (tweets x features)")
print(f"X_test_tfidf  shape: {X_test_tfidf.shape}")
print(f"Sparsity of training matrix: {sparsity(X_train_tfidf):.3f}% of values are zero")

bigram_df = pd.Series(np.asarray((X_train_tfidf > 0).sum(axis=0)).ravel(), index=vocab)
top_bigrams = bigram_df[[" " in t for t in vocab]].sort_values(ascending=False).head(15)
print("\nMost frequent bigrams in the training vocabulary (number of tweets):")
print(top_bigrams.to_string())

# Example: what one tweet looks like as numbers
heading("5. EXAMPLE: ONE TRAINING TWEET AS A TF-IDF VECTOR")
ex_pos = int(np.flatnonzero(y_train.values == 1)[0])
row = X_train_tfidf[ex_pos]
weights = pd.Series(row.data, index=vocab[row.indices]).sort_values(ascending=False)
print(f"Tweet (clean_text): {X_train.iloc[ex_pos]}")
print(f"Label: {y_train.iloc[ex_pos]} ({LABEL_NAMES[y_train.iloc[ex_pos]]})")
print(f"Non-zero features: {row.nnz} out of {len(vocab):,}")
print(weights.round(4).to_string())
print("Higher weight = term is important in THIS tweet but rare across the training tweets.")

# Highest average TF-IDF terms per class (descriptive only, training set)
heading("6. TERMS WITH THE HIGHEST AVERAGE TF-IDF PER CLASS (training set)")
mean_tfidf = {}
for label in [1, 0]:
    mask = (y_train.values == label)
    mean_tfidf[label] = pd.Series(np.asarray(X_train_tfidf[mask].mean(axis=0)).ravel(),
                                  index=vocab).sort_values(ascending=False).head(15)
    print(f"\n{LABEL_NAMES[label]}:")
    print(mean_tfidf[label].round(4).to_string())

# ---------------------------------------------------------------------------
# 7. Data leakage demonstration
# ---------------------------------------------------------------------------
heading("7. DATA LEAKAGE CHECK")
train_vocab = set(vocab)
leaky = TfidfVectorizer(**TFIDF_PARAMS).fit(X)        # WRONG way - only for comparison
leaky_vocab = set(leaky.get_feature_names_out())
only_in_leaky = leaky_vocab - train_vocab
test_terms = set(TfidfVectorizer(**{**TFIDF_PARAMS, "min_df": 1}).fit(X_test).get_feature_names_out())
unseen_test_terms = test_terms - train_vocab
common = sorted(train_vocab & leaky_vocab)
idf_correct = pd.Series(vectorizer.idf_, index=vocab)[common]
idf_leaky = pd.Series(leaky.idf_, index=leaky.get_feature_names_out())[common]
idf_changed = int((~np.isclose(idf_correct.values, idf_leaky.values)).sum())
print(f"Vocabulary if fitted on ALL data (wrong):     {len(leaky_vocab):,} terms")
print(f"Vocabulary fitted on TRAINING data (correct): {len(train_vocab):,} terms")
print(f"Terms the wrong method would have learned from the test set: {len(only_in_leaky):,}")
print(f"IDF values that would change if test data leaked in: {idf_changed:,} of {len(common):,}")
print(f"Test-set terms NOT in the training vocabulary (ignored by transform()): {len(unseen_test_terms):,}")
print("  examples:", sorted(unseen_test_terms)[:10])
print("\nOur pipeline used fit_transform() on X_train and transform() on X_test,")
print("so the test set had NO influence on the vocabulary or the IDF weights.")

# ---------------------------------------------------------------------------
# 8. Save artifacts
# ---------------------------------------------------------------------------
heading("8. SAVE ARTIFACTS")
train_df = pd.DataFrame({"id": id_train, "clean_text": X_train, "target": y_train})
test_df = pd.DataFrame({"id": id_test, "clean_text": X_test, "target": y_test})
train_df.to_csv(SPLIT_DIR / "train.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(SPLIT_DIR / "test.csv", index=False, encoding="utf-8-sig")
joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
joblib.dump({
    "X_train": X_train_tfidf, "X_test": X_test_tfidf,
    "y_train": y_train.to_numpy(), "y_test": y_test.to_numpy(),
    "id_train": id_train.to_numpy(), "id_test": id_test.to_numpy(),
}, MODELS_DIR / "tfidf_features.joblib")
split_info = {
    "source_file": "dataset/processed_tweets.csv",
    "input_feature": "clean_text", "target": "target",
    "total_records": int(len(df)),
    "train_records": int(len(X_train)), "test_records": int(len(X_test)),
    "test_size": TEST_SIZE, "stratified": True, "random_state": RANDOM_STATE,
    "class_distribution": {
        "train": {LABEL_NAMES[k]: int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test": {LABEL_NAMES[k]: int(v) for k, v in y_test.value_counts().sort_index().items()},
    },
    "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()},
    "vocabulary_size": int(len(vocab)),
    "X_train_shape": list(X_train_tfidf.shape), "X_test_shape": list(X_test_tfidf.shape),
}
(OUT_DIR / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

# Charts
fig, ax = plt.subplots(figsize=(7, 4.5))
plot_df = pd.DataFrame({"Training": dist_train["percent"], "Testing": dist_test["percent"]})
plot_df.index = dist_train["label"]
plot_df.plot(kind="bar", ax=ax, color=["#55A868", "#C44E52"], rot=0)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f%%")
ax.set_ylabel("Percent of set")
ax.set_ylim(0, 100)
ax.set_title(f"Class Distribution: Training ({len(X_train):,}) vs Testing ({len(X_test):,})")
fig.tight_layout()
fig.savefig(OUT_DIR / "train_test_distribution.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, label, color in zip(axes, [1, 0], ["#DD5144", "#4C72B0"]):
    s = mean_tfidf[label]
    ax.barh(s.index[::-1], s.values[::-1], color=color)
    ax.set_title(f"Highest mean TF-IDF terms - {LABEL_NAMES[label]}")
    ax.set_xlabel("Mean TF-IDF weight (training set)")
fig.tight_layout()
fig.savefig(OUT_DIR / "top_tfidf_terms.png", dpi=150)
plt.close(fig)

for f in [SPLIT_DIR / "train.csv", SPLIT_DIR / "test.csv", MODELS_DIR / "tfidf_vectorizer.pkl",
          MODELS_DIR / "tfidf_features.joblib", *sorted(OUT_DIR.glob("*"))]:
    print(f"Saved: {f.relative_to(ROOT)}")

# ---------------------------------------------------------------------------
# 9. Verification
# ---------------------------------------------------------------------------
heading("9. PHASE 3 REQUIREMENT VERIFICATION")
re_split = train_test_split(X, y, df["id"], test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
loaded_vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
loaded_feat = joblib.load(MODELS_DIR / "tfidf_features.joblib")
checks = [
    ("1. Loaded dataset/processed_tweets.csv", len(df) > 0),
    ("2. X = clean_text, y = target", X.name == "clean_text" and y.name == "target"),
    ("3. 80/20 split", abs(len(X_test) / len(df) - 0.20) < 0.001),
    ("4. Stratified: class % differs by < 0.5 points",
     (dist_compare["train_%"] - dist_compare["test_%"]).abs().max() < 0.5),
    ("5. Reproducible: same seed gives identical split",
     list(re_split[4]) == list(id_train) and list(re_split[5]) == list(id_test)),
    ("6. No tweet appears in both sets (by id)", len(set(id_train) & set(id_test)) == 0),
    ("6b. No tweet appears in both sets (by text)", len(set(X_train) & set(X_test)) == 0),
    ("7. TfidfVectorizer with unigrams + bigrams", vectorizer.ngram_range == (1, 2)),
    ("8. Vectorizer fitted on training data only",
     len(vectorizer.idf_) == len(vocab) and vocab.tolist() ==
     TfidfVectorizer(**TFIDF_PARAMS).fit(X_train).get_feature_names_out().tolist()),
    ("9. Test matrix has the same columns as training", X_test_tfidf.shape[1] == X_train_tfidf.shape[1]),
    ("10. Rows match: X_train / y_train / X_test / y_test",
     X_train_tfidf.shape[0] == len(y_train) and X_test_tfidf.shape[0] == len(y_test)),
    ("11. Saved vectorizer reloads and gives identical output",
     (abs(loaded_vec.transform(X_test) - X_test_tfidf)).max() < 1e-12),
    ("11b. Saved feature matrices reload with correct shapes",
     loaded_feat["X_train"].shape == X_train_tfidf.shape and loaded_feat["X_test"].shape == X_test_tfidf.shape),
]
all_ok = True
for name, ok in checks:
    all_ok &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")

# ---------------------------------------------------------------------------
# 10. Written report
# ---------------------------------------------------------------------------
report = [
    "# Phase 3 Report - TF-IDF Feature Extraction and Train/Test Split", "",
    "All values below were produced by `src/phase3_feature_extraction.py`.", "",
    "## Input and target",
    f"- Dataset: `dataset/processed_tweets.csv` ({len(df):,} tweets)",
    "- X (input feature): `clean_text`  |  y (label): `target` (0 = Not Disaster, 1 = Disaster)", "",
    "## Train/test split",
    f"- 80% training ({len(X_train):,}) / 20% testing ({len(X_test):,}), stratified, random_state = {RANDOM_STATE}", "",
    dist_compare.to_markdown(), "",
    "## N-gram experiment (training set, feature level only)", "",
    exp_df.to_markdown(), "",
    "Chosen: `ngram_range=(1, 2)`. Model-level effect is measured in Phase 4.", "",
    "## Final TF-IDF configuration", "",
    *[f"- `{k}` = `{v!r}`" for k, v in TFIDF_PARAMS.items()], "",
    f"- Vocabulary size: {len(vocab):,}",
    f"- X_train_tfidf: {X_train_tfidf.shape}  |  X_test_tfidf: {X_test_tfidf.shape}",
    f"- Training matrix sparsity: {sparsity(X_train_tfidf):.3f}%", "",
    "## Data leakage check",
    f"- Vocabulary if (wrongly) fitted on all data: {len(leaky_vocab):,}; fitted on training only: {len(train_vocab):,}",
    f"- Terms that would have leaked from the test set: {len(only_in_leaky):,}",
    f"- IDF values that would change: {idf_changed:,} of {len(common):,}",
    f"- Test-set terms not in the training vocabulary (ignored by transform()): {len(unseen_test_terms):,}", "",
    "## Verification", "",
    *[f"- [{'PASS' if ok else 'FAIL'}] {name}" for name, ok in checks],
]
(OUT_DIR / "phase3_report.md").write_text("\n".join(report), encoding="utf-8")
print(f"\nSaved: {(OUT_DIR / 'phase3_report.md').relative_to(ROOT)}")
print("\nPhase 3 complete." if all_ok else "\nPhase 3 has FAILED checks - fix before Phase 4.")
