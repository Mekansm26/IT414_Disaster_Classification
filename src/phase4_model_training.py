"""
PHASE 4 - MACHINE LEARNING MODEL DEVELOPMENT
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

What this script does:
  1. Loads the Phase 3 TF-IDF features and train/test split (models/tfidf_features.joblib)
  2. Trains 5 algorithms on exactly the same X_train / y_train:
       Logistic Regression, Multinomial Naive Bayes, Linear SVM (LinearSVC),
       Random Forest, Decision Tree
  3. Predicts X_test and computes accuracy, precision, recall, F1
     (average='binary', positive class = 1 'Disaster'), plus macro/weighted F1
  4. Classification report + confusion matrix for every model
  5. 5-fold stratified cross-validation on the TRAINING set only (stability check,
     and the unigram vs bigram comparison promised in Phase 3) - the test set is
     never used for training or tuning
  6. Comparison table + charts, sample actual vs predicted classifications
  7. Selects the best model by test F1 (Disaster class), considering precision and recall
  8. Saves every model, the best model and its metadata; verifies reproducibility

Run from the project root folder:
    python src/phase4_model_training.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "phase4"
CM_DIR = OUT_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LABEL_NAMES = {0: "Not Disaster", 1: "Disaster"}
sns.set_theme(style="whitegrid")


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# The five algorithms.
# The dataset is imbalanced (82% / 18%), so every model that supports it uses
# class_weight="balanced": mistakes on the rare Disaster class cost more, so the
# model does not simply favour "Not Disaster". This was decided BEFORE seeing any
# test results (it follows from the Phase 1 class distribution).
# MultinomialNB has no class_weight option; it uses the class priors learned from
# the training data.
# ---------------------------------------------------------------------------
MODELS = {
    "Logistic Regression": LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Support Vector Machine (LinearSVC)": LinearSVC(
        C=0.5, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", random_state=RANDOM_STATE),
}
FILE_NAMES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Multinomial Naive Bayes": "multinomial_naive_bayes.pkl",
    "Support Vector Machine (LinearSVC)": "linear_svc.pkl",
    "Random Forest": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
}
SHORT = {
    "Logistic Regression": "LogReg", "Multinomial Naive Bayes": "NaiveBayes",
    "Support Vector Machine (LinearSVC)": "LinearSVC", "Random Forest": "RandomForest",
    "Decision Tree": "DecisionTree",
}

# ---------------------------------------------------------------------------
# 1. Load Phase 3 features
# ---------------------------------------------------------------------------
heading("1. LOAD PHASE 3 FEATURES (same split for every model)")
feat = joblib.load(MODELS_DIR / "tfidf_features.joblib")
X_train, X_test = feat["X_train"], feat["X_test"]
y_train, y_test = feat["y_train"], feat["y_test"]
id_test = feat["id_test"]
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
print(f"X_train: {X_train.shape}   y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}   y_test:  {y_test.shape}")
print(f"TF-IDF ngram_range: {vectorizer.ngram_range}   vocabulary: {len(vectorizer.vocabulary_):,}")
print(f"Test set: {int((y_test == 1).sum())} Disaster, {int((y_test == 0).sum())} Not Disaster")
print("\nMetric averaging: average='binary', pos_label=1 (Disaster).")
print("Precision/recall/F1 describe how well each model finds DISASTER tweets - the class")
print("that matters and the minority class. Macro and weighted F1 are also reported.")

# Baseline: always predict the majority class (shows why accuracy alone misleads)
baseline_acc = accuracy_score(y_test, np.zeros_like(y_test))
print(f"\nBaseline 'always Not Disaster': accuracy {baseline_acc:.4f}, Disaster recall 0.0000, F1 0.0000")

# ---------------------------------------------------------------------------
# 2. Train, predict, evaluate
# ---------------------------------------------------------------------------
heading("2. TRAIN AND EVALUATE ALL FIVE MODELS")
rows, predictions, reports, cms, trained = [], {}, {}, {}, {}
for name, model in MODELS.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)                 # training data ONLY
    train_time = time.perf_counter() - t0
    y_pred = model.predict(X_test)              # actual predictions on unseen test data
    train_acc = accuracy_score(y_train, model.predict(X_train))
    trained[name], predictions[name] = model, y_pred
    cms[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
    reports[name] = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=[LABEL_NAMES[0], LABEL_NAMES[1]], digits=4)
    tn, fp, fn, tp = cms[name].ravel()
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="binary", pos_label=1, zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="binary", pos_label=1, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average="binary", pos_label=1, zero_division=0),
        "Macro F1": f1_score(y_test, y_pred, average="macro"),
        "Weighted F1": f1_score(y_test, y_pred, average="weighted"),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Train accuracy": train_acc,
        "Train time (s)": round(train_time, 2),
    })
    print(f"\n----- {name} -----")
    print(f"Training time: {train_time:.2f} s   |   training accuracy: {train_acc:.4f}")
    print(reports[name])
    print(f"Confusion matrix [rows = actual 0/1, columns = predicted 0/1]:\n{cms[name]}")

results = pd.DataFrame(rows).set_index("Model")

# ---------------------------------------------------------------------------
# 3. Cross-validation on TRAINING data only
# ---------------------------------------------------------------------------
heading("3. 5-FOLD CROSS-VALIDATION ON THE TRAINING SET (test set not used)")
# The vectorizer is refitted inside each fold (Pipeline), so each validation fold is
# truly unseen - no leakage inside the cross-validation either.
train_df = pd.read_csv(ROOT / "dataset" / "splits" / "train.csv",
                       encoding="utf-8-sig", keep_default_na=False)
assert len(train_df) == X_train.shape[0] and (train_df["target"].to_numpy() == y_train).all()
tfidf_params = {k: v for k, v in vectorizer.get_params().items()
                if k in ("min_df", "max_df", "sublinear_tf", "lowercase", "token_pattern")}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for ngram in [(1, 1), (1, 2)]:
    for name, model in MODELS.items():
        pipe = make_pipeline(TfidfVectorizer(**tfidf_params, ngram_range=ngram), clone(model))
        cv = cross_validate(pipe, train_df["clean_text"], train_df["target"], cv=skf,
                            scoring=["f1", "precision", "recall"], n_jobs=1)
        cv_rows.append({"Model": name, "ngram_range": str(ngram),
                        "CV F1 mean": cv["test_f1"].mean(), "CV F1 std": cv["test_f1"].std(),
                        "CV Precision": cv["test_precision"].mean(),
                        "CV Recall": cv["test_recall"].mean()})
        print(f"{str(ngram):7} {name:36} F1 = {cv['test_f1'].mean():.4f} ± {cv['test_f1'].std():.4f}")
cv_df = pd.DataFrame(cv_rows)
cv_pivot = cv_df.pivot(index="Model", columns="ngram_range", values="CV F1 mean")
cv_pivot["bigram gain"] = cv_pivot["(1, 2)"] - cv_pivot["(1, 1)"]
print("\nUnigrams vs unigrams + bigrams (CV F1, training set only):")
print(cv_pivot.round(4).to_string())
cv12 = cv_df[cv_df["ngram_range"] == "(1, 2)"].set_index("Model")
results["CV F1 (train, 5-fold)"] = cv12["CV F1 mean"]
results["CV F1 std"] = cv12["CV F1 std"]

# ---------------------------------------------------------------------------
# 4. Comparison table
# ---------------------------------------------------------------------------
heading("4. MODEL COMPARISON (test set, Disaster = positive class)")
results = results.sort_values("F1-score", ascending=False)
results.insert(0, "Rank (by F1)", range(1, len(results) + 1))
show_cols = ["Rank (by F1)", "Accuracy", "Precision", "Recall", "F1-score",
             "Macro F1", "Weighted F1", "CV F1 (train, 5-fold)", "Train accuracy", "Train time (s)"]
print(results[show_cols].round(4).to_string())
results.round(4).to_csv(OUT_DIR / "model_comparison.csv", encoding="utf-8-sig")
cv_df.round(4).to_csv(OUT_DIR / "cross_validation_ngram_comparison.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 5. Best model selection
# ---------------------------------------------------------------------------
heading("5. BEST MODEL SELECTION")
best_name = results.index[0]
second_name = results.index[1]
best, second = results.loc[best_name], results.loc[second_name]
cv_best_name = results["CV F1 (train, 5-fold)"].idxmax()
print(f"Highest test F1 (Disaster): {best_name}  F1 = {best['F1-score']:.4f}")
print(f"Runner-up:                  {second_name}  F1 = {second['F1-score']:.4f}  "
      f"(difference {best['F1-score'] - second['F1-score']:.4f})")
print(f"Precision {best['Precision']:.4f} | Recall {best['Recall']:.4f} | Accuracy {best['Accuracy']:.4f}")
print(f"Highest CV F1 on the training set: {cv_best_name} "
      f"({results.loc[cv_best_name, 'CV F1 (train, 5-fold)']:.4f})")
print("CV agrees with the test result." if cv_best_name == best_name
      else "NOTE: CV ranks a different model first - see report discussion.")

# ---------------------------------------------------------------------------
# 6. Sample actual vs predicted
# ---------------------------------------------------------------------------
heading("6. SAMPLE ACTUAL vs PREDICTED CLASSIFICATIONS (test set)")
test_df = pd.read_csv(ROOT / "dataset" / "splits" / "test.csv", encoding="utf-8-sig", keep_default_na=False)
assert (test_df["id"].to_numpy() == id_test).all()
raw = pd.read_csv(ROOT / "dataset" / "processed_tweets.csv", encoding="utf-8-sig",
                  keep_default_na=False).set_index("id")["text"]
rng = np.random.RandomState(RANDOM_STATE)
pos = np.concatenate([rng.choice(np.flatnonzero(y_test == 1), 5, replace=False),
                      rng.choice(np.flatnonzero(y_test == 0), 5, replace=False)])
sample = pd.DataFrame({"tweet": raw.loc[id_test[pos]].str.slice(0, 90).values,
                       "actual": [LABEL_NAMES[v] for v in y_test[pos]]})
for name in MODELS:
    sample[SHORT[name]] = [LABEL_NAMES[v] for v in predictions[name][pos]]
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
print(sample.to_string(index=False))
sample.to_csv(OUT_DIR / "sample_predictions.csv", index=False, encoding="utf-8-sig")

all_preds = pd.DataFrame({"id": id_test, "clean_text": test_df["clean_text"], "actual": y_test})
for name in MODELS:
    all_preds[SHORT[name]] = predictions[name]
all_preds.to_csv(OUT_DIR / "test_predictions_all_models.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 7. Charts
# ---------------------------------------------------------------------------
heading("7. SAVING CHARTS")
for name in MODELS:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cms[name], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], yticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]],
                annot_kws={"size": 14})
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"{name}\nF1 = {results.loc[name, 'F1-score']:.4f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(CM_DIR / f"cm_{FILE_NAMES[name].replace('.pkl', '')}.png", dpi=150)
    plt.close(fig)

fig, axes = plt.subplots(1, 5, figsize=(22, 4.6))
for ax, name in zip(axes, results.index):
    sns.heatmap(cms[name], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Not Dis.", "Disaster"], yticklabels=["Not Dis.", "Disaster"],
                annot_kws={"size": 13})
    ax.set_title(f"{name}\nF1 = {results.loc[name, 'F1-score']:.4f}", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices (test set, 2,156 tweets)", fontsize=13)
fig.tight_layout()
fig.savefig(CM_DIR / "all_confusion_matrices.png", dpi=150)
plt.close(fig)

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
plot_df = results[metrics]
ax = plot_df.plot(kind="bar", figsize=(13, 6), rot=0, width=0.8,
                  color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
ax.axhline(baseline_acc, color="grey", ls="--", lw=1,
           label=f"Baseline accuracy, always 'Not Disaster' ({baseline_acc:.3f})")
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_xticklabels([n.replace(" (LinearSVC)", "\n(LinearSVC)").replace("Multinomial ", "Multinomial\n")
                    for n in plot_df.index])
ax.set_title("Model Comparison on the Test Set (Disaster = positive class), sorted by F1")
ax.legend(loc="upper center", ncol=5, frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "model_comparison.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
cv_plot = cv_pivot[["(1, 1)", "(1, 2)"]].loc[results.index]
cv_plot.columns = ["Unigrams (1,1)", "Unigrams + Bigrams (1,2)"]
cv_plot.plot(kind="barh", ax=ax, color=["#BBBBBB", "#4C72B0"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
ax.set_xlim(0, 1)
ax.set_xlabel("Mean 5-fold CV F1 (training set only)")
ax.set_title("Effect of Bigrams on F1 (cross-validation, training set)")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT_DIR / "ngram_cv_comparison.png", dpi=150)
plt.close(fig)
for f in sorted(OUT_DIR.rglob("*.png")):
    print(f"Saved: {f.relative_to(ROOT)}")

# ---------------------------------------------------------------------------
# 8. Save models
# ---------------------------------------------------------------------------
heading("8. SAVE MODELS")
for name, model in trained.items():
    joblib.dump(model, MODELS_DIR / FILE_NAMES[name])
    print(f"Saved: models/{FILE_NAMES[name]}")
joblib.dump(trained[best_name], MODELS_DIR / "best_model.pkl")
best_info = {
    "best_model_name": best_name,
    "best_model_file": "models/best_model.pkl",
    "copy_of": f"models/{FILE_NAMES[best_name]}",
    "algorithm_class": type(trained[best_name]).__name__,
    "hyperparameters": {k: v for k, v in trained[best_name].get_params().items()
                        if isinstance(v, (int, float, str, bool, type(None)))},
    "vectorizer_file": "models/tfidf_vectorizer.pkl",
    "preprocessing_module": "src/preprocessing.py (clean_text)",
    "labels": {"0": LABEL_NAMES[0], "1": LABEL_NAMES[1]},
    "selection_rule": "highest test F1-score for the Disaster class (average='binary', pos_label=1), "
                      "considering precision, recall and training-set CV F1",
    "test_metrics": {m: round(float(best[m]), 4) for m in
                     ["Accuracy", "Precision", "Recall", "F1-score", "Macro F1", "Weighted F1"]},
    "cv_f1_train_5fold": round(float(best["CV F1 (train, 5-fold)"]), 4),
    "random_state": RANDOM_STATE,
}
(MODELS_DIR / "best_model_info.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
print(f"Saved: models/best_model.pkl  ({best_name})")
print("Saved: models/best_model_info.json")

# ---------------------------------------------------------------------------
# 9. Verification
# ---------------------------------------------------------------------------
heading("9. PHASE 4 VERIFICATION")
reload_ok = all((joblib.load(MODELS_DIR / FILE_NAMES[n]).predict(X_test) == predictions[n]).all()
                for n in MODELS)
retrain_ok = all((clone(MODELS[n]).fit(X_train, y_train).predict(X_test) == predictions[n]).all()
                 for n in MODELS)
best_reloaded = joblib.load(MODELS_DIR / "best_model.pkl")
best_ok = (best_reloaded.predict(X_test) == predictions[best_name]).all()
recomputed_f1 = f1_score(y_test, best_reloaded.predict(X_test))
checks = [
    ("Loaded Phase 3 features (same split for every model)", X_train.shape[0] == 8623 and X_test.shape[0] == 2156),
    ("All five models trained and predicted", len(predictions) == 5),
    ("Every model predicts both classes", all(len(set(p)) == 2 for p in predictions.values())),
    ("All saved models reload and give identical predictions", reload_ok),
    ("Retraining with the same seed gives identical predictions (reproducible)", retrain_ok),
    ("best_model.pkl reloads and matches the selected model", best_ok),
    ("Reported best F1 equals F1 recomputed from saved model",
     abs(recomputed_f1 - best["F1-score"]) < 1e-12),
    ("Best model = highest test F1 in the comparison table",
     best["F1-score"] == results["F1-score"].max()),
]
all_ok = True
for name, ok in checks:
    all_ok &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")

# ---------------------------------------------------------------------------
# 10. Report
# ---------------------------------------------------------------------------
fmt = results[show_cols].copy()
for m in ["Accuracy", "Precision", "Recall", "F1-score", "Macro F1", "Weighted F1",
          "CV F1 (train, 5-fold)", "Train accuracy"]:
    fmt[m] = (fmt[m] * 100).map(lambda v: f"{v:.2f}%")
cm_table = results[["TP", "FP", "FN", "TN"]]
report = [
    "# Phase 4 Report - Machine Learning Model Development", "",
    "All numbers were produced by `src/phase4_model_training.py`; nothing was edited by hand.", "",
    "## Setup",
    f"- Features: TF-IDF {vectorizer.ngram_range} from Phase 3, vocabulary {len(vectorizer.vocabulary_):,}",
    f"- Training set: {X_train.shape[0]:,} tweets | Test set: {X_test.shape[0]:,} tweets "
    f"({int((y_test == 1).sum())} Disaster / {int((y_test == 0).sum())} Not Disaster)",
    "- Same split and same features for all five models; random_state = 42",
    "- Metrics: precision, recall and F1 use `average='binary'`, positive class = 1 (Disaster). "
    "Macro and weighted F1 also shown.",
    f"- Baseline (always predict Not Disaster): accuracy {baseline_acc:.2%}, Disaster F1 0.00%", "",
    "## Model configurations", "",
    *[f"- **{n}**: `{m}`" for n, m in MODELS.items()], "",
    "## Comparison table (test set)", "",
    fmt.to_markdown(), "",
    "## Confusion matrix counts (test set)", "",
    cm_table.to_markdown(), "",
    "TP = disaster tweets correctly found, FN = disaster tweets missed, "
    "FP = normal tweets wrongly flagged, TN = normal tweets correctly ignored.", "",
    "## Cross-validation on training set (5-fold): unigrams vs unigrams + bigrams", "",
    cv_pivot.round(4).to_markdown(), "",
    "## Classification reports", "",
    *[line for n in results.index for line in (f"### {n}", "```", reports[n], "```", "")],
    "## Best model",
    f"- **{best_name}**: test F1 {best['F1-score']:.2%}, precision {best['Precision']:.2%}, "
    f"recall {best['Recall']:.2%}, accuracy {best['Accuracy']:.2%}",
    f"- Runner-up: {second_name}, F1 {second['F1-score']:.2%}",
    f"- Highest training-set CV F1: {cv_best_name}", "",
    "## Verification", "",
    *[f"- [{'PASS' if ok else 'FAIL'}] {n}" for n, ok in checks],
]
(OUT_DIR / "phase4_report.md").write_text("\n".join(report), encoding="utf-8")
print("\nSaved: results/phase4/phase4_report.md")
print("\nPhase 4 complete." if all_ok else "\nPhase 4 has FAILED checks.")
