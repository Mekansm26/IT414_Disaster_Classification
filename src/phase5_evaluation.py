"""
PHASE 5 - MODEL EVALUATION AND FINAL BEST MODEL SELECTION
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

Evaluation only - nothing is trained or retrained here.

What this script does:
  1. Loads the saved LinearSVC (models/best_model.pkl), the Phase 3 test features and
     the Phase 4 comparison table
  2. Recomputes accuracy / precision / recall / F1 and verifies they match Phase 4 exactly
  3. Detailed classification report and an annotated confusion matrix (TP/TN/FP/FN)
  4. Error analysis: real false alarms and missed disasters, error rates by keyword and
     for truncated tweets
  5. Which words the model relies on (LinearSVC coefficients)
  6. Decision score distribution and precision-recall curve (for discussion only - the
     decision threshold is NOT changed, because choosing it on the test set would be tuning)
  7. Comparison with the other four saved models, with bootstrap 95% confidence intervals
  8. Writes results/phase5/phase5_evaluation_report.md

Run from the project root folder:
    python src/phase5_evaluation.py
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
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
P4_DIR = ROOT / "results" / "phase4"
OUT_DIR = ROOT / "results" / "phase5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = {0: "Not Disaster", 1: "Disaster"}
RANDOM_STATE = 42
N_BOOTSTRAP = 2000
MODEL_FILES = {
    "Support Vector Machine (LinearSVC)": "linear_svc.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Multinomial Naive Bayes": "multinomial_naive_bayes.pkl",
    "Random Forest": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
}
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def pct(v):
    return f"{v * 100:.2f}%"


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
heading("1. LOAD SAVED MODEL, TEST DATA AND PHASE 4 RESULTS")
info = json.loads((MODELS_DIR / "best_model_info.json").read_text(encoding="utf-8"))
model = joblib.load(MODELS_DIR / "best_model.pkl")
feat = joblib.load(MODELS_DIR / "tfidf_features.joblib")
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
X_test, y_test, id_test = feat["X_test"], feat["y_test"], feat["id_test"]
p4 = pd.read_csv(P4_DIR / "model_comparison.csv", encoding="utf-8-sig", index_col="Model")
processed = pd.read_csv(ROOT / "dataset" / "processed_tweets.csv", encoding="utf-8-sig",
                        keep_default_na=False).set_index("id")
test_df = processed.loc[id_test].reset_index()
print(f"Selected model (best_model_info.json): {info['best_model_name']}  [{type(model).__name__}]")
print(f"Test set: {X_test.shape[0]:,} tweets x {X_test.shape[1]:,} TF-IDF features "
      f"({int((y_test == 1).sum())} Disaster, {int((y_test == 0).sum())} Not Disaster)")
print("No training happens in this phase - the saved model only predicts.")

# ---------------------------------------------------------------------------
# 2. Verify metrics against Phase 4
# ---------------------------------------------------------------------------
heading("2. VERIFY METRICS AGAINST PHASE 4 OUTPUT")
y_pred = model.predict(X_test)
scores = model.decision_function(X_test)
m = metrics(y_test, y_pred)
p4_row = p4.loc[info["best_model_name"]]
verify = pd.DataFrame({
    "Recomputed now": [m[k] for k in m],
    "Phase 4 CSV (4 dp)": [p4_row[k] for k in m],
    "best_model_info.json": [info["test_metrics"][k] for k in m],
}, index=list(m))
verify["Match"] = [abs(round(m[k], 4) - p4_row[k]) < 1e-9 and abs(round(m[k], 4) - info["test_metrics"][k]) < 1e-9
                   for k in m]
print(verify.to_string(float_format=lambda v: f"{v:.6f}"))
lin_svc_same = (joblib.load(MODELS_DIR / "linear_svc.pkl").predict(X_test) == y_pred).all()
print(f"\nbest_model.pkl gives the same predictions as linear_svc.pkl: {lin_svc_same}")

# ---------------------------------------------------------------------------
# 3. Classification report
# ---------------------------------------------------------------------------
heading("3. DETAILED CLASSIFICATION REPORT (LinearSVC)")
report_txt = classification_report(y_test, y_pred, labels=[0, 1],
                                   target_names=[LABEL_NAMES[0], LABEL_NAMES[1]], digits=4)
print(report_txt)
report_dict = classification_report(y_test, y_pred, labels=[0, 1],
                                    target_names=[LABEL_NAMES[0], LABEL_NAMES[1]], output_dict=True)
pd.DataFrame(report_dict).T.round(4).to_csv(OUT_DIR / "classification_report.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 4. Confusion matrix
# ---------------------------------------------------------------------------
heading("4. CONFUSION MATRIX")
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
n_pos, n_neg = tp + fn, tn + fp
print(f"                      Predicted Not Disaster   Predicted Disaster")
print(f"Actual Not Disaster   TN = {tn:<20} FP = {fp}")
print(f"Actual Disaster       FN = {fn:<20} TP = {tp}")
print(f"\nTP {tp}: disaster tweets correctly detected ({tp / n_pos:.2%} of {n_pos} disasters)")
print(f"FN {fn}: disaster tweets MISSED ({fn / n_pos:.2%} of disasters)")
print(f"FP {fp}: normal tweets wrongly flagged - false alarms ({fp / n_neg:.2%} of {n_neg} normal tweets)")
print(f"TN {tn}: normal tweets correctly ignored ({tn / n_neg:.2%} of normal tweets)")
print(f"\nOf {tp + fp} tweets flagged as Disaster, {tp} were real ({tp / (tp + fp):.2%} = precision)")
print(f"Of {tn + fn} tweets passed as Not Disaster, {tn} were correct "
      f"({tn / (tn + fn):.2%} = negative predictive value)")
print(f"Specificity (normal tweets correctly ignored): {tn / n_neg:.2%}")

fig, ax = plt.subplots(figsize=(6.8, 5.6))
annot = np.array([[f"TN\n{tn}\n({tn / n_neg:.1%} of actual\nNot Disaster)",
                   f"FP (false alarm)\n{fp}\n({fp / n_neg:.1%} of actual\nNot Disaster)"],
                  [f"FN (missed)\n{fn}\n({fn / n_pos:.1%} of actual\nDisaster)",
                   f"TP\n{tp}\n({tp / n_pos:.1%} of actual\nDisaster)"]])
sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=annot, fmt="", cmap="Blues", cbar=False,
            vmin=0, vmax=1, ax=ax, annot_kws={"size": 11},
            xticklabels=["Predicted\nNot Disaster", "Predicted\nDisaster"],
            yticklabels=["Actual\nNot Disaster", "Actual\nDisaster"])
ax.set_title(f"LinearSVC Confusion Matrix (test set, {cm.sum():,} tweets)\n"
             f"Colour = share of each actual class", fontsize=11)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix_linear_svc.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Error analysis
# ---------------------------------------------------------------------------
heading("5. ERROR ANALYSIS - FALSE ALARMS AND MISSED DISASTERS")
test_df["actual"] = y_test
test_df["predicted"] = y_pred
test_df["decision_score"] = scores
test_df["outcome"] = np.select(
    [(y_test == 1) & (y_pred == 1), (y_test == 0) & (y_pred == 0),
     (y_test == 0) & (y_pred == 1), (y_test == 1) & (y_pred == 0)], ["TP", "TN", "FP", "FN"],
    default="?")
test_df.to_csv(OUT_DIR / "test_predictions_linear_svc.csv", index=False, encoding="utf-8-sig")

cols = ["keyword", "text", "decision_score"]
fp_top = test_df[test_df["outcome"] == "FP"].sort_values("decision_score", ascending=False).head(8)
fn_top = test_df[test_df["outcome"] == "FN"].sort_values("decision_score").head(8)
print("Most confident FALSE ALARMS (actual Not Disaster, predicted Disaster):")
print(fp_top[cols].round(3).to_string(index=False))
print("\nMost confident MISSED DISASTERS (actual Disaster, predicted Not Disaster):")
print(fn_top[cols].round(3).to_string(index=False))
fp_top[cols].to_csv(OUT_DIR / "false_positive_examples.csv", index=False, encoding="utf-8-sig")
fn_top[cols].to_csv(OUT_DIR / "false_negative_examples.csv", index=False, encoding="utf-8-sig")

kw = test_df.groupby("keyword").agg(
    tweets=("outcome", "size"), FP=("outcome", lambda s: (s == "FP").sum()),
    FN=("outcome", lambda s: (s == "FN").sum()))
kw["errors"] = kw["FP"] + kw["FN"]
kw["error_rate"] = (kw["errors"] / kw["tweets"]).round(3)
kw_top = kw[kw["tweets"] >= 8].sort_values(["errors", "error_rate"], ascending=False).head(10)
print("\nKeywords with the most errors (keywords with >= 8 test tweets):")
print(kw_top.to_string())

truncated = test_df["text"].str.contains("…")
trunc_tbl = pd.DataFrame({
    "tweets": [int(truncated.sum()), int((~truncated).sum())],
    "F1": [f1_score(y_test[truncated], y_pred[truncated]), f1_score(y_test[~truncated], y_pred[~truncated])],
    "Accuracy": [accuracy_score(y_test[truncated], y_pred[truncated]),
                 accuracy_score(y_test[~truncated], y_pred[~truncated])],
}, index=["Truncated by Twitter ('…')", "Complete tweet"])
print("\nPerformance on truncated vs complete tweets:")
print(trunc_tbl.round(4).to_string())

# ---------------------------------------------------------------------------
# 6. What the model learned
# ---------------------------------------------------------------------------
heading("6. MOST INFLUENTIAL TERMS (LinearSVC coefficients)")
vocab = vectorizer.get_feature_names_out()
coef = pd.Series(model.coef_.ravel(), index=vocab)
top_pos, top_neg = coef.sort_values(ascending=False).head(20), coef.sort_values().head(20)
print("Terms pushing toward DISASTER:")
print(top_pos.round(3).to_string())
print("\nTerms pushing toward NOT DISASTER:")
print(top_neg.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
for ax, s, color, title in [(axes[0], top_pos, "#DD5144", "toward Disaster"),
                            (axes[1], top_neg, "#4C72B0", "toward Not Disaster")]:
    ax.barh(s.index[::-1], s.values[::-1], color=color)
    ax.set_title(f"Top 20 terms {title}")
    ax.set_xlabel("LinearSVC coefficient")
fig.tight_layout()
fig.savefig(OUT_DIR / "top_coefficients.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Decision scores and precision-recall trade-off (discussion only)
# ---------------------------------------------------------------------------
heading("7. DECISION SCORES AND PRECISION-RECALL TRADE-OFF (no threshold change)")
ap = average_precision_score(y_test, scores)
prec_c, rec_c, thr_c = precision_recall_curve(y_test, scores)
print(f"Average precision (area under PR curve): {ap:.4f}")
print("Tweets with a decision score > 0 are predicted Disaster (the default threshold, kept as is).")
for t in [-0.5, -0.25, 0.0, 0.25, 0.5]:
    p = (scores > t).astype(int)
    mm = metrics(y_test, p)
    print(f"  threshold {t:+.2f}: precision {mm['Precision']:.4f}  recall {mm['Recall']:.4f}  F1 {mm['F1-score']:.4f}")
print("This only illustrates the trade-off. Picking a new threshold from the TEST set would be")
print("tuning on test data, so the deployed model keeps the default threshold of 0.")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for label, color in [(0, "#4C72B0"), (1, "#DD5144")]:
    sns.histplot(scores[y_test == label], bins=50, ax=axes[0], color=color, alpha=0.55,
                 stat="density", label=f"Actual {LABEL_NAMES[label]}")
axes[0].axvline(0, color="black", ls="--", lw=1, label="Threshold = 0")
axes[0].set_xlabel("LinearSVC decision score")
axes[0].set_title("Decision Score Distribution (test set)")
axes[0].legend()
axes[1].plot(rec_c, prec_c, color="#8172B2")
axes[1].scatter([m["Recall"]], [m["Precision"]], color="black", zorder=3,
                label=f"Default threshold: P={m['Precision']:.3f}, R={m['Recall']:.3f}")
axes[1].axhline(n_pos / len(y_test), color="grey", ls=":", label=f"Random baseline ({n_pos / len(y_test):.3f})")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title(f"Precision-Recall Curve (AP = {ap:.3f})")
axes[1].legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "decision_scores_and_pr_curve.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 8. Comparison with the other four models (+ bootstrap confidence intervals)
# ---------------------------------------------------------------------------
heading("8. COMPARISON WITH THE OTHER FOUR MODELS")
preds = {n: joblib.load(MODELS_DIR / f).predict(X_test) for n, f in MODEL_FILES.items()}
comp = pd.DataFrame({n: metrics(y_test, p) for n, p in preds.items()}).T
for n in comp.index:
    cmn = confusion_matrix(y_test, preds[n], labels=[0, 1]).ravel()
    comp.loc[n, ["TN", "FP", "FN", "TP"]] = cmn
comp[["TN", "FP", "FN", "TP"]] = comp[["TN", "FP", "FN", "TP"]].astype(int)
svc = info["best_model_name"]
comp["F1 vs LinearSVC"] = comp["F1-score"] - comp.loc[svc, "F1-score"]
match_p4 = all(abs(round(comp.loc[n, k], 4) - p4.loc[n, k]) < 1e-9
               for n in comp.index for k in ["Accuracy", "Precision", "Recall", "F1-score"])

# Paired bootstrap: resample the test set with replacement, recompute F1 for every model
rng = np.random.RandomState(RANDOM_STATE)
boot = {n: [] for n in preds}
idx_all = np.arange(len(y_test))
for _ in range(N_BOOTSTRAP):
    idx = rng.choice(idx_all, len(idx_all), replace=True)
    for n, p in preds.items():
        boot[n].append(f1_score(y_test[idx], p[idx], zero_division=0))
boot = {n: np.array(v) for n, v in boot.items()}
comp["F1 95% CI"] = [f"{np.percentile(boot[n], 2.5):.4f} - {np.percentile(boot[n], 97.5):.4f}" for n in comp.index]
diff_ci, svc_better = [], []
for n in comp.index:
    d = boot[svc] - boot[n]
    diff_ci.append("-" if n == svc else f"{np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f}")
    svc_better.append("-" if n == svc else f"{(d > 0).mean():.1%}")
comp["LinearSVC F1 minus model (95% CI)"] = diff_ci
comp["Bootstrap samples where LinearSVC wins"] = svc_better
comp = comp.sort_values("F1-score", ascending=False)
print(comp.to_string(float_format=lambda v: f"{v:.4f}"))
print(f"\nAll four metrics for all five models match Phase 4: {match_p4}")
comp.to_csv(OUT_DIR / "model_comparison_with_ci.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(9, 4.5))
order = list(comp.index)
ax.boxplot([boot[n] for n in order], vert=False, tick_labels=order, showfliers=False)
ax.scatter([comp.loc[n, "F1-score"] for n in order], range(1, len(order) + 1), color="#DD5144",
           zorder=3, label="F1 on the actual test set")
ax.invert_yaxis()
ax.set_xlabel(f"F1-score (Disaster) across {N_BOOTSTRAP:,} bootstrap resamples of the test set")
ax.set_title("How Certain Is the Ranking? Bootstrap F1 Distribution per Model")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT_DIR / "bootstrap_f1_comparison.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 9. Verification
# ---------------------------------------------------------------------------
heading("9. PHASE 5 VERIFICATION")
checks = [
    ("Selected model is LinearSVC", type(model).__name__ == "LinearSVC"),
    ("Recomputed metrics match Phase 4 CSV and best_model_info.json", bool(verify["Match"].all())),
    ("best_model.pkl == linear_svc.pkl predictions", bool(lin_svc_same)),
    ("Confusion matrix totals = test set size", cm.sum() == len(y_test)),
    ("TP/FP/FN/TN match Phase 4", [tp, fp, fn, tn] == [p4_row["TP"], p4_row["FP"], p4_row["FN"], p4_row["TN"]]),
    ("Other four models' metrics match Phase 4", match_p4),
    ("LinearSVC still has the highest F1", comp.index[0] == svc),
    ("Model was not retrained (coefficients identical to linear_svc.pkl)",
     np.array_equal(model.coef_, joblib.load(MODELS_DIR / "linear_svc.pkl").coef_)),
]
all_ok = True
for name, ok in checks:
    all_ok &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")

# ---------------------------------------------------------------------------
# 10. Report
# ---------------------------------------------------------------------------
runner = comp.index[1]
nb_acc, rf_acc = comp.loc["Multinomial Naive Bayes", "Accuracy"], comp.loc["Random Forest", "Accuracy"]
baseline_acc = n_neg / len(y_test)
lr_diff = boot[svc] - boot[runner]
comp_md = comp[["Accuracy", "Precision", "Recall", "F1-score", "TP", "FN", "FP", "TN", "F1 95% CI",
                "LinearSVC F1 minus model (95% CI)", "Bootstrap samples where LinearSVC wins"]].copy()
for k in ["Accuracy", "Precision", "Recall", "F1-score"]:
    comp_md[k] = comp_md[k].map(pct)

report = f"""# Phase 5 Report - Model Evaluation and Final Best Model Selection

Generated by `src/phase5_evaluation.py`. The saved model was only loaded and used for prediction;
nothing was trained or adjusted. Every metric below was recomputed from the saved model and checked
against the Phase 4 output.

**Selected model: {svc}** (`models/best_model.pkl`)
Test set: {len(y_test):,} tweets - {n_pos} Disaster, {n_neg} Not Disaster.
Precision, recall and F1 refer to the Disaster class (`average='binary'`, `pos_label=1`).

## 1. Metric verification

| Metric | Recomputed now | Phase 4 | Match |
|---|---|---|---|
""" + "\n".join(f"| {k} | {m[k]:.6f} | {p4_row[k]:.4f} | {'PASS' if verify.loc[k, 'Match'] else 'FAIL'} |" for k in m) + f"""

## 2. Classification report

```
{report_txt}```

- **Disaster class**: precision {pct(report_dict['Disaster']['precision'])}, recall {pct(report_dict['Disaster']['recall'])}, F1 {pct(report_dict['Disaster']['f1-score'])}
- **Not Disaster class**: precision {pct(report_dict['Not Disaster']['precision'])}, recall {pct(report_dict['Not Disaster']['recall'])}, F1 {pct(report_dict['Not Disaster']['f1-score'])}
- **Macro average** (both classes count equally): F1 {pct(report_dict['macro avg']['f1-score'])}
- **Weighted average** (by class size): F1 {pct(report_dict['weighted avg']['f1-score'])}

The model is much better at recognising normal tweets than disaster tweets, which is expected:
it saw {int((feat['y_train'] == 0).sum()):,} normal and only {int((feat['y_train'] == 1).sum()):,} disaster tweets in training.

## 3. Confusion matrix

![Confusion matrix](confusion_matrix_linear_svc.png)

|  | Predicted Not Disaster | Predicted Disaster |
|---|---|---|
| **Actual Not Disaster** | TN = {tn} | FP = {fp} |
| **Actual Disaster** | FN = {fn} | TP = {tp} |

- **True Positive (TP = {tp})**: a real disaster tweet correctly classified as Disaster. The model
  detected {tp} of {n_pos} disaster tweets ({tp / n_pos:.2%} = recall).
- **True Negative (TN = {tn})**: a normal tweet correctly classified as Not Disaster
  ({tn / n_neg:.2%} of normal tweets = specificity).
- **False Positive (FP = {fp})**: a normal tweet wrongly flagged as Disaster - a *false alarm*.
  {fp / n_neg:.2%} of normal tweets were flagged.
- **False Negative (FN = {fn})**: a real disaster tweet the model *missed*. {fn / n_pos:.2%} of disasters were missed.

From these counts: precision = TP / (TP + FP) = {tp} / {tp + fp} = {tp / (tp + fp):.4f};
recall = TP / (TP + FN) = {tp} / {tp + fn} = {tp / (tp + fn):.4f};
accuracy = (TP + TN) / total = {tp + tn} / {len(y_test)} = {(tp + tn) / len(y_test):.4f}.

## 4. Ability to detect disaster-related tweets

- The model finds about **{tp / n_pos:.0%}** of disaster tweets (recall {pct(m['Recall'])}).
- When it raises an alert, it is right about **{tp / (tp + fp):.0%}** of the time (precision {pct(m['Precision'])}).
- When it says "Not Disaster", it is right **{tn / (tn + fn):.2%}** of the time, so a "Not Disaster"
  answer is quite reliable.
- Average precision (area under the precision-recall curve) is **{ap:.4f}**, compared with
  {n_pos / len(y_test):.4f} for random guessing.

![Decision scores and PR curve](decision_scores_and_pr_curve.png)

**Terms the model relies on** (largest LinearSVC coefficients):
- Toward Disaster: {', '.join(top_pos.index[:12])}
- Toward Not Disaster: {', '.join(top_neg.index[:12])}

![Top coefficients](top_coefficients.png)

## 5. False alarms and missed disasters

### Most confident false alarms (actual Not Disaster, predicted Disaster)
""" + "\n".join(f"- `{r.keyword}` (score {r.decision_score:+.3f}): {r.text}" for r in fp_top.itertuples()) + f"""

### Most confident missed disasters (actual Disaster, predicted Not Disaster)
""" + "\n".join(f"- `{r.keyword}` (score {r.decision_score:+.3f}): {r.text}" for r in fn_top.itertuples()) + f"""

### Keywords with the most errors (>= 8 test tweets)

{kw_top.to_markdown()}

### Truncated tweets

{trunc_tbl.round(4).to_markdown()}

**Interpretation (based on the examples above).**
- **Questionable or ambiguous labels.** Several of the most confident "false alarms" describe
  storms, floods, volcanoes and earthquakes but are labelled Not Disaster in the dataset (for example
  the Storm Brendan and flood-water tweets). Several "missed disasters" are labelled Disaster
  although they read as fiction, sarcasm or opinion (for example the post-apocalyptic story and
  "Sweden is a war zone"). Part of the error therefore comes from label noise and subjective
  labelling in the dataset, not only from the model. These labels were **not** changed: the
  evaluation uses the dataset exactly as published.
- **Same words, different meaning.** Keywords such as "volcano", "violent storm" and
  "suicide bomber" appear in both classes, so they produce errors in both directions
  (see the keyword table). TF-IDF + LinearSVC sees *which words* appear, not *how they are used*.
- **Near-identical tweets.** A few tweets appear twice in the test set with slightly different
  truncation (e.g. the Puerto Rico and Storm Brendan tweets), so one mistake is counted twice.
- **Truncation matters only a little**: F1 is {trunc_tbl.loc["Truncated by Twitter ('…')", 'F1']:.4f}
  on truncated tweets vs {trunc_tbl.loc['Complete tweet', 'F1']:.4f} on complete tweets.

## 6. Comparison with the other four algorithms

{comp_md.to_markdown()}

The 95% confidence intervals come from {N_BOOTSTRAP:,} paired bootstrap resamples of the test set.

- LinearSVC has the highest F1. Its lead over **{runner}** is small
  ({comp.loc[svc, 'F1-score'] - comp.loc[runner, 'F1-score']:+.4f}) and the confidence interval of the
  difference includes zero ({diff_ci[list(comp.index).index(runner)]}); LinearSVC wins in
  {(lr_diff > 0).mean():.1%} of resamples. So LinearSVC and Logistic Regression perform
  **similarly**; LinearSVC is chosen because it is highest on the test F1 **and** on the
  training-set cross-validation F1 (Phase 4), with the lowest CV variance.
- Against **Random Forest** and **Decision Tree** the advantage is clear: the whole confidence
  interval of the difference is above zero and LinearSVC wins in 100% of resamples.
- Against **Multinomial Naive Bayes** LinearSVC wins in
  {(boot[svc] - boot['Multinomial Naive Bayes'] > 0).mean():.1%} of resamples, but the interval
  ({diff_ci[list(comp.index).index('Multinomial Naive Bayes')]}) still touches zero, so the advantage
  is likely but not certain. The bigger practical difference is recall: Naive Bayes misses
  {comp.loc['Multinomial Naive Bayes', 'FN']} disasters vs {fn} for LinearSVC.

![Bootstrap comparison](bootstrap_f1_comparison.png)

## 7. Why F1-score instead of accuracy

The test set is {n_neg / len(y_test):.2%} Not Disaster. A useless model that always answers
"Not Disaster" scores **{baseline_acc:.2%} accuracy** but finds **zero** disasters (F1 = 0).
Naive Bayes ({pct(nb_acc)}) and Random Forest ({pct(rf_acc)}) have higher accuracy than LinearSVC
({pct(m['Accuracy'])}) but miss {comp.loc['Multinomial Naive Bayes', 'FN']} and
{comp.loc['Random Forest', 'FN']} disasters respectively, versus {fn} for LinearSVC.
Accuracy rewards predicting the majority class; F1 combines precision and recall of the
**Disaster** class, so it is only high when the model both finds disasters and avoids false alarms.

## 8. Limitations

1. **Moderate F1 ({pct(m['F1-score'])})**: the dataset is intentionally hard - the same keywords
   occur in both classes, often figuratively.
2. **Bag-of-words**: TF-IDF ignores word order and context beyond two-word phrases.
3. **Class imbalance**: only {int((feat['y_train'] == 1).sum()):,} disaster tweets for training.
4. **Truncated tweets**: {int(truncated.sum())} of {len(y_test)} test tweets are cut off by Twitter.
5. **Single test split**: results come from one 80/20 split (CV in Phase 4 supports them).
6. **No probability output**: LinearSVC gives a decision score, not a calibrated probability.
7. **Time-specific vocabulary**: some strong terms are tied to news events in the collection
   period (e.g. "ukrainian", "nasa", "apartment" are among the top Disaster coefficients), so the
   model may generalise less well to future events. English only.
8. **Label noise**: some labels in the dataset are debatable (see Section 5), which caps the
   achievable score.
9. **Threshold**: on the test set a higher threshold (+0.25) would give a higher F1, but choosing
   it there would be tuning on test data, so the default threshold (0) is kept.

## 9. Possible improvements

1. Tune hyperparameters (C, n-grams, min_df) with cross-validation on the training set only.
2. Choose the decision threshold with cross-validation on training data (not the test set).
3. Add character n-grams to handle typos and hashtags.
4. Use word embeddings or a transformer model (e.g. BERT) that understands context.
5. Collect more labelled disaster tweets to reduce imbalance.
6. Wrap LinearSVC in `CalibratedClassifierCV` to output probabilities.

## 10. Final decision

**{svc}** is confirmed as the final model: highest F1 on the test set ({pct(m['F1-score'])}),
highest cross-validated F1 on the training set, the most stable cross-validation, and fast
predictions for the web application. No issue was found that would justify changing the selection.

## Verification

""" + "\n".join(f"- [{'PASS' if ok else 'FAIL'}] {n}" for n, ok in checks) + "\n"
(OUT_DIR / "phase5_evaluation_report.md").write_text(report, encoding="utf-8")
for f in sorted(OUT_DIR.glob("*")):
    print(f"Saved: {f.relative_to(ROOT)}")
print("\nPhase 5 complete." if all_ok else "\nPhase 5 has FAILED checks.")
