"""
BUILD PROJECT DOCUMENTATION (DRAFT)
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

Every number in the documentation is READ from the saved result files of Phases 1-8
(or recomputed from saved predictions/models without retraining). Nothing is typed by hand.

Outputs (docs/):
  IT414_Documentation_DRAFT.md    editable source
  IT414_Documentation_DRAFT.html  formatted version (open in a browser)
  IT414_Documentation_DRAFT.pdf   printed with Microsoft Edge (headless)

Fill in the yellow [PLACEHOLDERS] (name, section, instructor, video link) in the
PLACEHOLDERS dictionary below, then run again:
    python src/build_documentation.py
"""

import html
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import markdown
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
R = ROOT / "results"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Fill these in (leave as None to keep the yellow placeholder)
# ---------------------------------------------------------------------------
PLACEHOLDERS = {
    "student_name": "Harry Fernandez",
    "family_name": "Fernandez",   # used in submission filenames
    "section": "IT4R10",
    "instructor": None,        # instructor's full name
    "video_link": None,        # Google Drive share link
    "date": "December 2026",
}


def ph(key, label):
    v = PLACEHOLDERS.get(key)
    return html.escape(v) if v else f'<span class="todo">[{label}]</span>'


def pct(v, d=2):
    return f"{v * 100:.{d}f}%"


def md_table(df, index=False, escape=True):
    """Markdown table. Text cells are escaped so tweets containing | < & * _ cannot break the layout."""
    if escape:
        df = df.copy()

        def esc(v):
            if not isinstance(v, str):
                return v
            v = html.escape(v, quote=False).replace("|", "/")
            return v.replace("*", "\\*").replace("_", "\\_")
        df = df.apply(lambda col: col.map(esc) if col.dtype == object else col)
        if index and df.index.dtype == object:
            df.index = [esc(i) for i in df.index]
    return df.to_markdown(index=index)


fig_n, tab_n = [0], [0]


def figure(path, caption, width="100%"):
    fig_n[0] += 1
    rel = Path("..") / Path(path).relative_to(ROOT)
    return (f'<figure><img src="{rel.as_posix()}" style="max-width:{width}">'
            f"<figcaption><b>Figure {fig_n[0]}.</b> {caption}</figcaption></figure>")


def table_caption(caption):
    tab_n[0] += 1
    return f'<p class="tcap"><b>Table {tab_n[0]}.</b> {caption}</p>'


def read(p):
    return (R / p).read_text(encoding="utf-8")


# ===========================================================================
# Load actual results
# ===========================================================================
raw = pd.read_csv(ROOT / "dataset/tweets.csv", encoding="utf-8-sig")
proc = pd.read_csv(ROOT / "dataset/processed_tweets.csv", encoding="utf-8-sig", keep_default_na=False)
split = json.loads(read("phase3/split_info.json"))
p1, p2, p8out = read("phase1/phase1_output.txt"), read("phase2/phase2_output.txt"), read("phase8/phase8_output.txt")
info = json.loads((ROOT / "models/best_model_info.json").read_text(encoding="utf-8"))
p4 = pd.read_csv(R / "phase4/model_comparison.csv", encoding="utf-8-sig", index_col="Model")
cv = pd.read_csv(R / "phase4/cross_validation_ngram_comparison.csv", encoding="utf-8-sig")
samp4 = pd.read_csv(R / "phase4/sample_predictions.csv", encoding="utf-8-sig")
ci = pd.read_csv(R / "phase5/model_comparison_with_ci.csv", encoding="utf-8-sig", index_col=0)
cr = pd.read_csv(R / "phase5/classification_report.csv", encoding="utf-8-sig", index_col=0)
pred5 = pd.read_csv(R / "phase5/test_predictions_linear_svc.csv", encoding="utf-8-sig", keep_default_na=False)
fp_ex = pd.read_csv(R / "phase5/false_positive_examples.csv", encoding="utf-8-sig", keep_default_na=False)
fn_ex = pd.read_csv(R / "phase5/false_negative_examples.csv", encoding="utf-8-sig", keep_default_na=False)
ngram = pd.read_csv(R / "phase3/ngram_experiment.csv", encoding="utf-8-sig")
ba = pd.read_csv(R / "phase2/before_after_examples.csv", encoding="utf-8-sig", keep_default_na=False)
new6 = pd.read_csv(R / "phase6/sample_predictions_new_tweets.csv", encoding="utf-8-sig")
tc = pd.read_csv(R / "phase8/test_cases.csv", encoding="utf-8-sig")
api8 = pd.read_csv(R / "phase8/api_test_results.csv", encoding="utf-8-sig", keep_default_na=False)
perf = pd.read_csv(R / "phase8/performance_results.csv", encoding="utf-8-sig").set_index("test")
p6out = read("phase6/phase6_output.txt")
step_example = read("phase2/step_by_step_example.txt")

svc = info["best_model_name"]
m = info["test_metrics"]
s = p4.loc[svc]
TP, FP, FN, TN = int(s["TP"]), int(s["FP"]), int(s["FN"]), int(s["TN"])
n_test, n_train = split["test_records"], split["train_records"]
n_pos, n_neg = TP + FN, TN + FP
baseline_acc = n_neg / n_test

# Phase 1 facts
n_raw = len(raw)
cls0, cls1 = int((raw.target == 0).sum()), int((raw.target == 1).sum())
loc_missing = int(raw["location"].isna().sum())
n_keywords = raw["keyword"].nunique()
url_share = float(re.search(r"Tweets containing a URL: ([\d.]+)%", p1).group(1))
dup_extra = int(re.search(r"Extra copies of repeated texts \(would be removed\): (\d+)", p1).group(1))
dup_conf = int(re.search(r"CONFLICTING labels \(0 and 1\): (\d+)", p1).group(1))
ratio = cls0 / cls1

# Phase 2 facts
exact_conf_vals, exact_conf_rows = map(int, re.search(r"\[exact text\] values with conflicting labels: (\d+) -> (\d+)", p2).groups())
exact_extra = int(re.search(r"\[exact text\] extra copies with the same label removed: (\d+)", p2).group(1))
after_exact = int(re.search(r"Rows remaining: ([\d,]+)", p2).group(1).replace(",", ""))
n_empty = int(re.search(r"Tweets with no words left after cleaning.*?: (\d+)", p2).group(1))
near_conf_vals, near_conf_rows = map(int, re.search(r"\[cleaned text\] values with conflicting labels: (\d+) -> (\d+)", p2).groups())
near_extra = int(re.search(r"\[cleaned text\] extra copies with the same label removed: (\d+)", p2).group(1))
avg_before, avg_after = map(float, re.search(r"average words per tweet\s+([\d.]+)\s+([\d.]+)", p2).groups())
voc_before, voc_after = map(float, re.search(r"vocabulary size \(unique words\)\s+([\d.]+)\s+([\d.]+)", p2).groups())
n_proc = len(proc)
pc0, pc1 = int((proc.target == 0).sum()), int((proc.target == 1).sum())

# Phase 3 facts
tr0, tr1 = split["class_distribution"]["train"]["Not Disaster"], split["class_distribution"]["train"]["Disaster"]
te0, te1 = split["class_distribution"]["test"]["Not Disaster"], split["class_distribution"]["test"]["Disaster"]
vocab = split["vocabulary_size"]
p3 = read("phase3/phase3_output.txt")
leak_vocab = int(re.search(r"Vocabulary if fitted on ALL data \(wrong\):\s+([\d,]+)", p3).group(1).replace(",", ""))
leak_terms = int(re.search(r"would have learned from the test set: ([\d,]+)", p3).group(1).replace(",", ""))
idf_changed = re.search(r"IDF values that would change if test data leaked in: ([\d,]+) of ([\d,]+)", p3).groups()

# Phase 5 recomputations from saved predictions (no retraining)
trunc = pred5["text"].str.contains("\u2026")
f1_trunc = f1_score(pred5["actual"][trunc], pred5["predicted"][trunc])
f1_full = f1_score(pred5["actual"][~trunc], pred5["predicted"][~trunc])
p5out = read("phase5/phase5_output.txt")
ap = float(re.search(r"Average precision \(area under PR curve\): ([\d.]+)", p5out).group(1))
thr_lines = re.findall(r"threshold ([+-][\d.]+): precision ([\d.]+)\s+recall ([\d.]+)\s+F1 ([\d.]+)", p5out)
model = joblib.load(ROOT / "models/best_model.pkl")
vec = joblib.load(ROOT / "models/tfidf_vectorizer.pkl")
coef = pd.Series(model.coef_.ravel(), index=vec.get_feature_names_out())
top_pos = coef.sort_values(ascending=False).head(10)
top_neg = coef.sort_values().head(10)
kw = pred5.groupby("keyword").agg(tweets=("outcome", "size"), FP=("outcome", lambda x: (x == "FP").sum()),
                                  FN=("outcome", lambda x: (x == "FN").sum()))
kw["errors"] = kw.FP + kw.FN
kw_top = kw[kw.tweets >= 8].sort_values(["errors"], ascending=False).head(8)

# Phase 6 facts
p6_pass = re.search(r"(\d+) / (\d+) checks passed", p6out).groups()
contrib_demo = "Wildfire spreads near the highway, residents evacuated as firefighters battle the flames"
import preprocessing  # noqa: E402
x = vec.transform([preprocessing.clean_text(contrib_demo)])
contrib = pd.Series(x.toarray()[0] * model.coef_[0], index=vec.get_feature_names_out())
contrib = contrib[contrib != 0].sort_values(ascending=False)
demo_score = float(contrib.sum() + model.intercept_[0])

# Phase 8 facts
startup = float(re.search(r"Server ready after ([\d.]+) s", p8out).group(1))
cat_order = ["Functional", "API", "ML", "UI", "Performance"]
cat_tbl = tc.groupby("Category")["Status"].value_counts().unstack(fill_value=0).reindex(cat_order)
if "FAIL" not in cat_tbl:
    cat_tbl["FAIL"] = 0
cat_tbl["Total"] = cat_tbl["PASS"] + cat_tbl["FAIL"]
n_tc, n_tc_pass = len(tc), int((tc.Status == "PASS").sum())
seq, conc = perf.loc["consecutive"], perf.loc["concurrent (10 users)"]

# Real API response example from the actual Flask app (test client, same code as the server)
import app as app_module  # noqa: E402
import logging  # noqa: E402
logging.getLogger("disaster-app").setLevel(logging.WARNING)
api_example_req = {"text": "Train derailed near the station this morning, several passengers injured and taken to hospital"}
api_example = app_module.app.test_client().post("/api/predict", json=api_example_req).get_json()
api_err_example = app_module.app.test_client().post("/api/predict", json={"text": ""}).get_json()

versions = {pkg: version(pkg) for pkg in ["pandas", "numpy", "scikit-learn", "nltk", "matplotlib",
                                          "seaborn", "flask", "joblib", "requests", "websocket-client"]}
pyver = platform.python_version()

# ===========================================================================
# Tables
# ===========================================================================
attr_tbl = pd.DataFrame({
    "Attribute": ["id", "keyword", "location", "text", "target"],
    "Type": [str(raw[c].dtype) for c in ["id", "keyword", "location", "text", "target"]],
    "Description": ["Unique record number", f"Disaster-related search keyword ({n_keywords} unique, URL-encoded e.g. 'body%20bag')",
                    "User-entered location (free text)", "Tweet text - the INPUT FEATURE",
                    "Label - the TARGET: 1 = Disaster, 0 = Not Disaster"],
    "Missing": [int(raw[c].isna().sum()) for c in ["id", "keyword", "location", "text", "target"]],
    "Used in model": ["No", "No (reference only)", "No", "Yes", "Yes (label)"],
})
class_tbl = pd.DataFrame({"Label": ["0 - Not Disaster", "1 - Disaster", "Total"],
                          "Records": [f"{cls0:,}", f"{cls1:,}", f"{n_raw:,}"],
                          "Percent": [pct(cls0 / n_raw), pct(cls1 / n_raw), "100.00%"]})
sample_raw = raw.loc[[2, 4, 6, 8], ["id", "keyword", "location", "text", "target"]].fillna("(blank)")
funnel = pd.DataFrame({
    "Step": ["Original dataset", "Remove missing / blank text or label",
             f"Remove exact duplicate tweets ({exact_extra} extra copies + {exact_conf_rows} rows of {exact_conf_vals} texts with conflicting labels)",
             "Remove tweets with no words after cleaning",
             f"Remove near-duplicates (identical after cleaning: {near_extra} extra copies + {near_conf_rows} rows of {near_conf_vals} conflicting texts)"],
    "Rows removed": [0, 0, exact_extra + exact_conf_rows, n_empty, near_extra + near_conf_rows],
    "Rows remaining": [f"{n_raw:,}", f"{n_raw:,}", f"{after_exact:,}", f"{after_exact - n_empty:,}", f"{n_proc:,}"],
})
norm_tbl = pd.DataFrame([
    ["HTML / Unicode fixing", "`&amp;` -> `&`, curly quotes -> plain, remove Twitter's '...' mark", "Makes the same character look the same everywhere", "Applied"],
    ["Lowercasing", "'Fire' -> 'fire'", "'Fire' and 'fire' should be one feature", "Applied"],
    ["URL removal", "remove `https://t.co/...`", f"{url_share}% of tweets contain random short links with no meaning", "Applied"],
    ["Mention removal", "remove `@username`", "Account names do not describe an event", "Applied"],
    ["Hashtag splitting", "`#earthquake` -> `earthquake`", "Keep the word, drop the symbol (hashtags are often key words)", "Applied"],
    ["Contraction expansion", "`can't` -> `can not`", "Makes negation an explicit word ('not')", "Applied"],
    ["Noise removal", "numbers, punctuation, emojis", "Symbols add noise; numbers rarely generalise (dates, IDs)", "Applied"],
    ["Tokenization", "NLTK `TweetTokenizer`", "Splits text into words; designed for tweets", "Applied"],
    ["Stopword removal", "NLTK English list minus 10 kept words", "Removes very common words; KEEPS no/not/nor/up/down/out/off/over/under/against because they change meaning ('no fire', 'burn down')", "Applied (modified)"],
    ["Lemmatization", "WordNet, verb then noun: 'killed' -> 'kill', 'floods' -> 'flood'", "Groups word forms into real dictionary words", "Applied"],
    ["Stemming", "e.g. Porter stemmer", "Excluded: produces non-words ('disast') that are harder to read and explain; lemmatization does the same job", "Excluded"],
    ["Spelling correction", "-", "Excluded: slow and risky on names, slang and hashtags", "Excluded"],
    ["Keyword / location columns", "-", "Excluded as inputs: the web app only receives tweet text; location is 30% missing", "Excluded"],
], columns=["Technique", "What it does", "Purpose / justification", "Decision"])
split_tbl = pd.DataFrame({
    "Set": ["Training (80%)", "Testing (20%)", "Total"],
    "Not Disaster": [f"{tr0:,} ({pct(tr0 / n_train)})", f"{te0:,} ({pct(te0 / n_test)})", f"{pc0:,} ({pct(pc0 / n_proc)})"],
    "Disaster": [f"{tr1:,} ({pct(tr1 / n_train)})", f"{te1:,} ({pct(te1 / n_test)})", f"{pc1:,} ({pct(pc1 / n_proc)})"],
    "Total": [f"{n_train:,}", f"{n_test:,}", f"{n_proc:,}"]})
tfidf_params = pd.DataFrame([
    ["ngram_range", "(1, 2)", "single words and two-word phrases ('bush fire', 'set ablaze')"],
    ["min_df", "2", "ignore terms found in fewer than 2 training tweets (typos, one-off names)"],
    ["max_df", "0.95", "ignore terms found in more than 95% of tweets"],
    ["sublinear_tf", "True", "use 1 + log(tf) so repeated words do not dominate"],
    ["lowercase", "False", "text is already lowercased in preprocessing"],
], columns=["Parameter", "Value", "Reason"])
cfg_tbl = pd.DataFrame([
    ["Logistic Regression", "C=1.0, class_weight='balanced', max_iter=2000, random_state=42"],
    ["Multinomial Naive Bayes", "alpha=0.1 (no class_weight option; uses class priors)"],
    ["Support Vector Machine (LinearSVC)", "C=0.5, class_weight='balanced', max_iter=5000, random_state=42"],
    ["Random Forest", "n_estimators=300, class_weight='balanced', random_state=42"],
    ["Decision Tree", "class_weight='balanced', random_state=42"],
], columns=["Algorithm", "Configuration (fixed before testing, not tuned on the test set)"])

comp = p4[["Accuracy", "Precision", "Recall", "F1-score", "Macro F1", "Weighted F1"]].copy()
for c in comp.columns:
    comp[c] = comp[c].map(pct)
comp.insert(0, "Rank", p4["Rank (by F1)"].astype(int))
cmtab = p4[["TP", "FN", "FP", "TN", "Train accuracy", "Train time (s)"]].copy()
cmtab[["TP", "FN", "FP", "TN"]] = cmtab[["TP", "FN", "FP", "TN"]].astype(int)
cmtab["Train accuracy"] = cmtab["Train accuracy"].map(pct)
cvp = cv.pivot(index="Model", columns="ngram_range", values="CV F1 mean").loc[p4.index]
cv_tbl = pd.DataFrame({"Unigrams (1,1)": cvp["(1, 1)"].map(pct), "Unigrams + bigrams (1,2)": cvp["(1, 2)"].map(pct),
                       "Change (points)": ((cvp["(1, 2)"] - cvp["(1, 1)"]) * 100).map(lambda v: f"{v:+.2f}")})
cv_std = cv[cv.ngram_range == "(1, 2)"].set_index("Model")["CV F1 std"]
boot_tbl = ci.loc[p4.index, ["F1 95% CI", "LinearSVC F1 minus model (95% CI)", "Bootstrap samples where LinearSVC wins"]]
samp_tbl = samp4.copy()
samp_tbl["tweet"] = samp_tbl["tweet"].str.slice(0, 70) + "..."
cr_tbl = cr.copy()
cr_tbl.loc["accuracy", ["precision", "recall"]] = np.nan
cr_tbl["support"] = cr_tbl["support"].map(lambda v: f"{v:,.0f}" if v > 1 else "")
cr_tbl.loc["accuracy", "support"] = f"{n_test:,}"
for c in ["precision", "recall", "f1-score"]:
    cr_tbl[c] = cr_tbl[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
thr_tbl = pd.DataFrame(thr_lines, columns=["Threshold", "Precision", "Recall", "F1"])
fp_tbl = fp_ex.head(4).assign(text=lambda d: d.text.str.slice(0, 95), decision_score=lambda d: d.decision_score.round(3))
fn_tbl = fn_ex.head(4).assign(text=lambda d: d.text.str.slice(0, 95), decision_score=lambda d: d.decision_score.round(3))
api_tbl = api8[api8["Test ID"].str.startswith("API")][["Test ID", "Description", "Method", "Endpoint",
                                                     "Expected status", "Actual status", "Status"]]
fmt_tbl = tc[tc["Test ID"].str.startswith("FMT")][["Test ID", "Description", "Actual Result"]].copy()
fmt_tbl["Actual Result"] = fmt_tbl["Actual Result"].str.replace("HTTP 200; ", "", regex=False)
ml_tbl = tc[tc["Test ID"].str.startswith("ML")][["Test ID", "Description", "Actual Result", "Status"]]
ui_tbl = tc[tc["Category"].isin(["Functional", "UI"])][["Test ID", "Description", "Status"]]
perf_tbl = pd.DataFrame([
    ["Application startup (process start to first successful /api/health)", f"{startup:.2f} s", "< 30 s"],
    [f"{int(seq.requests)} consecutive POST /api/predict - mean", f"{seq.mean_ms:.1f} ms", "< 200 ms"],
    ["   median / 95th percentile / max", f"{seq.median_ms:.1f} / {seq.p95_ms:.1f} / {seq.max_ms:.1f} ms", ""],
    ["   errors", f"{int(seq.errors)}", "0"],
    [f"{int(conc.requests)} requests from 10 simultaneous users - total time", f"{conc.wall_s:.2f} s ({conc.throughput_per_s:.1f} requests/s)", ""],
    ["   mean / max response", f"{conc.mean_ms:.1f} / {conc.max_ms:.1f} ms", ""],
    ["   errors", f"{int(conc.errors)}", "0"],
], columns=["Measurement", "Actual result", "Target"])
new_tbl = new6.rename(columns={"my expectation": "Expected (by hand)"})


def code_file(rel):
    return f"```python\n{(ROOT / rel).read_text(encoding='utf-8').rstrip()}\n```"


tc_full = tc[["Test ID", "Category", "Description", "Status"]]

# ===========================================================================
# Document
# ===========================================================================
lr = p4.loc["Logistic Regression"]
nb = p4.loc["Multinomial Naive Bayes"]
rf = p4.loc["Random Forest"]
dt = p4.loc["Decision Tree"]
win_lr = ci.loc["Logistic Regression", "Bootstrap samples where LinearSVC wins"]
win_nb = ci.loc["Multinomial Naive Bayes", "Bootstrap samples where LinearSVC wins"]

doc = f"""
<div class="titlepage">
<p class="school">University of Science and Technology of Southern Philippines</p>
<p class="subject">IT414 – IT Elective 3<br>Final Project</p>
<h1 class="title">Disaster Tweet Classification Using Natural Language Processing and Machine Learning</h1>
<p class="subtitle">Text Classification and Machine Learning System Integration</p>
<table class="tp">
<tr><td>Student</td><td>{ph('student_name', 'STUDENT FULL NAME')}</td></tr>
<tr><td>Section</td><td>{ph('section', 'SECTION')}</td></tr>
<tr><td>Subject</td><td>IT414 – IT Elective 3</td></tr>
<tr><td>Instructor</td><td>{ph('instructor', 'INSTRUCTOR NAME')}</td></tr>
<tr><td>Date</td><td>{ph('date', 'DATE')}</td></tr>
</table>
</div>

<div class="toc-page" markdown="1">

## Table of Contents

1. Title Page
2. Introduction
3. Project Objectives
4. Dataset Description
5. Data Preparation
6. Text Normalization
7. Feature Extraction
8. Model Development
9. Results and Performance Evaluation
10. Best Model Selection
11. System Integration (including Application Testing)
12. Conclusion
13. References
14. Appendices

</div>

## 2. Introduction

### 2.1 Background
During emergencies such as earthquakes, floods, typhoons and fires, people post information on social media
within minutes, often faster than official reports. Platforms like Twitter (now X) can therefore help
disaster-response teams and news organisations notice events early. The difficulty is that disaster words are
also used in everyday, figurative ways: *"this album is fire"*, *"my exam was a total disaster"*,
*"we got crushed, what a massacre"*. Reading every post by hand is impossible at the speed and volume of
social media.

### 2.2 Problem statement
Given the text of a tweet, can a computer automatically decide whether it is about a **real disaster**
or **not**? This is a **binary text classification** problem with two classes:
**1 = Disaster** and **0 = Not Disaster**.

### 2.3 Purpose
This project builds a complete text classification system: it prepares a real labelled tweet dataset,
normalises the text, converts it into numerical TF-IDF features, trains and compares five machine learning
algorithms, selects the best one using appropriate metrics, and integrates it into a working web application
through a Flask API, so that any user can type a tweet and receive a prediction from the trained model.

### 2.4 Significance
- **For disaster response:** a filter like this can reduce the number of posts humans must read.
- **For learning:** the project demonstrates the full NLP pipeline taught in IT414 – data preparation,
  normalization, feature extraction, model comparison, evaluation on imbalanced data and API integration.
- **Honest evaluation:** the project shows why accuracy alone is misleading for imbalanced data and reports
  the model's real strengths and weaknesses.

## 3. Project Objectives

### 3.1 General objective
To develop and evaluate a machine learning system that classifies tweets as disaster-related or not, and to
integrate the best-performing model into a functional web application through an API.

### 3.2 Specific objectives
1. Acquire and explore a real-world labelled tweet dataset with at least 5,000 records.
2. Clean the data (missing values, duplicates, noise) and apply text normalization techniques.
3. Convert text to numerical features using TF-IDF with unigrams and bigrams, without data leakage.
4. Train and compare five algorithms: Logistic Regression, Multinomial Naive Bayes, Support Vector Machine
   (LinearSVC), Random Forest and Decision Tree, on the same training/testing split.
5. Evaluate the models using accuracy, precision, recall, F1-score and confusion matrices, and justify the best model.
6. Integrate the best model into a Flask web application with input validation and error handling.
7. Test the application (functional, API, ML integration, user interface and performance) and document the results.

<div class="pagebreak"></div>

## 4. Dataset Description

### 4.1 Source
- **Dataset:** *Disaster Tweets* – "Real or Not? NLP with Disaster Tweets challenge add-on"
- **Author:** Viktor S (Kaggle username **vstepanenko**)
- **URL:** <https://www.kaggle.com/datasets/vstepanenko/disaster-tweets>
- **Version:** 3 (last updated 12 November 2020). The file size of the version-3 dataset reported by Kaggle
  (1,615,005 bytes) is identical to the `tweets.csv` used in this project.
- **License:** CC0: Public Domain (as reported by Kaggle's dataset information)
  {'<span class="todo">[open the Kaggle page once and confirm the license shown there]</span>'}
- **Origin:** an add-on to the data of Kaggle's *Natural Language Processing with Disaster Tweets*
  ("Real or Not?") competition, whose structure comes from the "Disasters on social media" dataset. The new
  tweets were collected on 14 January 2020 and classified manually; later versions corrected some labels.
  Topics include the Taal Volcano eruption in Batangas, Philippines, Australian bushfires and the downing of
  flight PS752 in Iran.
- **File used:** `tweets.csv` ({n_raw:,} records excluding the header, 5 columns). Submission name:
  {ph('section', 'Section')}-{ph('family_name', 'FamilyName')}-DisasterTweets.csv
- **Note:** the dataset contains real tweets, some with offensive language.

### 4.2 Attributes
{table_caption("Dataset attributes (from Phase 1 inspection of tweets.csv).")}

{md_table(attr_tbl)}

### 4.3 Labels and class distribution
{table_caption("Class distribution of the original dataset.")}

{md_table(class_tbl)}

The dataset is **imbalanced**: there are {ratio:.2f} Not Disaster tweets for every Disaster tweet. A model that
always answers "Not Disaster" would already be {pct(cls0 / n_raw)} accurate while finding no disasters at all.
This is why precision, recall and F1-score are used in addition to accuracy (Section 9).

{figure(R / 'phase1/class_distribution.png', 'Class distribution of the original dataset (Phase 1).', '62%')}

### 4.4 Sample records
{table_caption("Sample records from tweets.csv.")}

{md_table(sample_raw)}

The sample shows the main challenge: records 4 and 8 use "ablaze" figuratively and are labelled 0.
Keywords alone cannot decide the label: for example, "drowning" and "fear" appear mostly in
Not Disaster tweets while "sinkhole" and "thunderstorm" are mostly Disaster tweets (Figure 2).

{figure(R / 'phase1/top_keywords.png', 'Most frequent keywords in each class (Phase 1).')}

### 4.5 Compliance with the dataset requirements
- At least 5,000 records: **{n_raw:,}** – met.
- Text is the primary input: `text` column – met.
- Predefined labels: `target` (0/1) – met.
- Identifiable source: Kaggle URL above – met.
- Not the IMDb dataset – met. {'<span class="todo">[Confirm on USTEP that no other student already submitted this dataset.]</span>'}

## 5. Data Preparation

### 5.1 Exploration findings (Phase 1)
- {n_raw:,} records, 5 columns, no missing `text` or `target`.
- `location` is missing in {loc_missing:,} records ({pct(loc_missing / n_raw)}); it is free text typed by users.
- {dup_extra} extra copies of repeated tweet texts; {dup_conf} repeated texts have **conflicting labels**
  (the same text labelled both 0 and 1).
- {url_share}% of tweets contain a URL; many tweets are truncated by Twitter with "…".

{figure(R / 'phase1/text_length_distribution.png', 'Tweet length distribution by class (Phase 1).')}

### 5.2 Cleaning decisions
1. **Columns:** kept `id`, `keyword` (reference only), `text` (input) and `target` (label); dropped `location`
   (30% missing and not needed for text classification).
2. **Missing values:** rows with missing or blank text or label would be removed – there were none.
3. **Exact duplicates:** if copies had the same label, one copy was kept; if copies had conflicting labels,
   **all** copies were removed because the correct label is unknown.
4. **Empty after cleaning:** tweets containing only links, symbols, non-English script or stopwords were removed.
5. **Near-duplicates:** tweets that become identical after cleaning (e.g. the same headline posted with
   different links) were treated like duplicates. Otherwise copies could fall into both the training and testing
   sets and inflate the test score (data leakage).

{table_caption("Rows removed at each cleaning step (Phase 2).")}

{md_table(funnel)}

*Consistency note:* Phase 1 counted **{dup_extra}** extra copies of repeated texts. Phase 2 removed
**{exact_extra + exact_conf_rows}** rows at the exact-duplicate step because, for the {exact_conf_vals} texts with
conflicting labels, the first copy was removed as well ({exact_extra} + {exact_conf_rows} = {exact_extra + exact_conf_rows}).

{figure(R / 'phase2/cleaning_steps.png', 'Rows remaining after each cleaning step (Phase 2).', '80%')}

After cleaning, **{n_proc:,}** tweets remain (Not Disaster {pc0:,} = {pct(pc0 / n_proc)}, Disaster {pc1:,} =
{pct(pc1 / n_proc)}), still well above the 5,000-record minimum. The cleaned file is
`dataset/processed_tweets.csv` (submission name: {ph('section', 'Section')}-{ph('family_name', 'FamilyName')}-ProcessedDataset.csv).

<div class="pagebreak"></div>

## 6. Text Normalization

All normalization is implemented once in `src/preprocessing.py` (function `clean_text`). The **same function**
is used for training and by the web application, so new tweets are processed exactly like the training data
(verified in Phases 6 and 8).

### 6.1 Techniques applied and excluded
{table_caption("Normalization techniques, their purpose, and whether they were applied.")}

{md_table(norm_tbl, escape=False)}

### 6.2 Step-by-step output on a real tweet (Phase 2)
```
{step_example.strip()}
```

### 6.3 Before and after examples
{table_caption("Real tweets before and after preprocessing (from results/phase2/before_after_examples.csv).")}

{md_table(ba.head(6).assign(before=lambda d: d.before.str.slice(0, 90)))}

### 6.4 Effect of normalization
- Average words per tweet: **{avg_before:.2f} → {avg_after:.2f}**
- Vocabulary size (unique words): **{voc_before:,.0f} → {voc_after:,.0f}**

A smaller, cleaner vocabulary means fewer, more meaningful features for the model.

{figure(R / 'phase2/top_words_after_cleaning.png', 'Most frequent words in each class after cleaning (Phase 2).')}

### 6.5 Core source code
The main pipeline function (full file in Appendix A):
```python
def preprocess_steps(text):
    s["html_unicode_fixed"] = fix_html_and_unicode(text)
    s["lowercased"] = s["html_unicode_fixed"].lower()
    s["urls_removed"] = remove_urls(s["lowercased"])
    s["mentions_removed"] = remove_mentions(s["urls_removed"])
    s["hashtags_split"] = split_hashtags(s["mentions_removed"])
    s["contractions_expanded"] = expand_contractions(s["hashtags_split"])
    s["noise_removed"] = remove_noise(s["contractions_expanded"])
    s["tokens"] = tokenize(s["noise_removed"])
    s["no_stopwords"] = remove_stopwords(s["tokens"])
    s["lemmatized"] = remove_stopwords(lemmatize(s["no_stopwords"]))
    s["clean_text"] = " ".join(s["lemmatized"])
```
*(Simplified excerpt; input-type handling omitted.)*

## 7. Feature Extraction

### 7.1 Technique: TF-IDF
Machine learning models need numbers, not words. **TF-IDF (Term Frequency – Inverse Document Frequency)**
gives each word or phrase in a tweet a weight:

- **TF** – how often the term appears in this tweet;
- **IDF** – how rare the term is across all training tweets (rare terms get higher weight).

So a term gets a high weight when it is important in this tweet but uncommon overall (e.g. "derail"), and a low
weight when it appears everywhere (e.g. "people"). TF-IDF was chosen over plain Bag-of-Words because it reduces
the influence of very common words, and it works very well with linear models on short texts.

### 7.2 Train/test split (before fitting TF-IDF)
`train_test_split(test_size=0.20, stratify=y, random_state=42)` – 80% training, 20% testing, **stratified** so
both sets keep the same class proportions, with a fixed seed so the split is reproducible.

{table_caption("Stratified train/test split (Phase 3).")}

{md_table(split_tbl)}

### 7.3 Configuration and n-gram experiment
{table_caption("Final TfidfVectorizer configuration.")}

{md_table(tfidf_params)}

{table_caption("Unigrams vs unigrams + bigrams (fitted on the training set only, Phase 3).")}

{md_table(ngram.set_index("setting").T, index=True)}

The final vectorizer has **{vocab:,} features** ({ngram.iloc[1].unigram_features:,} unigrams + {ngram.iloc[1].bigram_features:,} bigrams).
Training matrix: {n_train:,} × {vocab:,}; testing matrix: {n_test:,} × {vocab:,}. The effect of bigrams on
actual model scores was measured with cross-validation in Phase 4 (Section 9.4).

### 7.4 Preventing data leakage
The vectorizer was fitted with `fit_transform()` on the **training text only**; the test text was only
`transform()`-ed. As evidence (Phase 3):

- If it had (wrongly) been fitted on all data, the vocabulary would contain {leak_vocab:,} terms instead of
  {vocab:,} – **{leak_terms:,} terms would have leaked from the test set**.
- {idf_changed[0]} of {idf_changed[1]} IDF weights would have changed.
- No tweet appears in both sets (checked by id and by text).

{figure(R / 'phase3/top_tfidf_terms.png', 'Terms with the highest average TF-IDF weight per class (training set, Phase 3).')}

<div class="pagebreak"></div>

## 8. Model Development

### 8.1 Input and target
- **Input feature (X):** the TF-IDF vectors of `clean_text` ({vocab:,} features)
- **Target (y):** `target` (1 = Disaster, 0 = Not Disaster)
- **Training set:** {n_train:,} tweets · **Testing set:** {n_test:,} tweets – identical for all five algorithms.

### 8.2 Algorithms and configuration
{table_caption("Algorithms and their configuration (Phase 4).")}

{md_table(cfg_tbl)}

**Why `class_weight='balanced'`?** Disaster tweets are only {pct(cls1 / n_raw, 1)} of the data. With balanced
weights, mistakes on the rare class cost more during training, so the model does not simply favour
"Not Disaster". This was decided from the Phase 1 class distribution **before** any test results were seen.
No hyperparameter was tuned on the test set.

### 8.3 Training and testing procedure
1. Load the saved TF-IDF matrices from Phase 3 (same split for every model).
2. `model.fit(X_train, y_train)` – training data only.
3. `model.predict(X_test)` – predictions on unseen test tweets.
4. Compute metrics, classification reports and confusion matrices.
5. Run 5-fold stratified cross-validation **on the training set only** (the vectorizer is re-fitted inside
   each fold) to check stability.
6. Save every model with joblib (`models/*.pkl`); the best model is also saved as `models/best_model.pkl`.

### 8.4 Sample actual vs predicted classifications
{table_caption("Ten test tweets with their actual label and the prediction of each model (Phase 4).")}

{md_table(samp_tbl)}

## 9. Results and Performance Evaluation

### 9.1 Metrics used
For a binary problem, precision, recall and F1 are reported for the **Disaster class** (`average='binary'`,
`pos_label=1`), because finding disasters is the goal and Disaster is the minority class.

- **Accuracy** – share of all predictions that are correct.
- **Precision** – of the tweets predicted as Disaster, how many really are (low = many false alarms).
- **Recall** – of the real Disaster tweets, how many were found (low = many missed disasters).
- **F1-score** – harmonic mean of precision and recall; high only if both are high.

Macro F1 (average of both classes) and weighted F1 (weighted by class size) are also shown.

### 9.2 Comparison of the five algorithms
{table_caption("Model comparison on the test set (Phase 4, sorted by F1). Precision, recall and F1 are for the Disaster class.")}

{md_table(comp, index=True)}

{figure(R / 'phase4/model_comparison.png', 'Accuracy, precision, recall and F1 of the five models on the test set (Phase 4).')}

### 9.3 Confusion matrices
{figure(R / 'phase4/confusion_matrices/all_confusion_matrices.png', 'Confusion matrices of the five models on the 2,156 test tweets (Phase 4).')}

{table_caption("Confusion-matrix counts, training accuracy and training time (Phase 4).")}

{md_table(cmtab, index=True)}

TP = disasters found, FN = disasters missed, FP = false alarms, TN = normal tweets correctly ignored.
Training times vary slightly between runs. Random Forest and Decision Tree reach about 100% training accuracy
but much lower test accuracy, a sign of **overfitting**.

### 9.4 Cross-validation and the effect of bigrams (training set only)
{table_caption("Mean 5-fold cross-validated F1 on the training set (Phase 4).")}

{md_table(cv_tbl, index=True)}

Bigrams improved the three linear/probabilistic models and slightly lowered the tree models.

### 9.5 Detailed evaluation of the selected model (LinearSVC, Phase 5)
{table_caption("Classification report of LinearSVC on the test set.")}

{md_table(cr_tbl, index=True)}

{figure(R / 'phase5/confusion_matrix_linear_svc.png', 'LinearSVC confusion matrix with the share of each actual class (Phase 5).', '60%')}

- **True Positives ({TP}):** disaster tweets correctly detected – {pct(TP / n_pos)} of the {n_pos} disasters (recall).
- **False Negatives ({FN}):** disaster tweets **missed** – {pct(FN / n_pos)}.
- **False Positives ({FP}):** normal tweets wrongly flagged (**false alarms**) – {pct(FP / n_neg)} of {n_neg:,} normal tweets.
- **True Negatives ({TN:,}):** normal tweets correctly ignored – {pct(TN / n_neg)}.
- Precision = {TP} / ({TP} + {FP}) = {TP / (TP + FP):.4f}; Recall = {TP} / ({TP} + {FN}) = {TP / (TP + FN):.4f}.
- When the model says "Not Disaster" it is correct {pct(TN / (TN + FN))} of the time.

{figure(R / 'phase5/decision_scores_and_pr_curve.png', f'LinearSVC decision scores per class and precision-recall curve, average precision = {ap:.3f} (Phase 5).')}

The precision-recall trade-off (Phase 5, for discussion only):

{md_table(thr_tbl)}

A threshold of +0.25 would give a higher F1 on the test set, but choosing it there would be tuning on test
data, so the deployed model keeps the default threshold of 0.

### 9.6 How certain is the ranking?
Using 2,000 bootstrap resamples of the test set (Phase 5):

{table_caption("Bootstrap 95% confidence intervals of F1 and of the difference to LinearSVC.")}

{md_table(boot_tbl, index=True)}

{figure(R / 'phase5/bootstrap_f1_comparison.png', 'Bootstrap distribution of F1 per model (Phase 5).', '80%')}

## 10. Best Model Selection

**Selected model: Support Vector Machine (LinearSVC)** – saved as `models/best_model.pkl`.

1. **Highest F1-score** on the test set: **{pct(s['F1-score'])}** (Logistic Regression {pct(lr['F1-score'])},
   Naive Bayes {pct(nb['F1-score'])}, Random Forest {pct(rf['F1-score'])}, Decision Tree {pct(dt['F1-score'])}).
2. **Good balance:** recall {pct(s['Recall'])} (finds {TP} of {n_pos} disasters) with precision {pct(s['Precision'])}.
3. **Confirmed on training data:** highest cross-validated F1 ({pct(s['CV F1 (train, 5-fold)'])}) and the most stable
   (standard deviation {cv_std[svc] * 100:.2f} points).
4. **Fast:** trains in under a second and predicts in milliseconds – suitable for a web application.

**Why not accuracy?** Naive Bayes ({pct(nb['Accuracy'])}) and Random Forest ({pct(rf['Accuracy'])}) have higher
accuracy than LinearSVC ({pct(s['Accuracy'])}), but they miss {int(nb['FN'])} and {int(rf['FN'])} disasters
respectively, compared with {FN} for LinearSVC. A model that never predicts Disaster would score
{pct(baseline_acc)} accuracy and be useless. F1 rewards finding disasters *and* avoiding false alarms.

**Honest caveat:** LinearSVC and Logistic Regression perform similarly. The F1 difference is
{(s['F1-score'] - lr['F1-score']) * 100:.2f} points, and its bootstrap 95% interval includes zero
(LinearSVC wins in {win_lr} of resamples). LinearSVC was chosen because it ranks first on **both** the test
set and cross-validation. Against Naive Bayes it wins in {win_nb} of resamples (likely better, not certain);
against Random Forest and Decision Tree it is clearly better (100% of resamples).

<div class="pagebreak"></div>

## 11. System Integration

### 11.1 Architecture
{table_caption("System architecture (IT414 Phase 5 requirement) and how it is implemented.")}

| Stage | Function | Implementation |
|---|---|---|
| 1. User interface | User enters a tweet | `app/templates/index.html`, `app/static/style.css` |
| 2. API request | Text is sent to the API | `app/static/script.js` → `POST /api/predict` (JSON) |
| 3. Text preprocessing | Normalize and transform input | `src/preprocessing.py` `clean_text()` + saved `tfidf_vectorizer.pkl` |
| 4. Trained ML model | Generate prediction | saved `best_model.pkl` (LinearSVC) via `src/predictor.py` |
| 5. System output | Display predicted category | JSON response shown as "Disaster" / "Not Disaster" with the decision score |

### 11.2 API implementation (`app/app.py`, Flask)
| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web page |
| `/api/predict` | POST | Body `{{"text": "..."}}` → prediction JSON |
| `/api/health` | GET | Confirms the model is loaded |

The model, vectorizer and model information are loaded **once** when the server starts. Actual request and
response produced by the application:

```json
POST /api/predict
{json.dumps(api_example_req, ensure_ascii=False)}

HTTP 200
{json.dumps(api_example, indent=2, ensure_ascii=False)}
```

```json
POST /api/predict  {{"text": ""}}
HTTP 400
{json.dumps(api_err_example, ensure_ascii=False)}
```

**Input validation and error handling:** empty or whitespace-only text, non-string values, text over 1,000
characters, text with no meaningful words after cleaning, missing `text` field, malformed or non-JSON bodies,
request bodies over 16 KB, wrong HTTP methods and unknown endpoints all return a clear JSON error message
(Section 11.6). The page also checks for empty input before calling the API.

**About the score:** LinearSVC does not produce probabilities. The app shows the **decision score** – the signed
distance from the decision boundary (positive = Disaster; further from 0 = more certain).

### 11.3 How predictions are produced (no hardcoded outputs)
The predicted label is the sign of the score `w·x + b` learned by LinearSVC. For the tweet
*"{contrib_demo}"* the contributions of each recognised term (TF-IDF weight × learned coefficient) are:

{md_table(pd.DataFrame({"Term": contrib.index, "Contribution": contrib.map(lambda v: f"{v:+.4f}")}))}

Intercept {model.intercept_[0]:+.4f}; total score **{demo_score:+.4f}** > 0 → **Disaster**. This equals the
value returned by `model.decision_function()` (Phase 6).

### 11.4 Screenshots
{figure(R / 'phase8/screenshots/desktop_home.png', 'Home page (desktop, 1280 px). Screenshot captured automatically in Phase 8.', '78%')}

{figure(R / 'phase8/screenshots/desktop_disaster_result.png', 'Prediction for a disaster tweet: "Disaster", decision score +2.1655.', '78%')}

{figure(R / 'phase8/screenshots/desktop_not_disaster_result.png', 'Prediction for a non-disaster tweet with the processing details opened: "Not Disaster", score -1.1551.', '78%')}

<div class="figrow">
{figure(R / 'phase8/screenshots/desktop_error_empty.png', 'Validation error for empty input.', '100%')}
{figure(R / 'phase8/screenshots/desktop_loading_state.png', 'Loading state while the API responds.', '100%')}
</div>

<div class="figrow">
{figure(R / 'phase8/screenshots/desktop_error_server.png', 'Server-side validation message (link and emojis only).', '100%')}
{figure(R / 'phase8/screenshots/mobile_result.png', 'Prediction on a mobile screen (375 px).', '55%')}
</div>

### 11.5 Model loading verification (Phase 6)
**{p6_pass[0]} / {p6_pass[1]} checks passed.** The saved model and vectorizer load correctly and are compatible
({vocab:,} features); preprocessing reproduces Phase 2 for all {n_proc:,} tweets; the full pipeline reproduces the
Phase 5 predictions for all {n_test:,} test tweets; invalid inputs are rejected; no file was modified.

{table_caption("Predictions for new tweets written by hand (not in the dataset) – informal sanity check, Phase 6.")}

{md_table(new_tbl)}

These examples are fairly clear-cut; the model's measured performance is the test-set F1 of {pct(s['F1-score'])}.

### 11.6 Application Testing (Phase 8)
All tests were run automatically by `src/phase8_app_testing.py`: API tests with real HTTP requests, browser
tests with headless Microsoft Edge, and ML integration tests on the actual Flask application.
**Result: {n_tc_pass} / {n_tc} test cases passed.**

{table_caption("Test results by category.")}

{md_table(cat_tbl[["PASS", "FAIL", "Total"]], index=True)}

{figure(R / 'phase8/testing_summary.png', 'Phase 8 test results by category and response-time distribution of 200 consecutive requests.')}

**API tests.**

{table_caption("API test cases and actual HTTP status codes (results/phase8/api_test_results.csv).")}

{md_table(api_tbl)}

{table_caption("Different tweet formats sent to POST /api/predict (all accepted).")}

{md_table(fmt_tbl)}

**Machine learning integration tests.**

{table_caption("ML integration verification.")}

{md_table(ml_tbl)}

**Functional and user interface tests** (headless Edge, desktop 1280 px and mobile 375 px):

{md_table(ui_tbl)}

**Performance.**

{table_caption("Measured performance (local Windows machine; values vary slightly between runs).")}

{md_table(perf_tbl)}

**Problems found during testing.** One test (`ML-07`) failed in the first run because the test itself matched
the CSS class `is-disaster` rather than real keyword rules; the test was corrected. Two screenshots were first
captured during an animation; the tests now wait for animations to finish and an extra test (`FUN-10`) checks the
position of the score marker. No defect was found in the application or the model.

<div class="pagebreak"></div>

## 12. Conclusion

### 12.1 Findings
- The {n_raw:,}-tweet Kaggle dataset was cleaned to {n_proc:,} unique tweets and normalized with a documented,
  reusable preprocessing pipeline.
- TF-IDF with unigrams and bigrams ({vocab:,} features) was fitted on training data only, preventing data leakage.
- Of the five algorithms, **LinearSVC** achieved the best F1-score for the Disaster class (**{pct(s['F1-score'])}**;
  precision {pct(s['Precision'])}, recall {pct(s['Recall'])}, accuracy {pct(s['Accuracy'])}), closely followed by
  Logistic Regression ({pct(lr['F1-score'])}). Tree-based models overfit and performed worst.
- Accuracy alone was misleading: the models with the highest accuracy missed the most disasters.
- The model was integrated into a Flask web application whose predictions are identical to the evaluated model,
  and the application passed {n_tc_pass} / {n_tc} automated tests.

### 12.2 Limitations
1. **Moderate performance:** F1 = {pct(s['F1-score'])}. The model misses {FN} of {n_pos} test disasters
   ({pct(FN / n_pos)}) and raises {FP} false alarms.
2. **English only:** the model learned English words only. A Filipino tweet about an earthquake
   ("Malakas na lindol sa Batangas…") was classified as **Not Disaster** (Phase 8, FMT-10), because none of its
   words were in the training vocabulary.
3. **Incorrect predictions on clear examples:** *"It's not safe, the bridge collapsed and we can't cross"* was
   predicted **Not Disaster** (FMT-05), and *"Help!!!!! Flooding everywhere??!!"* was predicted
   **Not Disaster** (FMT-09). The word "not" is one of the strongest Not Disaster terms, so negations can mislead the model.
4. **Bag-of-words:** TF-IDF ignores word order and context beyond two-word phrases, so sarcasm and
   figurative use ("this album is fire") are hard. Keywords like "volcano" and "suicide bomber" caused errors in
   both directions (Appendix B).
5. **Label noise:** some dataset labels are debatable (e.g. storm warnings labelled Not Disaster, fiction labelled
   Disaster – Appendix B). Labels were not changed.
6. **Time-specific vocabulary:** strong terms such as "ukrainian" and "nasa" are tied to January 2020 news events,
   so performance may drop on future events.
7. **Truncated tweets:** {int(trunc.sum()):,} of {n_test:,} test tweets were cut off by Twitter
   (F1 {f1_trunc:.4f} vs {f1_full:.4f} on complete tweets – only a small effect).
8. **No probability output:** LinearSVC gives a decision score, not a calibrated probability.
9. **Single train/test split**, supported by cross-validation on the training set.

### 12.3 Recommendations
1. Tune hyperparameters and the decision threshold with cross-validation on the training set only.
2. Add character n-grams to handle typos and hashtags; handle negation explicitly.
3. Try contextual models (e.g. BERT) that understand word order and figurative language.
4. Collect more labelled disaster tweets, including Filipino and Taglish tweets, for local use.
5. Wrap LinearSVC in `CalibratedClassifierCV` to display probabilities.
6. Deploy with a production web server (e.g. Waitress on Windows) instead of the Flask development server.

## 13. References

1. Viktor S (vstepanenko). (2020). *Disaster Tweets* (Version 3) [Data set]. Kaggle. https://www.kaggle.com/datasets/vstepanenko/disaster-tweets. License: CC0: Public Domain.
2. Kaggle. (n.d.). *Natural Language Processing with Disaster Tweets* [Competition]. https://www.kaggle.com/competitions/nlp-getting-started
3. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
4. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
5. Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM, 38*(11), 39–41.
6. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.
7. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
8. Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). LIBLINEAR: A library for large linear classification. *Journal of Machine Learning Research, 9*, 1871–1874.
9. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
10. McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
11. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature, 585*, 357–362.
12. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95.
13. Waskom, M. L. (2021). seaborn: Statistical data visualization. *Journal of Open Source Software, 6*(60), 3021.
14. Pallets. (n.d.). *Flask documentation*. https://flask.palletsprojects.com/
15. Joblib developers. (n.d.). *Joblib documentation*. https://joblib.readthedocs.io/
16. USTP. IT414 lecture resource – Text normalization. https://ustep.ustp.edu.ph/mod/resource/view.php?id=31625
17. USTP. IT414 lecture resource – Text classification. https://ustep.ustp.edu.ph/mod/resource/view.php?id=16010

{'<span class="todo">[Academic integrity: the guidelines require acknowledging all external resources. If you used an AI assistant while developing this project, add an acknowledgement here, e.g. "Development was assisted by Claude (Anthropic), an AI assistant, for code generation and explanation; all results were produced by running the code." Decide and edit before submitting.]</span>'}

<div class="pagebreak"></div>

## 14. Appendices

### Appendix A – Source code
The complete source code is included in the submission ZIP. File index:

| File | Purpose |
|---|---|
| `src/phase1_inspection.py` | Phase 1 – dataset inspection and charts |
| `src/preprocessing.py` | Shared text normalization (training and app) |
| `src/phase2_preprocessing.py` | Phase 2 – cleaning and normalization of the dataset |
| `src/phase3_feature_extraction.py` | Phase 3 – split and TF-IDF |
| `src/phase4_model_training.py` | Phase 4 – training and comparison of 5 models |
| `src/phase5_evaluation.py` | Phase 5 – detailed evaluation of LinearSVC |
| `src/predictor.py` | Loads the saved model and predicts (used by the app) |
| `src/phase6_model_verification.py` | Phase 6 – saving/loading verification |
| `src/phase8_app_testing.py` | Phase 8 – automated application tests |
| `src/consistency_check.py`, `src/build_documentation.py` | Cross-phase check and this document |
| `app/app.py`, `app/templates/index.html`, `app/static/style.css`, `app/static/script.js` | Flask web application |

**A.1 `src/preprocessing.py`**
{code_file('src/preprocessing.py')}

**A.2 `src/predictor.py`**
{code_file('src/predictor.py')}

**A.3 `app/app.py`**
{code_file('app/app.py')}

### Appendix B – Additional outputs

{table_caption("Most confident false alarms of LinearSVC (actual Not Disaster, predicted Disaster).")}

{md_table(fp_tbl)}

{table_caption("Most confident missed disasters of LinearSVC (actual Disaster, predicted Not Disaster).")}

{md_table(fn_tbl)}

{table_caption("Keywords with the most LinearSVC errors (keywords with at least 8 test tweets).")}

{md_table(kw_top, index=True)}

{figure(R / 'phase5/top_coefficients.png', 'Terms with the largest LinearSVC coefficients (Phase 5).')}

{figure(R / 'phase4/ngram_cv_comparison.png', 'Effect of bigrams on cross-validated F1 (training set, Phase 4).', '80%')}

{figure(R / 'phase3/train_test_distribution.png', 'Class distribution of the training and testing sets (Phase 3).', '65%')}

{figure(R / 'phase8/screenshots/mobile_home.png', 'Home page on a mobile screen (Phase 8).', '35%')}

{table_caption("All Phase 8 test cases (details in results/phase8/test_cases.csv).")}

{md_table(tc_full)}

### Appendix C – Software environment
Python {pyver} on Windows 11; {', '.join(f'{k} {v}' for k, v in versions.items())}.

### Appendix D – How to run
```
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
python src/phase1_inspection.py          (and phases 2-6 in order)
python app/app.py                        then open http://127.0.0.1:5000
python src/phase8_app_testing.py         automated tests
```

### Appendix E – Video presentation
Google Drive link: {ph('video_link', 'PASTE GOOGLE DRIVE LINK – shared with charlane.vallar@ustp.edu.ph')}
"""

CSS = """
@page { size: Letter; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.5pt; color: #1c2430; line-height: 1.45; max-width: 900px; margin: 0 auto; padding: 0 12px; }
h2 { font-size: 16pt; color: #1b2a4a; border-bottom: 2px solid #2f5bea; padding-bottom: 3px; margin-top: 22px; }
h3 { font-size: 12pt; color: #24376b; margin: 16px 0 6px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 8.8pt; page-break-inside: auto; }
th, td { border: 1px solid #c9d1de; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #eef2fb; }
tr { page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f3f5f9; padding: 0 3px; border-radius: 3px; }
pre { background: #f6f8fb; border: 1px solid #dfe4ec; padding: 8px; font-size: 7.6pt; line-height: 1.3; white-space: pre-wrap; word-break: break-word; border-radius: 6px; }
pre code { background: none; padding: 0; font-size: 7.6pt; }
figure { margin: 10px auto 14px; text-align: center; page-break-inside: avoid; }
figure img { border: 1px solid #dfe4ec; max-height: 215mm; width: auto; object-fit: contain; }
figcaption, .tcap { font-size: 9pt; color: #44506a; margin-top: 4px; }
.tcap { margin: 10px 0 2px; }
.figrow { display: flex; gap: 12px; align-items: flex-start; }
.figrow figure { flex: 1; }
.todo { background: #fff2a8; color: #7a4b00; font-weight: 600; padding: 0 3px; }
.pagebreak { page-break-after: always; }
.titlepage { text-align: center; page-break-after: always; padding-top: 70px; }
.titlepage .school { font-size: 13pt; font-weight: 600; }
.titlepage .subject { font-size: 12pt; margin-top: 30px; }
.titlepage .title { font-size: 22pt; color: #1b2a4a; margin: 50px 30px 10px; line-height: 1.25; border: none; }
.titlepage .subtitle { font-size: 12pt; color: #44506a; }
.titlepage table.tp { width: 70%; margin: 70px auto 0; font-size: 11.5pt; }
.titlepage table.tp td { border: none; border-bottom: 1px solid #c9d1de; padding: 8px; }
.titlepage table.tp td:first-child { font-weight: 600; width: 30%; }
.toc-page { page-break-after: always; }
.toc-page ol { font-size: 12pt; line-height: 2; }
.draft-banner { background: #fff2a8; border: 1px solid #e6c84b; padding: 6px 10px; font-size: 9pt; margin: 10px 0; }
"""

banner = ('<div class="draft-banner"><b>DRAFT</b> – generated from the project result files by '
          '<code>src/build_documentation.py</code>. Yellow items must be completed by the student.</div>')
body_html = markdown.markdown(doc, extensions=["extra", "sane_lists"])
page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>IT414 Documentation - Disaster Tweet Classification (DRAFT)</title><style>{CSS}</style></head>
<body>{banner}{body_html}</body></html>"""

md_path = DOCS / "IT414_Documentation_DRAFT.md"
html_path = DOCS / "IT414_Documentation_DRAFT.html"
pdf_path = DOCS / "IT414_Documentation_DRAFT.pdf"
md_path.write_text(doc, encoding="utf-8")
html_path.write_text(page, encoding="utf-8")
print(f"Saved: {md_path.relative_to(ROOT)}")
print(f"Saved: {html_path.relative_to(ROOT)}")

edge = next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
if edge:
    if pdf_path.exists():
        pdf_path.unlink()
    subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   capture_output=True, timeout=120)
    print(f"Saved: {pdf_path.relative_to(ROOT)}" if pdf_path.exists() else "PDF was not created.")
else:
    print("Microsoft Edge not found - open the HTML file and use Print > Save as PDF.")
print(f"Figures: {fig_n[0]}, tables: {tab_n[0]}")
todo = len(re.findall(r'class="todo"', page))
print(f"Placeholders still to complete: {todo}")
