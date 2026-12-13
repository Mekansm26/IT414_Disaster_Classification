"""
CROSS-PHASE CONSISTENCY CHECK (documentation support)
IT414 Final Project: Disaster Tweet Classification

Reads the saved outputs of Phases 1-8 and checks that the same facts have the same
values everywhere. It changes nothing. Problems are reported, not fixed.

Run from the project root folder:
    python src/consistency_check.py
Output: docs/consistency_check.md
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

rows = []


def check(area, item, values, ok, note=""):
    rows.append({"Area": area, "Item": item, "Values found": values,
                 "Status": "OK" if ok else "FLAG", "Note": note})
    print(f"[{'OK  ' if ok else 'FLAG'}] {area}: {item} -> {values}" + (f"  ({note})" if note else ""))


def read(p):
    return (R / p).read_text(encoding="utf-8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- dataset counts
raw = pd.read_csv(ROOT / "dataset/tweets.csv", encoding="utf-8-sig")
proc = pd.read_csv(ROOT / "dataset/processed_tweets.csv", encoding="utf-8-sig", keep_default_na=False)
train = pd.read_csv(ROOT / "dataset/splits/train.csv", encoding="utf-8-sig", keep_default_na=False)
test = pd.read_csv(ROOT / "dataset/splits/test.csv", encoding="utf-8-sig", keep_default_na=False)
p1, p2, p3 = read("phase1/phase1_output.txt"), read("phase2/phase2_output.txt"), read("phase3/phase3_output.txt")
split = json.loads(read("phase3/split_info.json"))

check("Dataset", "Original records", f"file {len(raw):,}; Phase 1 output says 11,370",
      len(raw) == 11370 and "11,370" in p1)
check("Dataset", "Original class counts", f"0: {(raw.target == 0).sum()}, 1: {(raw.target == 1).sum()}",
      (raw.target == 0).sum() == 9256 and (raw.target == 1).sum() == 2114 and "9256" in p1 and "2114" in p1)
check("Dataset", "Processed records", f"file {len(proc):,}; Phase 2 output; split_info {split['total_records']:,}",
      len(proc) == split["total_records"] and f"({len(proc):,} rows" in p2)
check("Dataset", "Train/test sizes", f"train.csv {len(train):,}, test.csv {len(test):,}; split_info "
      f"{split['train_records']:,}/{split['test_records']:,}",
      len(train) == split["train_records"] and len(test) == split["test_records"]
      and len(train) + len(test) == len(proc))
dup_phase1 = re.search(r"(\d+) repeated texts will be removed", p1).group(1)
exact_removed = int(re.search(r"conflicting labels: \d+ -> (\d+) rows removed", p2).group(1)) + \
    int(re.search(r"extra copies with the same label removed: (\d+)", p2).group(1))
check("Phase 1 vs 2", "Exact-duplicate rows removed",
      f"Phase 1 forecast: {dup_phase1}; Phase 2 actually removed: {exact_removed}",
      int(dup_phase1) == exact_removed,
      "Phase 1 counted extra copies (147). Phase 2 also removed the FIRST copy of the 2 texts "
      "with conflicting labels, so 149 rows. Wording difference, not an error - explain in documentation.")

# ---------------------------------------------------------------- features
feat = joblib.load(ROOT / "models/tfidf_features.joblib")
vec = joblib.load(ROOT / "models/tfidf_vectorizer.pkl")
check("Features", "Vocabulary size", f"vectorizer {len(vec.vocabulary_):,}; split_info {split['vocabulary_size']:,}; "
      f"X_train cols {feat['X_train'].shape[1]:,}",
      len(vec.vocabulary_) == split["vocabulary_size"] == feat["X_train"].shape[1] == 13221)
check("Features", "Split ids match saved feature matrices",
      f"train ids equal={np.array_equal(train.id.values, feat['id_train'])}, "
      f"test ids equal={np.array_equal(test.id.values, feat['id_test'])}",
      np.array_equal(train.id.values, feat["id_train"]) and np.array_equal(test.id.values, feat["id_test"]))

# ---------------------------------------------------------------- metrics
p4 = pd.read_csv(R / "phase4/model_comparison.csv", encoding="utf-8-sig", index_col="Model")
info = json.loads((ROOT / "models/best_model_info.json").read_text(encoding="utf-8"))
p5ci = pd.read_csv(R / "phase5/model_comparison_with_ci.csv", encoding="utf-8-sig", index_col=0)
p5cr = pd.read_csv(R / "phase5/classification_report.csv", encoding="utf-8-sig", index_col=0)
svc = info["best_model_name"]
for m in ["Accuracy", "Precision", "Recall", "F1-score"]:
    vals = [p4.loc[svc, m], info["test_metrics"][m], round(p5ci.loc[svc, m], 4)]
    check("Metrics", f"LinearSVC {m}", " / ".join(f"{v:.4f}" for v in vals) + " (Phase 4 CSV / model info / Phase 5)",
          len(set(vals)) == 1)
check("Metrics", "LinearSVC Disaster-class report vs Phase 4",
      f"P {p5cr.loc['Disaster', 'precision']:.4f}, R {p5cr.loc['Disaster', 'recall']:.4f}, "
      f"F1 {p5cr.loc['Disaster', 'f1-score']:.4f}",
      round(p5cr.loc["Disaster", "f1-score"], 4) == p4.loc[svc, "F1-score"])
all_match = all(round(p5ci.loc[n, m], 4) == p4.loc[n, m] for n in p4.index
                for m in ["Accuracy", "Precision", "Recall", "F1-score"])
check("Metrics", "All 5 models: Phase 4 vs Phase 5 recomputation", f"all equal = {all_match}", all_match)
check("Metrics", "Confusion matrix (LinearSVC)", f"TP {p4.loc[svc, 'TP']}, FP {p4.loc[svc, 'FP']}, "
      f"FN {p4.loc[svc, 'FN']}, TN {p4.loc[svc, 'TN']}; sum {p4.loc[svc, ['TP', 'FP', 'FN', 'TN']].sum()}",
      p4.loc[svc, ["TP", "FP", "FN", "TN"]].sum() == len(test))
check("Metrics", "Best model = highest F1", f"{p4['F1-score'].idxmax()} ({p4['F1-score'].max():.4f})",
      p4["F1-score"].idxmax() == svc)
preds4 = pd.read_csv(R / "phase4/test_predictions_all_models.csv", encoding="utf-8-sig")
preds5 = pd.read_csv(R / "phase5/test_predictions_linear_svc.csv", encoding="utf-8-sig")
check("Predictions", "Phase 4 vs Phase 5 LinearSVC test predictions",
      f"identical = {(preds4['LinearSVC'].values == preds5['predicted'].values).all()}",
      (preds4["LinearSVC"].values == preds5["predicted"].values).all())

# hand-written analysis must only use real numbers
analysis = read("phase4/model_analysis.md")
allowed = set()
for n in p4.index:
    for m in ["Accuracy", "Precision", "Recall", "F1-score", "CV F1 (train, 5-fold)", "Train accuracy"]:
        allowed.add(f"{p4.loc[n, m] * 100:.2f}")
cv = pd.read_csv(R / "phase4/cross_validation_ngram_comparison.csv", encoding="utf-8-sig")
for v in cv["CV F1 mean"]:
    allowed.add(f"{v * 100:.2f}")
allowed.add(f"{(1778 / 2156) * 100:.2f}")
found_pcts = set(re.findall(r"(\d+\.\d{2})%", analysis))
unknown = sorted(found_pcts - allowed)
check("Phase 4 analysis", "Every percentage in model_analysis.md exists in the result files",
      f"{len(found_pcts)} percentages checked; unmatched: {unknown or 'none'}", not unknown)

# ---------------------------------------------------------------- app + testing
manifest = json.loads(read("phase6/model_manifest.json"))
stale = [f for f, h in manifest["files"].items() if sha(ROOT / f) != h]
check("Phase 6", "Model manifest fingerprints match current files", f"changed since Phase 6: {stale or 'none'}",
      not stale)
tc = pd.read_csv(R / "phase8/test_cases.csv", encoding="utf-8-sig")
check("Phase 8", "Test cases", f"{(tc.Status == 'PASS').sum()} / {len(tc)} PASS", (tc.Status == "PASS").all())
fun09 = tc.loc[tc["Test ID"] == "FUN-09", "Actual Result"].iloc[0]
exp = ", ".join(f"{info['test_metrics'][k] * 100:.1f}%" for k in ["F1-score", "Recall", "Precision", "Accuracy"])
check("Phase 8", "Metrics shown in the web app", f"app: {fun09}; model info: {exp}", fun09 == exp)
perf = pd.read_csv(R / "phase8/performance_results.csv", encoding="utf-8-sig")
check("Phase 8", "Performance file present", f"{len(perf)} rows, errors {int(perf['errors'].sum())}",
      len(perf) == 2 and perf["errors"].sum() == 0)

# ---------------------------------------------------------------- dependencies & structure
reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
needed = {"pandas": "pandas", "numpy": "numpy", "scikit-learn": "sklearn", "nltk": "nltk",
          "matplotlib": "matplotlib", "seaborn": "seaborn", "flask": "flask", "joblib": "joblib",
          "requests": "requests (Phase 8)", "websocket-client": "websocket (Phase 8)",
          "tabulate": "pandas.to_markdown (Phases 3-6, 8)", "markdown": "build_documentation.py"}
missing = [k for k in needed if k not in reqs]
check("Submission", "requirements.txt lists every package the code imports",
      f"missing: {missing or 'none'}", not missing,
      "Proposed fix: add requests, websocket-client and tabulate to requirements.txt" if missing else "")
for name, path in [("README.md", ROOT / "README.md"),
                   ("ML notebook (.ipynb)", next((ROOT / "notebooks").glob("*.ipynb"), None)
                    if (ROOT / "notebooks").exists() else None)]:
    exists = path is not None and Path(path).exists()
    check("Submission", f"{name} present", "yes" if exists else "no", exists,
          "" if exists else ("Guidelines accept .py OR .ipynb; your plan listed a notebook" if "notebook" in name
                             else "Requested in your original project structure"))

readme_path = ROOT / "README.md"
if readme_path.exists():
    readme = readme_path.read_text(encoding="utf-8")
    expected = [f"{p4.loc[n, k] * 100:.2f}%" for n in p4.index for k in ["Accuracy", "Precision", "Recall", "F1-score"]]
    missing_vals = [v for v in expected if v not in readme]
    check("README", "README model table matches Phase 4 results (20 values)",
          f"missing/different: {missing_vals or 'none'}", not missing_vals)
    check("README", "README test result matches Phase 8",
          f"README says 65/65; test_cases.csv {(tc.Status == 'PASS').sum()}/{len(tc)}",
          f"{(tc.Status == 'PASS').sum()} / {len(tc)} test cases passed" in readme)

# ---------------------------------------------------------------- write
df = pd.DataFrame(rows)
flags = df[df.Status == "FLAG"]
md = ["# Cross-Phase Consistency Check", "",
      "Generated by `src/consistency_check.py`. Nothing was changed; flagged items need a decision.", "",
      f"**{(df.Status == 'OK').sum()} OK, {len(flags)} flagged.**", "",
      df.to_markdown(index=False)]
(DOCS / "consistency_check.md").write_text("\n".join(md), encoding="utf-8")
print(f"\n{(df.Status == 'OK').sum()} OK, {len(flags)} flagged -> docs/consistency_check.md")
