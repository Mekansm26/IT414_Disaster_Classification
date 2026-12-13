"""
PACKAGE SUBMISSION - builds the final project folder and ZIP, then checks them.
IT414 Final Project: Disaster Tweet Classification

Nothing in the project is modified. Files are COPIED to a separate folder:
    <Desktop>/IT414_Submission/

Usage (from the project root):
    python src/package_submission.py                              # draft package (generic names)
    python src/package_submission.py --section IT4A --family DelaCruz
        -> also adds submission_files/ with the USTEP file names:
           IT4A-DelaCruz-DisasterTweets.csv, IT4A-DelaCruz-ProcessedDataset.csv,
           IT4A-DelaCruz-MLModel.ipynb, IT4A-DelaCruz-Documentation.pdf
           and names the ZIP IT4A-DelaCruz-DisasterTweetClassifier.zip

Checks performed:
  1. every required file exists
  2. every packaged file is byte-identical to the project file (SHA-256)
  3. ZIP integrity (CRC test) and file count
  4. the ZIP is extracted to a temporary folder and tested: models load, predictions equal the
     Phase 5 results, the Flask API answers correctly
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.name

ap = argparse.ArgumentParser()
ap.add_argument("--section", help="e.g. IT4A")
ap.add_argument("--family", help="family name without spaces, e.g. DelaCruz")
ap.add_argument("--out", default=str(ROOT.parent / "IT414_Submission"))
args = ap.parse_args()
named = bool(args.section and args.family)
prefix = f"{args.section}-{args.family}" if named else None
OUT = Path(args.out)

INCLUDE_DIRS = ["app", "dataset", "docs", "models", "notebooks", "results", "src"]
INCLUDE_FILES = ["README.md", "requirements.txt"]
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".venv", "venv", ".git"}
EXCLUDE_SUFFIX = {".pyc"}

REQUIRED = {
    "Original dataset": "dataset/tweets.csv",
    "Preprocessed dataset": "dataset/processed_tweets.csv",
    "Train/test split": "dataset/splits/train.csv",
    "Train/test split (test)": "dataset/splits/test.csv",
    "ML notebook": "notebooks/disaster_classification.ipynb",
    "Shared preprocessing": "src/preprocessing.py",
    "Phase 1 script": "src/phase1_inspection.py",
    "Phase 2 script": "src/phase2_preprocessing.py",
    "Phase 3 script": "src/phase3_feature_extraction.py",
    "Phase 4 script": "src/phase4_model_training.py",
    "Phase 5 script": "src/phase5_evaluation.py",
    "Phase 6 script": "src/phase6_model_verification.py",
    "Phase 8 script": "src/phase8_app_testing.py",
    "Predictor": "src/predictor.py",
    "Best model": "models/best_model.pkl",
    "TF-IDF vectorizer": "models/tfidf_vectorizer.pkl",
    "Best model info": "models/best_model_info.json",
    "Flask app": "app/app.py",
    "HTML template": "app/templates/index.html",
    "CSS": "app/static/style.css",
    "JavaScript": "app/static/script.js",
    "Dependencies": "requirements.txt",
    "README": "README.md",
    "Documentation (PDF)": "docs/IT414_Documentation_DRAFT.pdf",
    "Submission checklist": "docs/SUBMISSION_CHECKLIST.md",
    "Consistency report": "docs/consistency_check.md",
    "Model comparison table": "results/phase4/model_comparison.csv",
    "Confusion matrices": "results/phase4/confusion_matrices/all_confusion_matrices.png",
    "Evaluation report": "results/phase5/phase5_evaluation_report.md",
    "Verification report": "results/phase6/phase6_verification_report.md",
    "Test cases": "results/phase8/test_cases.csv",
    "API test results": "results/phase8/api_test_results.csv",
    "Test report": "results/phase8/test_results.md",
    "Testing summary chart": "results/phase8/testing_summary.png",
}

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_files():
    files = [ROOT / f for f in INCLUDE_FILES]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not (set(p.relative_to(ROOT).parts) & EXCLUDE_PARTS) \
                    and p.suffix not in EXCLUDE_SUFFIX:
                files.append(p)
    return files


print("=" * 70)
print(f"PACKAGING {PROJECT}  ->  {OUT}")
print("=" * 70)

# 1. Required files
missing = [f"{k} ({v})" for k, v in REQUIRED.items() if not (ROOT / v).exists()]
check(f"All {len(REQUIRED)} required files exist in the project", not missing, f"missing: {missing or 'none'}")
if missing:
    sys.exit("Stopping: required files are missing.")

# 2. Copy to a clean folder
files = project_files()
src_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files}
OUT.mkdir(parents=True, exist_ok=True)
folder = OUT / PROJECT
if folder.exists():
    shutil.rmtree(folder)
for p in files:
    dest = folder / p.relative_to(ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest)

extra = {}
if named:
    sub = folder / "submission_files"
    sub.mkdir()
    extra = {
        f"{prefix}-DisasterTweets.csv": "dataset/tweets.csv",
        f"{prefix}-ProcessedDataset.csv": "dataset/processed_tweets.csv",
        f"{prefix}-MLModel.ipynb": "notebooks/disaster_classification.ipynb",
        f"{prefix}-Documentation.pdf": "docs/IT414_Documentation_DRAFT.pdf",
    }
    for name, rel in extra.items():
        shutil.copy2(ROOT / rel, sub / name)

# Manifest
manifest_lines = [f"{PROJECT} - package manifest", f"Created: {time.strftime('%Y-%m-%d %H:%M')}",
                  f"Files: {len(src_hashes)}", "", "SHA-256  size  path"]
for rel, h in src_hashes.items():
    manifest_lines.append(f"{h}  {(ROOT / rel).stat().st_size:>10,}  {rel}")
if extra:
    manifest_lines += ["", "submission_files/ (copies with USTEP names):"]
    manifest_lines += [f"  {k}  <- {v}" for k, v in extra.items()]
(folder / "PACKAGE_MANIFEST.txt").write_text("\n".join(manifest_lines), encoding="utf-8")

# Copied files identical
copied_ok = all(sha(folder / rel) == h for rel, h in src_hashes.items())
check(f"{len(src_hashes)} files copied byte-identical (SHA-256)", copied_ok)
excluded = [str(p.relative_to(ROOT)) for d in INCLUDE_DIRS for p in (ROOT / d).rglob("*")
            if p.is_file() and (set(p.relative_to(ROOT).parts) & EXCLUDE_PARTS or p.suffix in EXCLUDE_SUFFIX)]
print(f"       excluded cache files: {len(excluded)} (__pycache__ / .pyc / checkpoints)")

# 3. ZIP
zip_name = f"{prefix}-DisasterTweetClassifier.zip" if named else "IT414-DisasterTweetClassifier_DRAFT.zip"
zip_path = OUT / zip_name
if zip_path.exists():
    zip_path.unlink()
all_files = [p for p in sorted(folder.rglob("*")) if p.is_file()]
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in all_files:
        z.write(p, Path(PROJECT) / p.relative_to(folder))
with zipfile.ZipFile(zip_path) as z:
    bad = z.testzip()
    n_zip = len(z.namelist())
check("ZIP integrity test (CRC)", bad is None, f"{zip_name}, {n_zip} files, "
      f"{zip_path.stat().st_size / 1e6:.1f} MB (folder {sum(p.stat().st_size for p in all_files) / 1e6:.1f} MB)")
check("ZIP contains every packaged file", n_zip == len(all_files), f"{n_zip} / {len(all_files)}")

# 4. Functional test of the EXTRACTED package
tmp = Path(tempfile.mkdtemp(prefix="it414_pkgtest_"))
try:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    X = tmp / PROJECT
    ext_ok = all(sha(X / rel) == h for rel, h in src_hashes.items())
    check("Extracted files identical to the project", ext_ok)

    sys.path.insert(0, str(X / "src"))
    sys.path.insert(0, str(X / "app"))
    import joblib
    import numpy as np
    import pandas as pd
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model = joblib.load(X / "models/best_model.pkl")
        joblib.load(X / "models/tfidf_vectorizer.pkl")
        feat = joblib.load(X / "models/tfidf_features.joblib")
    vw = [x for x in w if "InconsistentVersion" in x.category.__name__]
    check("Extracted models load without version warnings", not vw, f"{len(vw)} warnings")
    p5 = pd.read_csv(X / "results/phase5/test_predictions_linear_svc.csv", encoding="utf-8-sig")
    same = (model.predict(feat["X_test"]) == p5["predicted"].to_numpy()).all()
    check("Extracted best model reproduces all 2,156 Phase 5 predictions", same)

    import logging
    import app as app_module
    logging.getLogger("disaster-app").setLevel(logging.WARNING)
    c = app_module.app.test_client()
    r1 = c.post("/api/predict", json={"text": "Train derailed near the station, several passengers injured"}).get_json()
    r2 = c.post("/api/predict", json={"text": "My exam today was a total disaster lol"}).get_json()
    r3 = c.post("/api/predict", json={"text": ""})
    loaded_from = Path(app_module.__file__).resolve()
    check("Flask app runs from the extracted package", str(loaded_from).startswith(str(tmp.resolve())),
          str(loaded_from.relative_to(tmp.resolve())))
    check("Extracted API: disaster / not disaster / empty input",
          r1["label_name"] == "Disaster" and r2["label_name"] == "Not Disaster" and r3.status_code == 400,
          f"{r1['label_name']} ({r1['decision_score']}), {r2['label_name']} ({r2['decision_score']}), HTTP {r3.status_code}")
finally:
    for mod in ["app", "predictor", "preprocessing"]:
        sys.modules.pop(mod, None)
    shutil.rmtree(tmp, ignore_errors=True)

# 5. Project unchanged
after = {rel: sha(ROOT / rel) for rel in src_hashes}
check("Project files unchanged by packaging", after == src_hashes)

n_pass = sum(ok for _, ok, _ in checks)
summary = {"package_folder": str(folder), "zip": str(zip_path), "zip_mb": round(zip_path.stat().st_size / 1e6, 1),
           "files": len(src_hashes), "named": named, "checks_passed": f"{n_pass}/{len(checks)}",
           "checks": [{"check": n, "ok": ok, "detail": d} for n, ok, d in checks]}
(OUT / "package_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\n{n_pass} / {len(checks)} package checks passed")
print(f"Folder: {folder}\nZIP:    {zip_path}")
if not named:
    print("DRAFT package: run again with --section and --family to add the USTEP-named files.")
sys.exit(0 if n_pass == len(checks) else 1)
