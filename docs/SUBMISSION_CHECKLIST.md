# IT414 Final Project – Requirements and Submission Checklist

Prepared from the official *IT414 Final Project Guidelines and Rubric* and the actual project files.
Status: ✅ done · ⚠️ needs your action/decision · ❌ not started

## 1. Documentation sections (Guideline IV) – `docs/IT414_Documentation_DRAFT.pdf`

| # | Required section | Where in the draft | Status |
|---|---|---|---|
| 1 | Title Page (title, student, section, subject, instructor) | Title page | ⚠️ student (Harry Fernandez) and section (IT4R10) filled – instructor name still needed |
| 2 | Introduction (background, problem, purpose, significance) | §2 | ✅ |
| 3 | Project Objectives (general, specific) | §3 | ✅ |
| 4 | Dataset Description (source, URL, records, attributes, labels, samples, distribution) | §4, Tables 1–3, Figs 1–2 | ⚠️ confirm licence on Kaggle page; uniqueness not yet confirmed |
| 5 | Data Preparation | §5, Table 4, Figs 3–4 | ✅ |
| 6 | Text Normalization (techniques, code, explanations, outputs) | §6, Tables 5–6, Fig 5, App. A.1 | ✅ |
| 7 | Feature Extraction | §7, Tables 7–9, Fig 6 | ✅ |
| 8 | Model Development | §8, Tables 10–11 | ✅ |
| 9 | Results and Performance Evaluation | §9, Tables 12–16, Figs 7–11 | ✅ |
| 10 | Best Model Selection | §10 | ✅ |
| 11 | System Integration (+ Application Testing, §11.6) | §11, Figs 12–19, Tables 17–23 | ✅ |
| 12 | Conclusion (findings, limitations, recommendations) | §12 | ✅ |
| 13 | References | §13 | ⚠️ decide on AI-assistance acknowledgement |
| 14 | Appendices (code, extra outputs, video link) | §14 A–E | ⚠️ video link |

## 2. Remaining placeholders in the documentation (5, shown in yellow)

Filled: student name **Harry Fernandez**, section **IT4R10**, filenames **IT4R10-Fernandez-…**.

| # | Placeholder | Where | Who provides it |
|---|---|---|---|
| 1 | `[INSTRUCTOR NAME]` | Title page | you |
| 2 | `[open the Kaggle page once and confirm the license shown there]` | §4.1 | you (manual check) |
| 3 | `[Confirm on USTEP that no other student already submitted this dataset.]` | §4.5 | you / instructor |
| 4 | AI-assistance acknowledgement (keep, edit or delete) | §13 | your decision |
| 5 | `[PASTE GOOGLE DRIVE LINK …]` | Appendix E | you (after the video) |

How to fill 1 and 5: edit `PLACEHOLDERS` at the top of `src/build_documentation.py`
(`instructor`, `video_link`) and run `python src/build_documentation.py`.
Items 2–4 are sentences in that same file: search for them, replace or delete them, and rebuild.

## 3. Dataset citation – verification status

Checked on 13 Dec 2026 through Kaggle's public dataset API (`/api/v1/datasets/view/vstepanenko/disaster-tweets`):

| Item | Value | Status |
|---|---|---|
| Title | Disaster Tweets – "Real or Not? NLP with Disaster Tweets challenge add-on" | ✅ verified (API) |
| Author | Viktor S, username vstepanenko | ✅ verified (API) |
| URL | https://www.kaggle.com/datasets/vstepanenko/disaster-tweets | ✅ page exists |
| Version | 3, last updated 2020-11-12 | ✅ verified (API) |
| File identity | Kaggle reports 1,615,005 bytes = size of `dataset/tweets.csv` | ✅ matches |
| Licence | CC0: Public Domain | ⚠️ reported by the API – **confirm visually on the Kaggle page** |
| Uniqueness among students | – | ⚠️ **NOT confirmed – ask your instructor / check USTEP** |

Citation used: Viktor S (vstepanenko). (2020). *Disaster Tweets* (Version 3) [Data set]. Kaggle.
https://www.kaggle.com/datasets/vstepanenko/disaster-tweets. License: CC0: Public Domain.

## 4. Submission files (Guideline VI)

| Required file | Project file | USTEP filename | Status |
|---|---|---|---|
| Original dataset | `dataset/tweets.csv` (11,370 records, unchanged) | `IT4R10-Fernandez-DisasterTweets.csv` | ✅ named in package |
| Preprocessed dataset | `dataset/processed_tweets.csv` (10,779 records) | `IT4R10-Fernandez-ProcessedDataset.csv` | ✅ named in package |
| ML source code | `notebooks/disaster_classification.ipynb` (executed, 0 errors) + `src/*.py` | `IT4R10-Fernandez-MLModel.ipynb` | ✅ named in package |
| Trained model + feature extraction | `models/best_model.pkl`, `tfidf_vectorizer.pkl`, `best_model_info.json` (+ 4 other models) | inside ZIP | ✅ |
| System source code + dependencies | `app/`, `src/predictor.py`, `src/preprocessing.py`, `requirements.txt`, `README.md` | inside ZIP | ✅ |
| Documentation (PDF) | `docs/IT414_Documentation_DRAFT.pdf` (47 pages) | `IT4R10-Fernandez-Documentation.pdf` | ⚠️ named; 5 placeholders remain |
| Video presentation | – | `IT4R10-Fernandez-VideoPresentation.mp4` + Drive link | ❌ not started |
| Complete compilation | `IT414_Submission/IT4R10-Fernandez-DisasterTweetClassifier.zip` | `IT4R10-Fernandez-DisasterTweetClassifier.zip` | ⚠️ built – rebuild after the last placeholders |

Video requirements: max 120 seconds; Google Drive link at the end of the documentation; viewing access for
**charlane.vallar@ustp.edu.ph**; link must work.

## 5. Package (built by `src/package_submission.py`)

- Location: `Desktop/IT414_Submission/` (separate from the project, so the ZIP never contains itself)
- Contents: project folder copy + ZIP + `package_check.json`; inside: `PACKAGE_MANIFEST.txt` (SHA-256 of every file)
- Draft result: **10 / 10 package checks passed** – all 34 required files present; every file byte-identical;
  ZIP CRC test OK; the ZIP was extracted and tested: models load with no version warnings, all 2,156 Phase 5
  predictions reproduced, Flask API answers correctly; project unchanged.
- Size: ZIP ≈ 30 MB (folder ≈ 102 MB). `models/random_forest.pkl` alone is 87 MB uncompressed.
  ⚠️ If USTEP has an upload size limit below this, ask your instructor; Random Forest is not the selected
  model and could be left out (the README explains how to recreate it), but do not remove it without deciding.
- Final build with your names (adds `submission_files/` with the USTEP filenames):
  `python src/package_submission.py --section IT4A --family DelaCruz` (use your own values)

## 6. Rubric coverage (Guideline VII)

| Category (points) | Evidence |
|---|---|
| Dataset Acquisition (10) | 11,370 records; text + labels; citation verified – ⚠️ uniqueness pending |
| Data Preparation & Normalization (15) | Phase 1–2 outputs, Tables 1–6, Figs 1–5, notebook §1–2 |
| Feature Extraction (10) | TF-IDF (1,2), fit on train only, leakage evidence (§7.4), notebook §4 |
| ML Model Development (15) | 5 algorithms, same split, sample predictions; notebook §5 reproduces training |
| Performance Evaluation (15) | accuracy/precision/recall/F1, confusion matrices, comparison, CV, bootstrap |
| System & API Integration (20) | Flask API, actual model, same preprocessing, validation, 65/65 tests |
| Documentation (10) | draft complete except personal placeholders |
| Video (5) | ❌ not started |

## 7. Flags

| # | Issue | Status |
|---|---|---|
| 1 | requirements.txt incomplete | ✅ resolved – 4 packages added, `scikit-learn==1.7.2` pinned, clean-venv tested |
| 2 | README.md missing | ✅ resolved |
| 3 | No .ipynb notebook | ✅ resolved – executed, reproduces all results, changes no files |
| 4 | 147 vs 149 duplicates wording | ✅ not an error – explained in documentation §5.2 |
| 5 | Two charts not at `results/` root as in the original plan | ⚠️ optional – your decision (no change made) |
| 6 | Dataset licence / author | ✅ author and licence verified via Kaggle API; ⚠️ visual licence confirmation still recommended |
| 7 | Training times vary between runs | ✅ stated in documentation |
| 8 | AI-assistance acknowledgement | ⚠️ your decision (draft sentence in §13) |
| 9 | ZIP size (≈30 MB, Random Forest 87 MB) vs possible USTEP upload limit | ⚠️ check the limit |

## 8. Integrity status (13 Dec 2026)

- Consistency check: 25 OK, 1 note (Flag 4) – `docs/consistency_check.md`
- Phase 6: 23/23 · Phase 8: 65/65
- Name/section update (13 Dec 2026): `app/templates/index.html` and `app/static/style.css` now show
  "Harry Fernandez · IT4R10" (header and footer). Phase 8 was re-run on purpose to refresh the screenshots:
  65/65 passed; its performance numbers and screenshots in `results/phase8/` are from this run, and the
  documentation reads them automatically. Model, API, prediction logic, datasets and Phases 1–7 results unchanged.
- Package: 10/10 checks passed

## 9. Your remaining personal tasks

1. Confirm dataset **uniqueness** with your instructor / on USTEP.
2. Open the Kaggle page and **confirm the licence** (CC0: Public Domain).
3. Decide on the **AI-assistance acknowledgement** (Flag 8) and optional Flag 5.
4. Provide the **instructor name** → `PLACEHOLDERS["instructor"]` → `python src/build_documentation.py` (name and section done).
5. Check the **USTEP upload size limit** (ZIP ≈ 30 MB).
6. Record the **≤ 2-minute video**, upload to Google Drive, share with charlane.vallar@ustp.edu.ph, test the link,
   add it to `PLACEHOLDERS["video_link"]`, rebuild the documentation.
7. Review the PDF yourself (you must be able to defend every part).
8. Rebuild the final package after the last placeholders: `python src/package_submission.py --section IT4R10 --family Fernandez`.
9. Upload to USTEP: dataset CSV(s), notebook, documentation PDF and the ZIP, as the activity requires.
