# Disaster Tweet Classification Using Natural Language Processing and Machine Learning

**IT414 – IT Elective 3 · Final Project** (Text Classification and Machine Learning System Integration)

A complete text classification system that decides whether a tweet is about a **real disaster**
(label `1`) or **not** (label `0`). The project covers the full pipeline: dataset inspection, cleaning,
text normalization, TF-IDF feature extraction, training and comparing five machine learning algorithms,
evaluation, and integration of the best model (LinearSVC) into a Flask web application with an API.

---

## Objectives

**General:** develop and evaluate a machine learning system that classifies tweets as disaster-related or
not, and integrate the best model into a working web application through an API.

**Specific:**
1. Acquire and explore a labelled tweet dataset with at least 5,000 records.
2. Clean the data and apply text normalization (lowercasing, URL/mention removal, contraction expansion,
   tokenization, stopword removal, lemmatization).
3. Extract TF-IDF features (unigrams + bigrams) without data leakage.
4. Train and compare Logistic Regression, Multinomial Naive Bayes, Support Vector Machine (LinearSVC),
   Random Forest and Decision Tree on the same train/test split.
5. Evaluate with accuracy, precision, recall, F1-score and confusion matrices; justify the best model.
6. Serve the best model through a Flask API and web page with input validation and error handling.
7. Test the application (functional, API, ML integration, UI, performance).

## Dataset

- **Name:** *Disaster Tweets* – "Real or Not? NLP with Disaster Tweets challenge add-on"
- **Author:** Viktor S (Kaggle username **vstepanenko**)
- **URL:** https://www.kaggle.com/datasets/vstepanenko/disaster-tweets
- **Version:** 3 (last updated 12 November 2020) – same file size (1,615,005 bytes) as `dataset/tweets.csv`
- **License:** CC0: Public Domain (as reported by Kaggle's dataset information)
- **Origin:** add-on to the data of Kaggle's *Natural Language Processing with Disaster Tweets*
  competition; tweets collected on 14 January 2020 and classified manually.
- **File:** `dataset/tweets.csv` – 11,370 records, 5 columns (`id`, `keyword`, `location`, `text`, `target`)
- **Labels:** `target` = 1 Disaster (2,114 = 18.59%), 0 Not Disaster (9,256 = 81.41%) – imbalanced
- **Citation:** Viktor S (vstepanenko). (2020). *Disaster Tweets* (Version 3) [Data set]. Kaggle.
  https://www.kaggle.com/datasets/vstepanenko/disaster-tweets. License: CC0: Public Domain.

The original file is never modified. The cleaned version is `dataset/processed_tweets.csv` (10,779 records).

## Technologies

| Purpose | Tools |
|---|---|
| Language | Python 3 (developed with Python 3.13 on Windows 11, Anaconda) |
| Data handling | pandas, NumPy |
| NLP | NLTK (TweetTokenizer, stopwords, WordNet lemmatizer) |
| Machine learning | scikit-learn (TfidfVectorizer, LogisticRegression, MultinomialNB, LinearSVC, RandomForestClassifier, DecisionTreeClassifier) |
| Charts | Matplotlib, Seaborn |
| Model saving | joblib |
| Web application | Flask (backend API), HTML, CSS, JavaScript (frontend) |
| Testing | requests, websocket-client + headless Microsoft Edge |
| Documentation | markdown, tabulate, Microsoft Edge (PDF printing) |
| Notebook | Jupyter |

## Folder structure

```
IT414_Disaster_Classification/
├── dataset/
│   ├── tweets.csv                  original Kaggle dataset (unchanged)
│   ├── processed_tweets.csv        cleaned dataset (Phase 2)
│   └── splits/train.csv, test.csv  80/20 stratified split (Phase 3)
├── notebooks/
│   └── disaster_classification.ipynb   walkthrough of the whole workflow
├── src/
│   ├── preprocessing.py            shared text normalization (training AND app)
│   ├── predictor.py                loads the saved model and predicts (used by the app)
│   ├── phase1_inspection.py        Phase 1 – dataset inspection
│   ├── phase2_preprocessing.py     Phase 2 – cleaning and normalization
│   ├── phase3_feature_extraction.py Phase 3 – split + TF-IDF
│   ├── phase4_model_training.py    Phase 4 – train and compare 5 models
│   ├── phase5_evaluation.py        Phase 5 – detailed evaluation of LinearSVC
│   ├── phase6_model_verification.py Phase 6 – saving/loading verification
│   ├── phase8_app_testing.py       Phase 8 – automated application tests
│   ├── consistency_check.py        cross-phase consistency check
│   └── build_documentation.py      builds the documentation (MD/HTML/PDF)
├── models/
│   ├── best_model.pkl              selected model (LinearSVC)
│   ├── tfidf_vectorizer.pkl        fitted TF-IDF vectorizer
│   ├── best_model_info.json        model name, labels, test metrics
│   ├── linear_svc.pkl, logistic_regression.pkl, multinomial_naive_bayes.pkl,
│   │   random_forest.pkl, decision_tree.pkl   all five trained models
│   └── tfidf_features.joblib       train/test TF-IDF matrices
├── app/
│   ├── app.py                      Flask application and API
│   ├── templates/index.html
│   └── static/style.css, script.js
├── results/phase1 … phase8/        outputs, charts, reports, screenshots
├── docs/                           documentation draft, checklist, consistency check
├── requirements.txt
└── README.md
```

(Phase 7 – building the Flask app – has no separate results folder; it is verified in Phases 6 and 8.)

## Installation (Windows 11, VS Code)

1. Open the `IT414_Disaster_Classification` folder in VS Code and open a terminal (**Terminal → New Terminal**).
2. Optional but recommended – create a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the packages:
   ```powershell
   pip install -r requirements.txt
   ```
4. Download the NLTK data (one time only):
   ```powershell
   python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
   ```

> **Version note:** the saved models (`models/*.pkl`) were created with **scikit-learn 1.7.2**, so
> `requirements.txt` pins exactly that version (`scikit-learn==1.7.2`). If scikit-learn is already installed
> in your environment with another version, `pip install -r requirements.txt` will replace it with 1.7.2 –
> use a virtual environment (step 2) if you need to keep your other version.

Run every command from the project root folder.

## Run the web application

```powershell
python app/app.py
```

Open **http://127.0.0.1:5000**, type a tweet and click **Classify Tweet** (or press Ctrl + Enter).
Stop the server with **Ctrl + C**.

API example:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d "{\"text\": \"Flash flood warning, residents told to evacuate\"}"
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web page |
| `/api/predict` | POST | `{"text": "..."}` → `label`, `label_name`, `decision_score`, `clean_text`, `known_terms` |
| `/api/health` | GET | Model status |

Invalid input (empty, non-text, over 1,000 characters, nothing left after cleaning, wrong JSON) returns
HTTP 400 with a JSON error message.

## Run the project phases

> ⚠️ Running a phase script **regenerates** its outputs in `results/` (and Phases 2–4 regenerate the
> processed dataset, split, vectorizer and models). Because every script uses `random_state=42`, the
> results are reproducible, but only re-run phases if you intend to.

| Phase | Command | Time (approx.) | Main outputs |
|---|---|---|---|
| 1 – Dataset inspection | `python src/phase1_inspection.py` | seconds | `results/phase1/` |
| 2 – Data preparation & normalization | `python src/phase2_preprocessing.py` | seconds | `dataset/processed_tweets.csv`, `results/phase2/` |
| 3 – TF-IDF & train/test split | `python src/phase3_feature_extraction.py` | seconds | `models/tfidf_vectorizer.pkl`, `dataset/splits/`, `results/phase3/` |
| 4 – Model training & comparison | `python src/phase4_model_training.py` | ~7 minutes | `models/*.pkl`, `results/phase4/` |
| 5 – Evaluation | `python src/phase5_evaluation.py` | ~25 s | `results/phase5/` |
| 6 – Saving/loading verification | `python src/phase6_model_verification.py` | ~15 s | `results/phase6/` |
| 7 – Web application | `python app/app.py` | – | http://127.0.0.1:5000 |
| 8 – Application testing | `python src/phase8_app_testing.py` | ~70 s | `results/phase8/` |

Extra tools:

```powershell
python src/consistency_check.py     # checks that values agree across all phases -> docs/consistency_check.md
python src/build_documentation.py   # builds docs/IT414_Documentation_DRAFT (.md, .html, .pdf)
python src/predictor.py "Earthquake hits the city, buildings collapsed"   # quick command-line prediction
```

Notebook: `jupyter notebook notebooks/disaster_classification.ipynb` (or open it in VS Code).
It reuses the saved data and models and only retrains models **in memory** in one clearly marked section;
it never overwrites project files.

## Testing

`python src/phase8_app_testing.py` starts the app on port 5055, runs all tests and stops it. Close other
apps using port 5055 first. Results (Phase 8): **65 / 65 test cases passed**

| Category | Tests | What is tested |
|---|---|---|
| Functional | 10 | page load, character counter, examples, both predictions, result details, Clear, panels |
| API | 34 | all endpoints, invalid input, invalid JSON, wrong methods, unknown routes, 10 tweet formats |
| ML integration | 8 | saved model/vectorizer/preprocessing are used, predictions match evaluation, no hardcoded rules |
| UI | 8 | desktop and mobile layout, error messages, loading state, result styles |
| Performance | 5 | startup time, response time, consecutive and concurrent requests |

Browser tests use headless **Microsoft Edge** (included with Windows 11).

## Model performance

Test set: 2,156 tweets (378 Disaster, 1,778 Not Disaster). Precision, recall and F1 are for the
**Disaster** class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Support Vector Machine (LinearSVC)** – selected | 85.30% | 56.56% | 69.58% | **62.40%** |
| Logistic Regression | 84.32% | 54.02% | 71.16% | 61.42% |
| Multinomial Naive Bayes | 88.50% | 78.26% | 47.62% | 59.21% |
| Random Forest | 87.94% | 83.91% | 38.62% | 52.90% |
| Decision Tree | 81.26% | 47.15% | 56.88% | 51.56% |

LinearSVC confusion matrix: TP 263, FN 115, FP 202, TN 1,576.
**Why F1 and not accuracy:** always predicting "Not Disaster" already gives 82.47% accuracy but finds no
disasters. Naive Bayes and Random Forest have higher accuracy than LinearSVC but miss many more disasters.
LinearSVC has the highest F1 and the highest cross-validated F1 on the training set; its lead over Logistic
Regression is small (not statistically certain).

## Limitations and notes

- **Moderate performance:** F1 62.40%; 115 of 378 test disasters are missed and 202 false alarms are raised.
- **English only:** a Filipino earthquake tweet was predicted *Not Disaster* (Phase 8, FMT-10).
- **Some clear disaster tweets are misclassified**, especially with negations, e.g. *"It's not safe, the
  bridge collapsed…"* → Not Disaster (FMT-05).
- **Bag-of-words:** TF-IDF ignores context, so sarcasm and figurative language ("this album is fire") are hard.
- **Label noise** in the dataset and **time-specific vocabulary** from January 2020 news.
- **No probability:** LinearSVC returns a decision score (distance from the boundary), not a percentage.
- **scikit-learn version:** the saved `.pkl` models were created with scikit-learn 1.7.2, which is pinned in
  `requirements.txt`. With a different version, loading them shows an `InconsistentVersionWarning`
  (scikit-learn does not guarantee compatibility between versions). Install the pinned version, or re-run
  Phases 3–4 to recreate the models with your version.
- **Development server:** `python app/app.py` uses Flask's development server, intended for local use.
- The dataset contains real tweets, some with offensive language.

## Documentation

- `docs/IT414_Documentation_DRAFT.pdf` – project documentation draft (14 sections)
- `docs/SUBMISSION_CHECKLIST.md` – required files and remaining steps
- `docs/consistency_check.md` – cross-phase consistency check
