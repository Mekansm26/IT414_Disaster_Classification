
<div class="titlepage">
<p class="school">University of Science and Technology of Southern Philippines</p>
<p class="subject">IT414 – IT Elective 3<br>Final Project</p>
<h1 class="title">Disaster Tweet Classification Using Natural Language Processing and Machine Learning</h1>
<p class="subtitle">Text Classification and Machine Learning System Integration</p>
<table class="tp">
<tr><td>Student</td><td>Harry Fernandez</td></tr>
<tr><td>Section</td><td>IT4R10</td></tr>
<tr><td>Subject</td><td>IT414 – IT Elective 3</td></tr>
<tr><td>Instructor</td><td><span class="todo">[INSTRUCTOR NAME]</span></td></tr>
<tr><td>Date</td><td>December 2026</td></tr>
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
  <span class="todo">[open the Kaggle page once and confirm the license shown there]</span>
- **Origin:** an add-on to the data of Kaggle's *Natural Language Processing with Disaster Tweets*
  ("Real or Not?") competition, whose structure comes from the "Disasters on social media" dataset. The new
  tweets were collected on 14 January 2020 and classified manually; later versions corrected some labels.
  Topics include the Taal Volcano eruption in Batangas, Philippines, Australian bushfires and the downing of
  flight PS752 in Iran.
- **File used:** `tweets.csv` (11,370 records excluding the header, 5 columns). Submission name:
  IT4R10-Fernandez-DisasterTweets.csv
- **Note:** the dataset contains real tweets, some with offensive language.

### 4.2 Attributes
<p class="tcap"><b>Table 1.</b> Dataset attributes (from Phase 1 inspection of tweets.csv).</p>

| Attribute   | Type   | Description                                                                 |   Missing | Used in model       |
|:------------|:-------|:----------------------------------------------------------------------------|----------:|:--------------------|
| id          | int64  | Unique record number                                                        |         0 | No                  |
| keyword     | object | Disaster-related search keyword (219 unique, URL-encoded e.g. 'body%20bag') |         0 | No (reference only) |
| location    | object | User-entered location (free text)                                           |      3418 | No                  |
| text        | object | Tweet text - the INPUT FEATURE                                              |         0 | Yes                 |
| target      | int64  | Label - the TARGET: 1 = Disaster, 0 = Not Disaster                          |         0 | Yes (label)         |

### 4.3 Labels and class distribution
<p class="tcap"><b>Table 2.</b> Class distribution of the original dataset.</p>

| Label            | Records   | Percent   |
|:-----------------|:----------|:----------|
| 0 - Not Disaster | 9,256     | 81.41%    |
| 1 - Disaster     | 2,114     | 18.59%    |
| Total            | 11,370    | 100.00%   |

The dataset is **imbalanced**: there are 4.38 Not Disaster tweets for every Disaster tweet. A model that
always answers "Not Disaster" would already be 81.41% accurate while finding no disasters at all.
This is why precision, recall and F1-score are used in addition to accuracy (Section 9).

<figure><img src="../results/phase1/class_distribution.png" style="max-width:62%"><figcaption><b>Figure 1.</b> Class distribution of the original dataset (Phase 1).</figcaption></figure>

### 4.4 Sample records
<p class="tcap"><b>Table 3.</b> Sample records from tweets.csv.</p>

|   id | keyword   | location        | text                                                                                                                                         |   target |
|-----:|:----------|:----------------|:---------------------------------------------------------------------------------------------------------------------------------------------|---------:|
|    2 | ablaze    | New York City   | Arsonist sets cars ablaze at dealership https://t.co/gOQvyJbpVI                                                                              |        1 |
|    4 | ablaze    | (blank)         | "Lord Jesus, your love brings freedom and pardon. Fill me with your Holy Spirit and set my heart ablaze with your l… https://t.co/VlTznnPNi8 |        0 |
|    6 | ablaze    | London, England | Several houses have been set ablaze in Ngemsibaa village, Oku sub division in the North West Region of Cameroon by… https://t.co/99uHGAzxy2  |        1 |
|    8 | ablaze    | Accra, Ghana    | National Security Minister, Kan Dapaah's side chic has set the internet ablaze with her latest powerful video.… https://t.co/rhzOMQVSlj      |        0 |

The sample shows the main challenge: records 4 and 8 use "ablaze" figuratively and are labelled 0.
Keywords alone cannot decide the label: for example, "drowning" and "fear" appear mostly in
Not Disaster tweets while "sinkhole" and "thunderstorm" are mostly Disaster tweets (Figure 2).

<figure><img src="../results/phase1/top_keywords.png" style="max-width:100%"><figcaption><b>Figure 2.</b> Most frequent keywords in each class (Phase 1).</figcaption></figure>

### 4.5 Compliance with the dataset requirements
- At least 5,000 records: **11,370** – met.
- Text is the primary input: `text` column – met.
- Predefined labels: `target` (0/1) – met.
- Identifiable source: Kaggle URL above – met.
- Not the IMDb dataset – met. <span class="todo">[Confirm on USTEP that no other student already submitted this dataset.]</span>

## 5. Data Preparation

### 5.1 Exploration findings (Phase 1)
- 11,370 records, 5 columns, no missing `text` or `target`.
- `location` is missing in 3,418 records (30.06%); it is free text typed by users.
- 147 extra copies of repeated tweet texts; 2 repeated texts have **conflicting labels**
  (the same text labelled both 0 and 1).
- 48.0% of tweets contain a URL; many tweets are truncated by Twitter with "…".

<figure><img src="../results/phase1/text_length_distribution.png" style="max-width:100%"><figcaption><b>Figure 3.</b> Tweet length distribution by class (Phase 1).</figcaption></figure>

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

<p class="tcap"><b>Table 4.</b> Rows removed at each cleaning step (Phase 2).</p>

| Step                                                                                                  |   Rows removed | Rows remaining   |
|:------------------------------------------------------------------------------------------------------|---------------:|:-----------------|
| Original dataset                                                                                      |              0 | 11,370           |
| Remove missing / blank text or label                                                                  |              0 | 11,370           |
| Remove exact duplicate tweets (145 extra copies + 4 rows of 2 texts with conflicting labels)          |            149 | 11,221           |
| Remove tweets with no words after cleaning                                                            |              8 | 11,213           |
| Remove near-duplicates (identical after cleaning: 393 extra copies + 41 rows of 15 conflicting texts) |            434 | 10,779           |

*Consistency note:* Phase 1 counted **147** extra copies of repeated texts. Phase 2 removed
**149** rows at the exact-duplicate step because, for the 2 texts with
conflicting labels, the first copy was removed as well (145 + 4 = 149).

<figure><img src="../results/phase2/cleaning_steps.png" style="max-width:80%"><figcaption><b>Figure 4.</b> Rows remaining after each cleaning step (Phase 2).</figcaption></figure>

After cleaning, **10,779** tweets remain (Not Disaster 8,888 = 82.46%, Disaster 1,891 =
17.54%), still well above the 5,000-record minimum. The cleaned file is
`dataset/processed_tweets.csv` (submission name: IT4R10-Fernandez-ProcessedDataset.csv).

<div class="pagebreak"></div>

## 6. Text Normalization

All normalization is implemented once in `src/preprocessing.py` (function `clean_text`). The **same function**
is used for training and by the web application, so new tweets are processed exactly like the training data
(verified in Phases 6 and 8).

### 6.1 Techniques applied and excluded
<p class="tcap"><b>Table 5.</b> Normalization techniques, their purpose, and whether they were applied.</p>

| Technique                  | What it does                                                       | Purpose / justification                                                                                                             | Decision           |
|:---------------------------|:-------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:-------------------|
| HTML / Unicode fixing      | `&amp;` -> `&`, curly quotes -> plain, remove Twitter's '...' mark | Makes the same character look the same everywhere                                                                                   | Applied            |
| Lowercasing                | 'Fire' -> 'fire'                                                   | 'Fire' and 'fire' should be one feature                                                                                             | Applied            |
| URL removal                | remove `https://t.co/...`                                          | 48.0% of tweets contain random short links with no meaning                                                                          | Applied            |
| Mention removal            | remove `@username`                                                 | Account names do not describe an event                                                                                              | Applied            |
| Hashtag splitting          | `#earthquake` -> `earthquake`                                      | Keep the word, drop the symbol (hashtags are often key words)                                                                       | Applied            |
| Contraction expansion      | `can't` -> `can not`                                               | Makes negation an explicit word ('not')                                                                                             | Applied            |
| Noise removal              | numbers, punctuation, emojis                                       | Symbols add noise; numbers rarely generalise (dates, IDs)                                                                           | Applied            |
| Tokenization               | NLTK `TweetTokenizer`                                              | Splits text into words; designed for tweets                                                                                         | Applied            |
| Stopword removal           | NLTK English list minus 10 kept words                              | Removes very common words; KEEPS no/not/nor/up/down/out/off/over/under/against because they change meaning ('no fire', 'burn down') | Applied (modified) |
| Lemmatization              | WordNet, verb then noun: 'killed' -> 'kill', 'floods' -> 'flood'   | Groups word forms into real dictionary words                                                                                        | Applied            |
| Stemming                   | e.g. Porter stemmer                                                | Excluded: produces non-words ('disast') that are harder to read and explain; lemmatization does the same job                        | Excluded           |
| Spelling correction        | -                                                                  | Excluded: slow and risky on names, slang and hashtags                                                                               | Excluded           |
| Keyword / location columns | -                                                                  | Excluded as inputs: the web app only receives tweet text; location is 30% missing                                                   | Excluded           |

### 6.2 Step-by-step output on a real tweet (Phase 2)
```
original              : Fire Engulfs Ambulance Conveying Corpse of Catholic Priest’s Mother; #streetjournal https://t.co/gK6dAGKRrL
  html_unicode_fixed    : Fire Engulfs Ambulance Conveying Corpse of Catholic Priest's Mother; #streetjournal https://t.co/gK6dAGKRrL
  lowercased            : fire engulfs ambulance conveying corpse of catholic priest's mother; #streetjournal https://t.co/gk6dagkrrl
  urls_removed          : fire engulfs ambulance conveying corpse of catholic priest's mother; #streetjournal  
  mentions_removed      : fire engulfs ambulance conveying corpse of catholic priest's mother; #streetjournal  
  hashtags_split        : fire engulfs ambulance conveying corpse of catholic priest's mother;  streetjournal   
  contractions_expanded : fire engulfs ambulance conveying corpse of catholic priest mother;  streetjournal   
  noise_removed         : fire engulfs ambulance conveying corpse of catholic priest mother streetjournal
  tokens                : ['fire', 'engulfs', 'ambulance', 'conveying', 'corpse', 'of', 'catholic', 'priest', 'mother', 'streetjournal']
  no_stopwords          : ['fire', 'engulfs', 'ambulance', 'conveying', 'corpse', 'catholic', 'priest', 'mother', 'streetjournal']
  lemmatized            : ['fire', 'engulf', 'ambulance', 'convey', 'corpse', 'catholic', 'priest', 'mother', 'streetjournal']
  clean_text            : fire engulf ambulance convey corpse catholic priest mother streetjournal
```

### 6.3 Before and after examples
<p class="tcap"><b>Table 6.</b> Real tweets before and after preprocessing (from results/phase2/before_after_examples.csv).</p>

| before                                                                                       | after                                                                                        |   target |
|:---------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|---------:|
| NWSSevereTstorm Severe Thunderstorm Warning including Clinton NC, Mount Olive NC, Brogden    | nwsseveretstorm severe thunderstorm warn include clinton nc mount olive nc brogden nc pm est |        1 |
| A Palestinian mother trying to protect her children from Zionists They all feel fear, terr   | palestinian mother try protect child zionist feel fear terror sadness fuck zionism lo        |        1 |
| Proceeds will go to Taal volcano eruption victims 😞💜                                       | proceed go taal volcano eruption victim                                                      |        1 |
| #1495Days Since #ZariaMassacre and the unlawful detention of Sheikh Zakzaky by the wicked    | day since zariamassacre unlawful detention sheikh zakzaky wicked mass murderer president     |        1 |
| Arsonist sets cars ablaze at dealership https://t.co/gOQvyJbpVI                              | arsonist set car ablaze dealership                                                           |        1 |
| ⏪DEGALE'S DRAMATIC DRAW!⏪ Three years ago today fought a thrilling battle with in New York | degale dramatic draw three year ago today fight thrill battle new york                       |        0 |

### 6.4 Effect of normalization
- Average words per tweet: **17.33 → 9.73**
- Vocabulary size (unique words): **39,478 → 16,643**

A smaller, cleaner vocabulary means fewer, more meaningful features for the model.

<figure><img src="../results/phase2/top_words_after_cleaning.png" style="max-width:100%"><figcaption><b>Figure 5.</b> Most frequent words in each class after cleaning (Phase 2).</figcaption></figure>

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

<p class="tcap"><b>Table 7.</b> Stratified train/test split (Phase 3).</p>

| Set            | Not Disaster   | Disaster       | Total   |
|:---------------|:---------------|:---------------|:--------|
| Training (80%) | 7,110 (82.45%) | 1,513 (17.55%) | 8,623   |
| Testing (20%)  | 1,778 (82.47%) | 378 (17.53%)   | 2,156   |
| Total          | 8,888 (82.46%) | 1,891 (17.54%) | 10,779  |

### 7.3 Configuration and n-gram experiment
<p class="tcap"><b>Table 8.</b> Final TfidfVectorizer configuration.</p>

| Parameter     | Value   | Reason                                                                    |
|:--------------|:--------|:--------------------------------------------------------------------------|
| ngram\_range  | (1, 2)  | single words and two-word phrases ('bush fire', 'set ablaze')             |
| min\_df       | 2       | ignore terms found in fewer than 2 training tweets (typos, one-off names) |
| max\_df       | 0.95    | ignore terms found in more than 95% of tweets                             |
| sublinear\_tf | True    | use 1 + log(tf) so repeated words do not dominate                         |
| lowercase     | False   | text is already lowercased in preprocessing                               |

<p class="tcap"><b>Table 9.</b> Unigrams vs unigrams + bigrams (fitted on the training set only, Phase 3).</p>

|                          | Unigrams (1,1)   | Unigrams + Bigrams (1,2)   |
|:-------------------------|:-----------------|:---------------------------|
| vocabulary\_size         | 6439             | 13221                      |
| unigram\_features        | 6439             | 6439                       |
| bigram\_features         | 0                | 6782                       |
| train\_matrix            | 8623 x 6439      | 8623 x 13221               |
| test\_matrix             | 2156 x 6439      | 2156 x 13221               |
| avg\_nonzero\_per\_tweet | 8.48             | 10.7                       |
| sparsity\_%              | 99.868           | 99.919                     |

The final vectorizer has **13,221 features** (6,439 unigrams + 6,782 bigrams).
Training matrix: 8,623 × 13,221; testing matrix: 2,156 × 13,221. The effect of bigrams on
actual model scores was measured with cross-validation in Phase 4 (Section 9.4).

### 7.4 Preventing data leakage
The vectorizer was fitted with `fit_transform()` on the **training text only**; the test text was only
`transform()`-ed. As evidence (Phase 3):

- If it had (wrongly) been fitted on all data, the vocabulary would contain 16,962 terms instead of
  13,221 – **3,741 terms would have leaked from the test set**.
- 12,608 of 13,221 IDF weights would have changed.
- No tweet appears in both sets (checked by id and by text).

<figure><img src="../results/phase3/top_tfidf_terms.png" style="max-width:100%"><figcaption><b>Figure 6.</b> Terms with the highest average TF-IDF weight per class (training set, Phase 3).</figcaption></figure>

<div class="pagebreak"></div>

## 8. Model Development

### 8.1 Input and target
- **Input feature (X):** the TF-IDF vectors of `clean_text` (13,221 features)
- **Target (y):** `target` (1 = Disaster, 0 = Not Disaster)
- **Training set:** 8,623 tweets · **Testing set:** 2,156 tweets – identical for all five algorithms.

### 8.2 Algorithms and configuration
<p class="tcap"><b>Table 10.</b> Algorithms and their configuration (Phase 4).</p>

| Algorithm                          | Configuration (fixed before testing, not tuned on the test set)   |
|:-----------------------------------|:------------------------------------------------------------------|
| Logistic Regression                | C=1.0, class\_weight='balanced', max\_iter=2000, random\_state=42 |
| Multinomial Naive Bayes            | alpha=0.1 (no class\_weight option; uses class priors)            |
| Support Vector Machine (LinearSVC) | C=0.5, class\_weight='balanced', max\_iter=5000, random\_state=42 |
| Random Forest                      | n\_estimators=300, class\_weight='balanced', random\_state=42     |
| Decision Tree                      | class\_weight='balanced', random\_state=42                        |

**Why `class_weight='balanced'`?** Disaster tweets are only 18.6% of the data. With balanced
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
<p class="tcap"><b>Table 11.</b> Ten test tweets with their actual label and the prediction of each model (Phase 4).</p>

| tweet                                                                     | actual       | LogReg       | NaiveBayes   | LinearSVC    | RandomForest   | DecisionTree   |
|:--------------------------------------------------------------------------|:-------------|:-------------|:-------------|:-------------|:---------------|:---------------|
| Abu Amrah family from #Gaza Strip have been homeless for two months af... | Disaster     | Disaster     | Disaster     | Disaster     | Disaster       | Disaster       |
| Gunmen ‘open fire on protesters in Iran’ in videos that show blood on ... | Disaster     | Disaster     | Not Disaster | Not Disaster | Not Disaster   | Disaster       |
| There was a loud bang earlier today in ngei 1 estate...sounded like a ... | Disaster     | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Not Disaster   |
| Melbourne's air quality on Tuesday morning is at levels worse than pre... | Disaster     | Disaster     | Disaster     | Disaster     | Disaster       | Disaster       |
| Davinder Singh involved in negotiation of Kandahar flight hijack in 19... | Disaster     | Disaster     | Not Disaster | Disaster     | Not Disaster   | Not Disaster   |
| Trying to help untangle the epistemological smoke that the alt-right u... | Not Disaster | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Not Disaster   |
| And drumroll its beach girl. Henry tried to keep pressure on the wound... | Not Disaster | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Disaster       |
| [BLINK ATTACK] Goal: 2k RTs 200 comments #KillThisLove #FaveChoreograp... | Not Disaster | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Not Disaster   |
| Yeah I personally want to see Walters there but I do see how putting M... | Not Disaster | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Not Disaster   |
| 4444!woot! Also. Totally panicking about crazy Agoraphobic panic girl ... | Not Disaster | Not Disaster | Not Disaster | Not Disaster | Not Disaster   | Not Disaster   |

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
<p class="tcap"><b>Table 12.</b> Model comparison on the test set (Phase 4, sorted by F1). Precision, recall and F1 are for the Disaster class.</p>

|                                    |   Rank | Accuracy   | Precision   | Recall   | F1-score   | Macro F1   | Weighted F1   |
|:-----------------------------------|-------:|:-----------|:------------|:---------|:-----------|:-----------|:--------------|
| Support Vector Machine (LinearSVC) |      1 | 85.30%     | 56.56%      | 69.58%   | 62.40%     | 76.63%     | 85.87%        |
| Logistic Regression                |      2 | 84.32%     | 54.02%      | 71.16%   | 61.42%     | 75.79%     | 85.12%        |
| Multinomial Naive Bayes            |      3 | 88.50%     | 78.26%      | 47.62%   | 59.21%     | 76.26%     | 87.33%        |
| Random Forest                      |      4 | 87.94%     | 83.91%      | 38.62%   | 52.90%     | 72.99%     | 86.04%        |
| Decision Tree                      |      5 | 81.26%     | 47.15%      | 56.88%   | 51.56%     | 69.97%     | 81.93%        |

<figure><img src="../results/phase4/model_comparison.png" style="max-width:100%"><figcaption><b>Figure 7.</b> Accuracy, precision, recall and F1 of the five models on the test set (Phase 4).</figcaption></figure>

### 9.3 Confusion matrices
<figure><img src="../results/phase4/confusion_matrices/all_confusion_matrices.png" style="max-width:100%"><figcaption><b>Figure 8.</b> Confusion matrices of the five models on the 2,156 test tweets (Phase 4).</figcaption></figure>

<p class="tcap"><b>Table 13.</b> Confusion-matrix counts, training accuracy and training time (Phase 4).</p>

|                                    |   TP |   FN |   FP |   TN | Train accuracy   |   Train time (s) |
|:-----------------------------------|-----:|-----:|-----:|-----:|:-----------------|-----------------:|
| Support Vector Machine (LinearSVC) |  263 |  115 |  202 | 1576 | 97.34%           |             0.09 |
| Logistic Regression                |  269 |  109 |  229 | 1549 | 93.37%           |             0.18 |
| Multinomial Naive Bayes            |  180 |  198 |   50 | 1728 | 94.78%           |             0.01 |
| Random Forest                      |  146 |  232 |   28 | 1750 | 99.98%           |            46.91 |
| Decision Tree                      |  215 |  163 |  241 | 1537 | 99.98%           |             9.75 |

TP = disasters found, FN = disasters missed, FP = false alarms, TN = normal tweets correctly ignored.
Training times vary slightly between runs. Random Forest and Decision Tree reach about 100% training accuracy
but much lower test accuracy, a sign of **overfitting**.

### 9.4 Cross-validation and the effect of bigrams (training set only)
<p class="tcap"><b>Table 14.</b> Mean 5-fold cross-validated F1 on the training set (Phase 4).</p>

|                                    | Unigrams (1,1)   | Unigrams + bigrams (1,2)   |   Change (points) |
|:-----------------------------------|:-----------------|:---------------------------|------------------:|
| Support Vector Machine (LinearSVC) | 63.62%           | 64.55%                     |              0.93 |
| Logistic Regression                | 63.88%           | 64.35%                     |              0.47 |
| Multinomial Naive Bayes            | 57.85%           | 59.43%                     |              1.58 |
| Random Forest                      | 52.36%           | 50.17%                     |             -2.19 |
| Decision Tree                      | 49.84%           | 48.81%                     |             -1.03 |

Bigrams improved the three linear/probabilistic models and slightly lowered the tree models.

### 9.5 Detailed evaluation of the selected model (LinearSVC, Phase 5)
<p class="tcap"><b>Table 15.</b> Classification report of LinearSVC on the test set.</p>

|              | precision   | recall   |   f1-score | support   |
|:-------------|:------------|:---------|-----------:|:----------|
| Not Disaster | 0.9320      | 0.8864   |     0.9086 | 1,778     |
| Disaster     | 0.5656      | 0.6958   |     0.624  | 378       |
| accuracy     |             |          |     0.853  | 2,156     |
| macro avg    | 0.7488      | 0.7911   |     0.7663 | 2,156     |
| weighted avg | 0.8678      | 0.8530   |     0.8587 | 2,156     |

<figure><img src="../results/phase5/confusion_matrix_linear_svc.png" style="max-width:60%"><figcaption><b>Figure 9.</b> LinearSVC confusion matrix with the share of each actual class (Phase 5).</figcaption></figure>

- **True Positives (263):** disaster tweets correctly detected – 69.58% of the 378 disasters (recall).
- **False Negatives (115):** disaster tweets **missed** – 30.42%.
- **False Positives (202):** normal tweets wrongly flagged (**false alarms**) – 11.36% of 1,778 normal tweets.
- **True Negatives (1,576):** normal tweets correctly ignored – 88.64%.
- Precision = 263 / (263 + 202) = 0.5656; Recall = 263 / (263 + 115) = 0.6958.
- When the model says "Not Disaster" it is correct 93.20% of the time.

<figure><img src="../results/phase5/decision_scores_and_pr_curve.png" style="max-width:100%"><figcaption><b>Figure 10.</b> LinearSVC decision scores per class and precision-recall curve, average precision = 0.692 (Phase 5).</figcaption></figure>

The precision-recall trade-off (Phase 5, for discussion only):

|   Threshold |   Precision |   Recall |     F1 |
|------------:|------------:|---------:|-------:|
|       -0.5  |      0.3675 |   0.8915 | 0.5205 |
|       -0.25 |      0.4592 |   0.7884 | 0.5803 |
|        0    |      0.5656 |   0.6958 | 0.624  |
|        0.25 |      0.7138 |   0.6005 | 0.6523 |
|        0.5  |      0.7991 |   0.4524 | 0.5777 |

A threshold of +0.25 would give a higher F1 on the test set, but choosing it there would be tuning on test
data, so the deployed model keeps the default threshold of 0.

### 9.6 How certain is the ranking?
Using 2,000 bootstrap resamples of the test set (Phase 5):

<p class="tcap"><b>Table 16.</b> Bootstrap 95% confidence intervals of F1 and of the difference to LinearSVC.</p>

|                                    | F1 95% CI       | LinearSVC F1 minus model (95% CI)   | Bootstrap samples where LinearSVC wins   |
|:-----------------------------------|:----------------|:------------------------------------|:-----------------------------------------|
| Support Vector Machine (LinearSVC) | 0.5858 - 0.6610 | -                                   | -                                        |
| Logistic Regression                | 0.5765 - 0.6508 | -0.0111 to +0.0301                  | 83.2%                                    |
| Multinomial Naive Bayes            | 0.5425 - 0.6348 | -0.0074 to +0.0735                  | 94.8%                                    |
| Random Forest                      | 0.4754 - 0.5783 | +0.0468 to +0.1449                  | 100.0%                                   |
| Decision Tree                      | 0.4725 - 0.5564 | +0.0668 to +0.1515                  | 100.0%                                   |

<figure><img src="../results/phase5/bootstrap_f1_comparison.png" style="max-width:80%"><figcaption><b>Figure 11.</b> Bootstrap distribution of F1 per model (Phase 5).</figcaption></figure>

## 10. Best Model Selection

**Selected model: Support Vector Machine (LinearSVC)** – saved as `models/best_model.pkl`.

1. **Highest F1-score** on the test set: **62.40%** (Logistic Regression 61.42%,
   Naive Bayes 59.21%, Random Forest 52.90%, Decision Tree 51.56%).
2. **Good balance:** recall 69.58% (finds 263 of 378 disasters) with precision 56.56%.
3. **Confirmed on training data:** highest cross-validated F1 (64.55%) and the most stable
   (standard deviation 0.98 points).
4. **Fast:** trains in under a second and predicts in milliseconds – suitable for a web application.

**Why not accuracy?** Naive Bayes (88.50%) and Random Forest (87.94%) have higher
accuracy than LinearSVC (85.30%), but they miss 198 and 232 disasters
respectively, compared with 115 for LinearSVC. A model that never predicts Disaster would score
82.47% accuracy and be useless. F1 rewards finding disasters *and* avoiding false alarms.

**Honest caveat:** LinearSVC and Logistic Regression perform similarly. The F1 difference is
0.98 points, and its bootstrap 95% interval includes zero
(LinearSVC wins in 83.2% of resamples). LinearSVC was chosen because it ranks first on **both** the test
set and cross-validation. Against Naive Bayes it wins in 94.8% of resamples (likely better, not certain);
against Random Forest and Decision Tree it is clearly better (100% of resamples).

<div class="pagebreak"></div>

## 11. System Integration

### 11.1 Architecture
<p class="tcap"><b>Table 17.</b> System architecture (IT414 Phase 5 requirement) and how it is implemented.</p>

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
| `/api/predict` | POST | Body `{"text": "..."}` → prediction JSON |
| `/api/health` | GET | Confirms the model is loaded |

The model, vectorizer and model information are loaded **once** when the server starts. Actual request and
response produced by the application:

```json
POST /api/predict
{"text": "Train derailed near the station this morning, several passengers injured and taken to hospital"}

HTTP 200
{
  "success": true,
  "input": "Train derailed near the station this morning, several passengers injured and taken to hospital",
  "label": 1,
  "label_name": "Disaster",
  "is_disaster": true,
  "decision_score": 2.1655,
  "clean_text": "train derail near station morning several passenger injure take hospital",
  "known_terms": [
    "derail",
    "hospital",
    "injure",
    "morning",
    "near",
    "passenger",
    "several",
    "station",
    "take",
    "take hospital",
    "train",
    "train derail"
  ],
  "model": "Support Vector Machine (LinearSVC)"
}
```

```json
POST /api/predict  {"text": ""}
HTTP 400
{"success": false, "error": "Please enter a tweet."}
```

**Input validation and error handling:** empty or whitespace-only text, non-string values, text over 1,000
characters, text with no meaningful words after cleaning, missing `text` field, malformed or non-JSON bodies,
request bodies over 16 KB, wrong HTTP methods and unknown endpoints all return a clear JSON error message
(Section 11.6). The page also checks for empty input before calling the API.

**About the score:** LinearSVC does not produce probabilities. The app shows the **decision score** – the signed
distance from the decision boundary (positive = Disaster; further from 0 = more certain).

### 11.3 How predictions are produced (no hardcoded outputs)
The predicted label is the sign of the score `w·x + b` learned by LinearSVC. For the tweet
*"Wildfire spreads near the highway, residents evacuated as firefighters battle the flames"* the contributions of each recognised term (TF-IDF weight × learned coefficient) are:

| Term              |   Contribution |
|:------------------|---------------:|
| near              |         0.3125 |
| wildfire          |         0.2549 |
| firefighter       |         0.2475 |
| highway           |         0.2228 |
| resident evacuate |         0.2071 |
| evacuate          |         0.1595 |
| flame             |         0.0446 |
| spread            |         0.0332 |
| resident          |        -0.1539 |
| battle            |        -0.1745 |

Intercept -0.6115; total score **+0.5423** > 0 → **Disaster**. This equals the
value returned by `model.decision_function()` (Phase 6).

### 11.4 Screenshots
<figure><img src="../results/phase8/screenshots/desktop_home.png" style="max-width:78%"><figcaption><b>Figure 12.</b> Home page (desktop, 1280 px). Screenshot captured automatically in Phase 8.</figcaption></figure>

<figure><img src="../results/phase8/screenshots/desktop_disaster_result.png" style="max-width:78%"><figcaption><b>Figure 13.</b> Prediction for a disaster tweet: "Disaster", decision score +2.1655.</figcaption></figure>

<figure><img src="../results/phase8/screenshots/desktop_not_disaster_result.png" style="max-width:78%"><figcaption><b>Figure 14.</b> Prediction for a non-disaster tweet with the processing details opened: "Not Disaster", score -1.1551.</figcaption></figure>

<div class="figrow">
<figure><img src="../results/phase8/screenshots/desktop_error_empty.png" style="max-width:100%"><figcaption><b>Figure 15.</b> Validation error for empty input.</figcaption></figure>
<figure><img src="../results/phase8/screenshots/desktop_loading_state.png" style="max-width:100%"><figcaption><b>Figure 16.</b> Loading state while the API responds.</figcaption></figure>
</div>

<div class="figrow">
<figure><img src="../results/phase8/screenshots/desktop_error_server.png" style="max-width:100%"><figcaption><b>Figure 17.</b> Server-side validation message (link and emojis only).</figcaption></figure>
<figure><img src="../results/phase8/screenshots/mobile_result.png" style="max-width:55%"><figcaption><b>Figure 18.</b> Prediction on a mobile screen (375 px).</figcaption></figure>
</div>

### 11.5 Model loading verification (Phase 6)
**23 / 23 checks passed.** The saved model and vectorizer load correctly and are compatible
(13,221 features); preprocessing reproduces Phase 2 for all 10,779 tweets; the full pipeline reproduces the
Phase 5 predictions for all 2,156 test tweets; invalid inputs are rejected; no file was modified.

<p class="tcap"><b>Table 18.</b> Predictions for new tweets written by hand (not in the dataset) – informal sanity check, Phase 6.</p>

| Expected (by hand)   | tweet                                                                            | prediction   |   score | agrees   |
|:---------------------|:---------------------------------------------------------------------------------|:-------------|--------:|:---------|
| Disaster             | BREAKING: 6.8 magnitude earthquake strikes off the coast, buildings collapsed an | Disaster     |  0.9596 | yes      |
| Disaster             | Flash flood warning in effect until 9 PM. Roads underwater, residents told to ev | Disaster     |  0.2483 | yes      |
| Disaster             | Train derailed near the station this morning, several passengers injured and tak | Disaster     |  2.1655 | yes      |
| Disaster             | Wildfire spreads near the highway, residents evacuated as firefighters battle th | Disaster     |  0.5423 | yes      |
| Disaster             | Typhoon makes landfall, thousands displaced and power out across the province    | Disaster     |  0.6807 | yes      |
| Not Disaster         | This new album is absolute fire, I can't stop listening                          | Not Disaster | -0.7489 | yes      |
| Not Disaster         | My exam today was a total disaster lol                                           | Not Disaster | -0.7363 | yes      |
| Not Disaster         | Going to the beach this weekend with friends, can't wait!                        | Not Disaster | -1.1551 | yes      |
| Not Disaster         | Our team got crushed in the finals, what a massacre on the court                 | Not Disaster | -0.3896 | yes      |
| Not Disaster         | Just finished a great book about the history of volcanoes, highly recommend it   | Not Disaster | -0.5085 | yes      |

These examples are fairly clear-cut; the model's measured performance is the test-set F1 of 62.40%.

### 11.6 Application Testing (Phase 8)
All tests were run automatically by `src/phase8_app_testing.py`: API tests with real HTTP requests, browser
tests with headless Microsoft Edge, and ML integration tests on the actual Flask application.
**Result: 65 / 65 test cases passed.**

<p class="tcap"><b>Table 19.</b> Test results by category.</p>

|             |   PASS |   FAIL |   Total |
|:------------|-------:|-------:|--------:|
| Functional  |     10 |      0 |      10 |
| API         |     34 |      0 |      34 |
| ML          |      8 |      0 |       8 |
| UI          |      8 |      0 |       8 |
| Performance |      5 |      0 |       5 |

<figure><img src="../results/phase8/testing_summary.png" style="max-width:100%"><figcaption><b>Figure 19.</b> Phase 8 test results by category and response-time distribution of 200 consecutive requests.</figcaption></figure>

**API tests.**

<p class="tcap"><b>Table 20.</b> API test cases and actual HTTP status codes (results/phase8/api_test_results.csv).</p>

| Test ID   | Description                                           | Method   | Endpoint        |   Expected status |   Actual status | Status   |
|:----------|:------------------------------------------------------|:---------|:----------------|------------------:|----------------:|:---------|
| API-01    | GET / returns the web page                            | GET      | /               |               200 |             200 | PASS     |
| API-02    | GET /api/health reports the loaded model              | GET      | /api/health     |               200 |             200 | PASS     |
| API-03    | POST /api/predict with a disaster tweet               | POST     | /api/predict    |               200 |             200 | PASS     |
| API-04    | POST /api/predict with a non-disaster tweet           | POST     | /api/predict    |               200 |             200 | PASS     |
| API-05    | Empty text                                            | POST     | /api/predict    |               400 |             400 | PASS     |
| API-06    | Whitespace-only text                                  | POST     | /api/predict    |               400 |             400 | PASS     |
| API-07    | Missing 'text' field                                  | POST     | /api/predict    |               400 |             400 | PASS     |
| API-08    | Malformed JSON body                                   | POST     | /api/predict    |               400 |             400 | PASS     |
| API-09    | Body is not JSON (text/plain)                         | POST     | /api/predict    |               400 |             400 | PASS     |
| API-10    | JSON array instead of object                          | POST     | /api/predict    |               400 |             400 | PASS     |
| API-11    | Non-string input (number)                             | POST     | /api/predict    |               400 |             400 | PASS     |
| API-12    | Non-string input (list)                               | POST     | /api/predict    |               400 |             400 | PASS     |
| API-13    | Non-string input (null)                               | POST     | /api/predict    |               400 |             400 | PASS     |
| API-14    | Input of 1,001 characters                             | POST     | /api/predict    |               400 |             400 | PASS     |
| API-15    | Input of exactly 1,000 characters (boundary, allowed) | POST     | /api/predict    |               200 |             200 | PASS     |
| API-16    | Only a link and emojis (nothing left after cleaning)  | POST     | /api/predict    |               400 |             400 | PASS     |
| API-17    | Request body larger than 16 KB                        | POST     | /api/predict    |               413 |             413 | PASS     |
| API-18    | Invalid method GET /api/predict                       | GET      | /api/predict    |               405 |             405 | PASS     |
| API-19    | Invalid method PUT /api/predict                       | PUT      | /api/predict    |               405 |             405 | PASS     |
| API-20    | Invalid method DELETE /api/predict                    | DELETE   | /api/predict    |               405 |             405 | PASS     |
| API-21    | Invalid method PATCH /api/predict                     | PATCH    | /api/predict    |               405 |             405 | PASS     |
| API-22    | Invalid method POST /api/health                       | POST     | /api/health     |               405 |             405 | PASS     |
| API-23    | Unknown API endpoint                                  | GET      | /api/unknown    |               404 |             404 | PASS     |
| API-24    | Unknown page                                          | GET      | /does-not-exist |               404 |             404 | PASS     |

<p class="tcap"><b>Table 21.</b> Different tweet formats sent to POST /api/predict (all accepted).</p>

| Test ID   | Description                                    | Actual Result                                                                             |
|:----------|:-----------------------------------------------|:------------------------------------------------------------------------------------------|
| FMT-01    | Tweet format: ALL CAPS                         | Disaster (0.8715); cleaned 'huge explosion chemical plant people injure'                  |
| FMT-02    | Tweet format: Hashtags and mentions            | Disaster (0.187); cleaned 'flood emergency road close flood'                              |
| FMT-03    | Tweet format: URL inside text                  | Disaster (0.5897); cleaned 'earthquake hit region soon'                                   |
| FMT-04    | Tweet format: Emojis with text                 | Disaster (0.5892); cleaned 'wildfire spread near town'                                    |
| FMT-05    | Tweet format: Curly apostrophes / contractions | Not Disaster (-1.301); cleaned 'not safe bridge collapse not cross'                       |
| FMT-06    | Tweet format: Multi-line text                  | Disaster (0.545); cleaned 'storm update power line down stay indoors'                     |
| FMT-07    | Tweet format: HTML entity                      | Disaster (0.1506); cleaned 'fire smoke report downtown'                                   |
| FMT-08    | Tweet format: Very short (one word)            | Disaster (0.7162); cleaned 'earthquake'                                                   |
| FMT-09    | Tweet format: Repeated punctuation             | Not Disaster (-0.2307); cleaned 'help flood everywhere'                                   |
| FMT-10    | Tweet format: Non-English (Filipino)           | Not Disaster (-0.8991); cleaned 'malakas na lindol sa batangas maraming bahay ang nasira' |

**Machine learning integration tests.**

<p class="tcap"><b>Table 22.</b> ML integration verification.</p>

| Test ID   | Description                                                                            | Actual Result                                                   | Status   |
|:----------|:---------------------------------------------------------------------------------------|:----------------------------------------------------------------|:---------|
| ML-01     | App uses the saved LinearSVC model (best\_model.pkl)                                   | LinearSVC, coef equal = True, intercept equal = True            | PASS     |
| ML-02     | App uses the saved TF-IDF vectorizer (tfidf\_vectorizer.pkl)                           | vocab 13,221, same vocab = True, same idf = True, ngram (1, 2)  | PASS     |
| ML-03     | App uses the same preprocessing function as training                                   | same function object = True; module file = src\preprocessing.py | PASS     |
| ML-04     | API predictions for all 2,156 test tweets match the evaluated model (Phase 5)          | 2,156 / 2,156 identical labels; API accuracy 0.8530             | PASS     |
| ML-05     | Predictions are generated dynamically (scores differ between tweets)                   | 2,046 distinct scores out of 2,156                              | PASS     |
| ML-06     | Output changes when the model object is replaced (no hidden rules)                     | normal [1, 0] -&gt; flipped model [0, 1] -&gt; restored [1, 0]  | PASS     |
| ML-07     | No hardcoded disaster keywords in app.py, script.js, predictor.py                      | none found                                                      | PASS     |
| ML-08     | Correct labels: 1 = 'Disaster', 0 = 'Not Disaster', label = sign of score (300 tweets) | all consistent                                                  | PASS     |

**Functional and user interface tests** (headless Edge, desktop 1280 px and mobile 375 px):

| Test ID   | Description                                                             | Status   |
|:----------|:------------------------------------------------------------------------|:---------|
| FUN-01    | Homepage loads with all main elements                                   | PASS     |
| FUN-02    | Character counter updates while typing and warns above 280              | PASS     |
| FUN-03    | Example button fills the text area                                      | PASS     |
| FUN-04    | Submitting a disaster tweet shows 'Disaster'                            | PASS     |
| FUN-05    | Result display shows sentence, score, cleaned text and recognised terms | PASS     |
| FUN-06    | Submitting a non-disaster tweet (with Ctrl+Enter) shows 'Not Disaster'  | PASS     |
| FUN-10    | Score meter marker is drawn at the position of the decision score       | PASS     |
| FUN-07    | Clear button empties the text area and hides the result                 | PASS     |
| FUN-08    | 'How it works' panel shows the 5 system stages                          | PASS     |
| FUN-09    | Performance panel shows the real Phase 4 test metrics                   | PASS     |
| UI-01     | Desktop layout (1280 px wide)                                           | PASS     |
| UI-02     | Error message for empty input (client-side validation)                  | PASS     |
| UI-03     | Server-side error message is shown on the page (link + emojis only)     | PASS     |
| UI-04     | Error message when the server cannot be reached                         | PASS     |
| UI-05     | Loading state while waiting for the API                                 | PASS     |
| UI-06     | Both result types are visually distinct                                 | PASS     |
| UI-07     | Mobile layout (375 px wide)                                             | PASS     |
| UI-08     | Prediction works and fits the screen on mobile                          | PASS     |

**Performance.**

<p class="tcap"><b>Table 23.</b> Measured performance (local Windows machine; values vary slightly between runs).</p>

| Measurement                                                         | Actual result             | Target      |
|:--------------------------------------------------------------------|:--------------------------|:------------|
| Application startup (process start to first successful /api/health) | 5.34 s                    | &lt; 30 s   |
| 200 consecutive POST /api/predict - mean                            | 19.3 ms                   | &lt; 200 ms |
| median / 95th percentile / max                                      | 14.2 / 32.6 / 103.1 ms    |             |
| errors                                                              | 0                         | 0           |
| 100 requests from 10 simultaneous users - total time                | 0.69 s (145.0 requests/s) |             |
| mean / max response                                                 | 65.4 / 120.0 ms           |             |
| errors                                                              | 0                         | 0           |

**Problems found during testing.** One test (`ML-07`) failed in the first run because the test itself matched
the CSS class `is-disaster` rather than real keyword rules; the test was corrected. Two screenshots were first
captured during an animation; the tests now wait for animations to finish and an extra test (`FUN-10`) checks the
position of the score marker. No defect was found in the application or the model.

<div class="pagebreak"></div>

## 12. Conclusion

### 12.1 Findings
- The 11,370-tweet Kaggle dataset was cleaned to 10,779 unique tweets and normalized with a documented,
  reusable preprocessing pipeline.
- TF-IDF with unigrams and bigrams (13,221 features) was fitted on training data only, preventing data leakage.
- Of the five algorithms, **LinearSVC** achieved the best F1-score for the Disaster class (**62.40%**;
  precision 56.56%, recall 69.58%, accuracy 85.30%), closely followed by
  Logistic Regression (61.42%). Tree-based models overfit and performed worst.
- Accuracy alone was misleading: the models with the highest accuracy missed the most disasters.
- The model was integrated into a Flask web application whose predictions are identical to the evaluated model,
  and the application passed 65 / 65 automated tests.

### 12.2 Limitations
1. **Moderate performance:** F1 = 62.40%. The model misses 115 of 378 test disasters
   (30.42%) and raises 202 false alarms.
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
7. **Truncated tweets:** 1,443 of 2,156 test tweets were cut off by Twitter
   (F1 0.6203 vs 0.6324 on complete tweets – only a small effect).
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

<span class="todo">[Academic integrity: the guidelines require acknowledging all external resources. If you used an AI assistant while developing this project, add an acknowledgement here, e.g. "Development was assisted by Claude (Anthropic), an AI assistant, for code generation and explanation; all results were produced by running the code." Decide and edit before submitting.]</span>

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
```python
"""
SHARED TEXT PREPROCESSING MODULE
IT414 Final Project: Disaster Tweet Classification

This ONE file is used by:
  - Phase 2 (cleaning the dataset for training), and
  - the Flask web app (cleaning a new tweet typed by the user).
Using the exact same function in both places guarantees that new input is
"normalized and transformed consistently with training" (IT414 rubric).

Pipeline order (each step is explained in its function):
  1. fix_html_and_unicode  - "&amp;" -> "&", fancy quotes -> plain quotes
  2. lowercase
  3. remove_urls           - delete http/https/www links
  4. remove_mentions       - delete @usernames
  5. split_hashtags        - "#Earthquake" -> "earthquake" (keep the word!)
  6. expand_contractions   - "can't" -> "can not", "it's" -> "it is"
  7. remove_noise          - numbers, punctuation, emojis, other symbols
  8. tokenize              - NLTK TweetTokenizer -> list of words
  9. remove_stopwords      - drop "the", "is", "and"... but KEEP negations
 10. lemmatize             - "floods" -> "flood", "killed" -> "kill"
"""

import html
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

# ---------------------------------------------------------------------------
# Contraction dictionary (written by hand so no extra library is needed).
# Apostrophes are normalised to "'" before this is used.
# ---------------------------------------------------------------------------
CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not",
    "ain't": "is not", "let's": "let us", "y'all": "you all",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will", "you'd": "you would",
    "he's": "he is", "he'll": "he will", "he'd": "he would",
    "she's": "she is", "she'll": "she will", "she'd": "she would",
    "it's": "it is", "it'll": "it will", "it'd": "it would",
    "we're": "we are", "we've": "we have", "we'll": "we will", "we'd": "we would",
    "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "that's": "that is", "there's": "there is", "here's": "here is",
    "what's": "what is", "who's": "who is", "where's": "where is", "how's": "how is",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "wouldn't": "would not", "shouldn't": "should not", "couldn't": "could not",
    "mustn't": "must not", "needn't": "need not",
    # common apostrophe-less spellings on Twitter
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "cant": "can not",
    "wont": "will not", "isnt": "is not", "wasnt": "was not", "im": "i am",
}
_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b"
)
# Remaining possessive "'s" (e.g. "nigeria's") -> drop it
_POSSESSIVE_RE = re.compile(r"'s\b")

# ---------------------------------------------------------------------------
# Stopwords: NLTK English list MINUS words that can change the meaning.
# "not"/"no"/"nor" flip meaning ("no fire" vs "fire"), so we keep them.
# ---------------------------------------------------------------------------
KEEP_WORDS = {"no", "not", "nor", "against", "off", "down", "out", "over", "under", "up"}
STOPWORDS = set(stopwords.words("english")) - KEEP_WORDS

_tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True, strip_handles=True)
_lemmatizer = WordNetLemmatizer()

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")   # anything that is not a-z or whitespace
_SPACES_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Individual steps
# ---------------------------------------------------------------------------
def fix_html_and_unicode(text):
    """Turn HTML entities into characters and normalise curly quotes/apostrophes."""
    text = html.unescape(text)                       # "&amp;" -> "&"
    text = text.replace("’", "'").replace("‘", "'")   # ’ ‘ -> '
    text = text.replace("“", '"').replace("”", '"')   # “ ” -> "
    text = text.replace("…", " ")               # "…" (Twitter truncation mark)
    return text


def remove_urls(text):
    """Links (t.co/...) are random codes that carry no meaning for the class."""
    return _URL_RE.sub(" ", text)


def remove_mentions(text):
    """@usernames are names of accounts, not words describing an event."""
    return _MENTION_RE.sub(" ", text)


def split_hashtags(text):
    """Keep the word inside a hashtag: '#earthquake' is a very useful word."""
    return _HASHTAG_RE.sub(r" \1 ", text)


def expand_contractions(text):
    """'can't' -> 'can not' so negations become the separate word 'not'."""
    text = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], text)
    return _POSSESSIVE_RE.sub("", text)


def remove_noise(text):
    """Remove numbers, punctuation, emojis and any other non-letter symbols."""
    text = text.replace("_", " ")
    text = _NON_LETTER_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip()


def tokenize(text):
    """Split the sentence into a list of word tokens (TweetTokenizer is built for tweets)."""
    return _tokenizer.tokenize(text)


def remove_stopwords(tokens):
    """Drop very common words that appear in every tweet; also drop 1-letter leftovers."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lemmatize(tokens):
    """Reduce words to their dictionary form.
    Verb pass first ('killed'->'kill', 'burning'->'burn'), then noun pass
    ('floods'->'flood'). Verb-first avoids the WordNet quirk 'was'->'wa'."""
    out = []
    for t in tokens:
        lemma = _lemmatizer.lemmatize(t, pos="v")
        lemma = _lemmatizer.lemmatize(lemma, pos="n")
        out.append(lemma)
    return out


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess_steps(text):
    """Run every step and return a dict of intermediate outputs (for reports)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    s = {"original": text}
    s["html_unicode_fixed"] = fix_html_and_unicode(text)
    s["lowercased"] = s["html_unicode_fixed"].lower()
    s["urls_removed"] = remove_urls(s["lowercased"])
    s["mentions_removed"] = remove_mentions(s["urls_removed"])
    s["hashtags_split"] = split_hashtags(s["mentions_removed"])
    s["contractions_expanded"] = expand_contractions(s["hashtags_split"])
    s["noise_removed"] = remove_noise(s["contractions_expanded"])
    s["tokens"] = tokenize(s["noise_removed"])
    s["no_stopwords"] = remove_stopwords(s["tokens"])
    # Lemmatizing can create a stopword or 1-letter word ('uss' -> 'us'), so filter again.
    s["lemmatized"] = remove_stopwords(lemmatize(s["no_stopwords"]))
    s["clean_text"] = " ".join(s["lemmatized"])
    return s


def clean_text(text):
    """Main function: raw tweet -> cleaned string ready for the TF-IDF vectorizer."""
    return preprocess_steps(text)["clean_text"]


if __name__ == "__main__":
    demo = "BREAKING: Huge #earthquake hits Japan!! 7.1 magnitude, buildings can't stand &amp; people are trapped… https://t.co/abc123 @NHK"
    for k, v in preprocess_steps(demo).items():
        print(f"{k:22}: {v}")
```

**A.2 `src/predictor.py`**
```python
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
```

**A.3 `app/app.py`**
```python
"""
FLASK WEB APPLICATION - Disaster Tweet Classifier
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

System architecture (IT414 Phase 5 requirement):
  1. User interface   - templates/index.html: the user types a tweet
  2. API request      - static/script.js sends it to POST /api/predict as JSON
  3. Preprocessing    - src/preprocessing.py clean_text() (same code used in training)
  4. Trained ML model - TF-IDF vectorizer + LinearSVC loaded from models/
  5. System output    - the predicted category is returned as JSON and shown on the page

Endpoints:
  GET  /              web page
  POST /api/predict   {"text": "..."} -> prediction JSON
  GET  /api/health    model status

Run from the project root folder:
    python app/app.py
then open http://127.0.0.1:5000
"""

import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import MAX_CHARS, DisasterPredictor, InvalidTweetError  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("disaster-app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024   # reject request bodies larger than 16 KB
app.json.sort_keys = False

# Load the saved model, vectorizer and model info ONCE when the server starts.
predictor = DisasterPredictor()
log.info("Loaded model: %s (%d TF-IDF features)", predictor.model_name, len(predictor.feature_names))


def error_response(message, status):
    return jsonify({"success": False, "error": message}), status


@app.route("/")
def index():
    return render_template("index.html",
                           model_name=predictor.model_name,
                           metrics=predictor.info["test_metrics"],
                           max_chars=MAX_CHARS)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": predictor.model_name,
        "features": len(predictor.feature_names),
        "labels": predictor.labels,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "text" not in data:
        return error_response('Send JSON like {"text": "your tweet"}.', 400)
    try:
        result = predictor.predict(data["text"])
    except InvalidTweetError as e:
        return error_response(str(e), 400)
    log.info("Prediction: %s (score %+.4f)", result["label_name"], result["decision_score"])
    return jsonify({"success": True, "input": data["text"].strip(), **result})


# ---------------------------------------------------------------------------
# Error handling: API routes always answer with JSON, never an HTML error page
# ---------------------------------------------------------------------------
@app.errorhandler(HTTPException)
def handle_http_error(e):
    if request.path.startswith("/api/"):
        messages = {404: "API endpoint not found.",
                    405: "Method not allowed. Use POST for /api/predict.",
                    413: "Request is too large."}
        return error_response(messages.get(e.code, e.description), e.code)
    return e


@app.errorhandler(Exception)
def handle_unexpected_error(e):
    log.exception("Unexpected error")
    if request.path.startswith("/api/"):
        return error_response("Something went wrong on the server. Please try again.", 500)
    return "Internal server error", 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))   # tests run the app on a different port
    print(f"\n  Disaster Tweet Classifier running at http://127.0.0.1:{port}  (press CTRL+C to stop)\n")
    app.run(host="127.0.0.1", port=port, debug=False)
```

### Appendix B – Additional outputs

<p class="tcap"><b>Table 24.</b> Most confident false alarms of LinearSVC (actual Not Disaster, predicted Disaster).</p>

| keyword    | text                                                                                               |   decision_score |
|:-----------|:---------------------------------------------------------------------------------------------------|-----------------:|
| collision  | Willows Collision https://t.co/sgfbJ65ehU #slider                                                  |            1.631 |
| crash      | . "killed" a Nigerian Nigerian Dauda Onoruoiza on Ukrainian plane with #FakeNews htt…              |            1.36  |
| earthquake | Puerto Rico - Earthquake 🌋 South Korea - Bush fire 🔥 Mexico volcano erupting 🌋 Guatemala volcan |            1.324 |
| earthquake | Puerto Rico - Earthquake 🌋 South Korea - Bush fire 🔥 Mexico volcano erupting 🌋 Guatemala volcan |            1.255 |

<p class="tcap"><b>Table 25.</b> Most confident missed disasters of LinearSVC (actual Disaster, predicted Not Disaster).</p>

| keyword    | text                                                                                             |   decision_score |
|:-----------|:-------------------------------------------------------------------------------------------------|-----------------:|
| apocalypse | Day 9: Post-apocalyptic Lance really wants to share everything with his best buddy, but the apo  |           -1.447 |
| bombed     | ---------- Oct 2033 ---------- United States of America has bombed Kiribati 84 Countries left 🇺 |           -1.245 |
| wreck      | Every rivet on PAF F16s is carefully scrutinized by US and that's where the problem happened. P  |           -1.228 |
| war zone   | Sweden is a war zone. They have multiple bombs going off every day all around the country. Here  |           -1.17  |

<p class="tcap"><b>Table 26.</b> Keywords with the most LinearSVC errors (keywords with at least 8 test tweets).</p>

|                |   tweets |   FP |   FN |   errors |
|:---------------|---------:|-----:|-----:|---------:|
| volcano        |       14 |    7 |    2 |        9 |
| violent storm  |       17 |    7 |    1 |        8 |
| razed          |       14 |    3 |    4 |        7 |
| displaced      |       18 |    3 |    4 |        7 |
| suicide bomber |        8 |    5 |    1 |        6 |
| derailment     |       21 |    5 |    0 |        5 |
| oil spill      |       13 |    2 |    3 |        5 |
| fatalities     |       15 |    5 |    0 |        5 |

<figure><img src="../results/phase5/top_coefficients.png" style="max-width:100%"><figcaption><b>Figure 20.</b> Terms with the largest LinearSVC coefficients (Phase 5).</figcaption></figure>

<figure><img src="../results/phase4/ngram_cv_comparison.png" style="max-width:80%"><figcaption><b>Figure 21.</b> Effect of bigrams on cross-validated F1 (training set, Phase 4).</figcaption></figure>

<figure><img src="../results/phase3/train_test_distribution.png" style="max-width:65%"><figcaption><b>Figure 22.</b> Class distribution of the training and testing sets (Phase 3).</figcaption></figure>

<figure><img src="../results/phase8/screenshots/mobile_home.png" style="max-width:35%"><figcaption><b>Figure 23.</b> Home page on a mobile screen (Phase 8).</figcaption></figure>

<p class="tcap"><b>Table 27.</b> All Phase 8 test cases (details in results/phase8/test_cases.csv).</p>

| Test ID   | Category    | Description                                                                            | Status   |
|:----------|:------------|:---------------------------------------------------------------------------------------|:---------|
| API-01    | API         | GET / returns the web page                                                             | PASS     |
| API-02    | API         | GET /api/health reports the loaded model                                               | PASS     |
| API-03    | API         | POST /api/predict with a disaster tweet                                                | PASS     |
| API-04    | API         | POST /api/predict with a non-disaster tweet                                            | PASS     |
| API-05    | API         | Empty text                                                                             | PASS     |
| API-06    | API         | Whitespace-only text                                                                   | PASS     |
| API-07    | API         | Missing 'text' field                                                                   | PASS     |
| API-08    | API         | Malformed JSON body                                                                    | PASS     |
| API-09    | API         | Body is not JSON (text/plain)                                                          | PASS     |
| API-10    | API         | JSON array instead of object                                                           | PASS     |
| API-11    | API         | Non-string input (number)                                                              | PASS     |
| API-12    | API         | Non-string input (list)                                                                | PASS     |
| API-13    | API         | Non-string input (null)                                                                | PASS     |
| API-14    | API         | Input of 1,001 characters                                                              | PASS     |
| API-15    | API         | Input of exactly 1,000 characters (boundary, allowed)                                  | PASS     |
| API-16    | API         | Only a link and emojis (nothing left after cleaning)                                   | PASS     |
| API-17    | API         | Request body larger than 16 KB                                                         | PASS     |
| API-18    | API         | Invalid method GET /api/predict                                                        | PASS     |
| API-19    | API         | Invalid method PUT /api/predict                                                        | PASS     |
| API-20    | API         | Invalid method DELETE /api/predict                                                     | PASS     |
| API-21    | API         | Invalid method PATCH /api/predict                                                      | PASS     |
| API-22    | API         | Invalid method POST /api/health                                                        | PASS     |
| API-23    | API         | Unknown API endpoint                                                                   | PASS     |
| API-24    | API         | Unknown page                                                                           | PASS     |
| FMT-01    | API         | Tweet format: ALL CAPS                                                                 | PASS     |
| FMT-02    | API         | Tweet format: Hashtags and mentions                                                    | PASS     |
| FMT-03    | API         | Tweet format: URL inside text                                                          | PASS     |
| FMT-04    | API         | Tweet format: Emojis with text                                                         | PASS     |
| FMT-05    | API         | Tweet format: Curly apostrophes / contractions                                         | PASS     |
| FMT-06    | API         | Tweet format: Multi-line text                                                          | PASS     |
| FMT-07    | API         | Tweet format: HTML entity                                                              | PASS     |
| FMT-08    | API         | Tweet format: Very short (one word)                                                    | PASS     |
| FMT-09    | API         | Tweet format: Repeated punctuation                                                     | PASS     |
| FMT-10    | API         | Tweet format: Non-English (Filipino)                                                   | PASS     |
| ML-01     | ML          | App uses the saved LinearSVC model (best\_model.pkl)                                   | PASS     |
| ML-02     | ML          | App uses the saved TF-IDF vectorizer (tfidf\_vectorizer.pkl)                           | PASS     |
| ML-03     | ML          | App uses the same preprocessing function as training                                   | PASS     |
| ML-04     | ML          | API predictions for all 2,156 test tweets match the evaluated model (Phase 5)          | PASS     |
| ML-05     | ML          | Predictions are generated dynamically (scores differ between tweets)                   | PASS     |
| ML-06     | ML          | Output changes when the model object is replaced (no hidden rules)                     | PASS     |
| ML-07     | ML          | No hardcoded disaster keywords in app.py, script.js, predictor.py                      | PASS     |
| ML-08     | ML          | Correct labels: 1 = 'Disaster', 0 = 'Not Disaster', label = sign of score (300 tweets) | PASS     |
| FUN-01    | Functional  | Homepage loads with all main elements                                                  | PASS     |
| FUN-02    | Functional  | Character counter updates while typing and warns above 280                             | PASS     |
| FUN-03    | Functional  | Example button fills the text area                                                     | PASS     |
| FUN-04    | Functional  | Submitting a disaster tweet shows 'Disaster'                                           | PASS     |
| FUN-05    | Functional  | Result display shows sentence, score, cleaned text and recognised terms                | PASS     |
| FUN-06    | Functional  | Submitting a non-disaster tweet (with Ctrl+Enter) shows 'Not Disaster'                 | PASS     |
| FUN-10    | Functional  | Score meter marker is drawn at the position of the decision score                      | PASS     |
| FUN-07    | Functional  | Clear button empties the text area and hides the result                                | PASS     |
| FUN-08    | Functional  | 'How it works' panel shows the 5 system stages                                         | PASS     |
| FUN-09    | Functional  | Performance panel shows the real Phase 4 test metrics                                  | PASS     |
| UI-01     | UI          | Desktop layout (1280 px wide)                                                          | PASS     |
| UI-02     | UI          | Error message for empty input (client-side validation)                                 | PASS     |
| UI-03     | UI          | Server-side error message is shown on the page (link + emojis only)                    | PASS     |
| UI-04     | UI          | Error message when the server cannot be reached                                        | PASS     |
| UI-05     | UI          | Loading state while waiting for the API                                                | PASS     |
| UI-06     | UI          | Both result types are visually distinct                                                | PASS     |
| UI-07     | UI          | Mobile layout (375 px wide)                                                            | PASS     |
| UI-08     | UI          | Prediction works and fits the screen on mobile                                         | PASS     |
| PERF-01   | Performance | Application startup time (process start -&gt; /api/health OK)                          | PASS     |
| PERF-02   | Performance | 200 consecutive prediction requests - average response time                            | PASS     |
| PERF-03   | Performance | 200 consecutive requests - failures                                                    | PASS     |
| PERF-04   | Performance | 100 requests sent by 10 users at the same time                                         | PASS     |
| PERF-05   | Performance | Server still healthy after all tests                                                   | PASS     |

### Appendix C – Software environment
Python 3.13.9 on Windows 11; pandas 2.3.3, numpy 2.3.5, scikit-learn 1.7.2, nltk 3.9.2, matplotlib 3.10.6, seaborn 0.13.2, flask 3.1.2, joblib 1.5.2, requests 2.32.5, websocket-client 1.8.0.

### Appendix D – How to run
```
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
python src/phase1_inspection.py          (and phases 2-6 in order)
python app/app.py                        then open http://127.0.0.1:5000
python src/phase8_app_testing.py         automated tests
```

### Appendix E – Video presentation
Google Drive link: <span class="todo">[PASTE GOOGLE DRIVE LINK – shared with charlane.vallar@ustp.edu.ph]</span>
