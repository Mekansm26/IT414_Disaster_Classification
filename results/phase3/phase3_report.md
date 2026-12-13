# Phase 3 Report - TF-IDF Feature Extraction and Train/Test Split

All values below were produced by `src/phase3_feature_extraction.py`.

## Input and target
- Dataset: `dataset/processed_tweets.csv` (10,779 tweets)
- X (input feature): `clean_text`  |  y (label): `target` (0 = Not Disaster, 1 = Disaster)

## Train/test split
- 80% training (8,623) / 20% testing (2,156), stratified, random_state = 42

|   target | label        |   full_count |   full_% |   train_count |   train_% |   test_count |   test_% |
|---------:|:-------------|-------------:|---------:|--------------:|----------:|-------------:|---------:|
|        0 | Not Disaster |         8888 |    82.46 |          7110 |     82.45 |         1778 |    82.47 |
|        1 | Disaster     |         1891 |    17.54 |          1513 |     17.55 |          378 |    17.53 |

## N-gram experiment (training set, feature level only)

| setting                  |   vocabulary_size |   unigram_features |   bigram_features | train_matrix   | test_matrix   |   avg_nonzero_per_tweet |   sparsity_% |
|:-------------------------|------------------:|-------------------:|------------------:|:---------------|:--------------|------------------------:|-------------:|
| Unigrams (1,1)           |              6439 |               6439 |                 0 | 8623 x 6439    | 2156 x 6439   |                    8.48 |       99.868 |
| Unigrams + Bigrams (1,2) |             13221 |               6439 |              6782 | 8623 x 13221   | 2156 x 13221  |                   10.7  |       99.919 |

Chosen: `ngram_range=(1, 2)`. Model-level effect is measured in Phase 4.

## Final TF-IDF configuration

- `ngram_range` = `(1, 2)`
- `min_df` = `2`
- `max_df` = `0.95`
- `sublinear_tf` = `True`
- `lowercase` = `False`
- `token_pattern` = `'(?u)\\b\\w\\w+\\b'`

- Vocabulary size: 13,221
- X_train_tfidf: (8623, 13221)  |  X_test_tfidf: (2156, 13221)
- Training matrix sparsity: 99.919%

## Data leakage check
- Vocabulary if (wrongly) fitted on all data: 16,962; fitted on training only: 13,221
- Terms that would have leaked from the test set: 3,741
- IDF values that would change: 12,608 of 13,221
- Test-set terms not in the training vocabulary (ignored by transform()): 18,797

## Verification

- [PASS] 1. Loaded dataset/processed_tweets.csv
- [PASS] 2. X = clean_text, y = target
- [PASS] 3. 80/20 split
- [PASS] 4. Stratified: class % differs by < 0.5 points
- [PASS] 5. Reproducible: same seed gives identical split
- [PASS] 6. No tweet appears in both sets (by id)
- [PASS] 6b. No tweet appears in both sets (by text)
- [PASS] 7. TfidfVectorizer with unigrams + bigrams
- [PASS] 8. Vectorizer fitted on training data only
- [PASS] 9. Test matrix has the same columns as training
- [PASS] 10. Rows match: X_train / y_train / X_test / y_test
- [PASS] 11. Saved vectorizer reloads and gives identical output
- [PASS] 11b. Saved feature matrices reload with correct shapes