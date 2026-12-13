# Phase 4 Report - Machine Learning Model Development

All numbers were produced by `src/phase4_model_training.py`; nothing was edited by hand.

## Setup
- Features: TF-IDF (1, 2) from Phase 3, vocabulary 13,221
- Training set: 8,623 tweets | Test set: 2,156 tweets (378 Disaster / 1778 Not Disaster)
- Same split and same features for all five models; random_state = 42
- Metrics: precision, recall and F1 use `average='binary'`, positive class = 1 (Disaster). Macro and weighted F1 also shown.
- Baseline (always predict Not Disaster): accuracy 82.47%, Disaster F1 0.00%

## Model configurations

- **Logistic Regression**: `LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)`
- **Multinomial Naive Bayes**: `MultinomialNB(alpha=0.1)`
- **Support Vector Machine (LinearSVC)**: `LinearSVC(C=0.5, class_weight='balanced', max_iter=5000, random_state=42)`
- **Random Forest**: `RandomForestClassifier(class_weight='balanced', n_estimators=300, n_jobs=-1,
                       random_state=42)`
- **Decision Tree**: `DecisionTreeClassifier(class_weight='balanced', random_state=42)`

## Comparison table (test set)

| Model                              |   Rank (by F1) | Accuracy   | Precision   | Recall   | F1-score   | Macro F1   | Weighted F1   | CV F1 (train, 5-fold)   | Train accuracy   |   Train time (s) |
|:-----------------------------------|---------------:|:-----------|:------------|:---------|:-----------|:-----------|:--------------|:------------------------|:-----------------|-----------------:|
| Support Vector Machine (LinearSVC) |              1 | 85.30%     | 56.56%      | 69.58%   | 62.40%     | 76.63%     | 85.87%        | 64.55%                  | 97.34%           |             0.09 |
| Logistic Regression                |              2 | 84.32%     | 54.02%      | 71.16%   | 61.42%     | 75.79%     | 85.12%        | 64.35%                  | 93.37%           |             0.18 |
| Multinomial Naive Bayes            |              3 | 88.50%     | 78.26%      | 47.62%   | 59.21%     | 76.26%     | 87.33%        | 59.43%                  | 94.78%           |             0.01 |
| Random Forest                      |              4 | 87.94%     | 83.91%      | 38.62%   | 52.90%     | 72.99%     | 86.04%        | 50.17%                  | 99.98%           |            46.91 |
| Decision Tree                      |              5 | 81.26%     | 47.15%      | 56.88%   | 51.56%     | 69.97%     | 81.93%        | 48.81%                  | 99.98%           |             9.75 |

## Confusion matrix counts (test set)

| Model                              |   TP |   FP |   FN |   TN |
|:-----------------------------------|-----:|-----:|-----:|-----:|
| Support Vector Machine (LinearSVC) |  263 |  202 |  115 | 1576 |
| Logistic Regression                |  269 |  229 |  109 | 1549 |
| Multinomial Naive Bayes            |  180 |   50 |  198 | 1728 |
| Random Forest                      |  146 |   28 |  232 | 1750 |
| Decision Tree                      |  215 |  241 |  163 | 1537 |

TP = disaster tweets correctly found, FN = disaster tweets missed, FP = normal tweets wrongly flagged, TN = normal tweets correctly ignored.

## Cross-validation on training set (5-fold): unigrams vs unigrams + bigrams

| Model                              |   (1, 1) |   (1, 2) |   bigram gain |
|:-----------------------------------|---------:|---------:|--------------:|
| Decision Tree                      |   0.4984 |   0.4881 |       -0.0103 |
| Logistic Regression                |   0.6388 |   0.6435 |        0.0047 |
| Multinomial Naive Bayes            |   0.5785 |   0.5943 |        0.0157 |
| Random Forest                      |   0.5236 |   0.5017 |       -0.022  |
| Support Vector Machine (LinearSVC) |   0.6362 |   0.6455 |        0.0093 |

## Classification reports

### Support Vector Machine (LinearSVC)
```
              precision    recall  f1-score   support

Not Disaster     0.9320    0.8864    0.9086      1778
    Disaster     0.5656    0.6958    0.6240       378

    accuracy                         0.8530      2156
   macro avg     0.7488    0.7911    0.7663      2156
weighted avg     0.8678    0.8530    0.8587      2156

```

### Logistic Regression
```
              precision    recall  f1-score   support

Not Disaster     0.9343    0.8712    0.9016      1778
    Disaster     0.5402    0.7116    0.6142       378

    accuracy                         0.8432      2156
   macro avg     0.7372    0.7914    0.7579      2156
weighted avg     0.8652    0.8432    0.8512      2156

```

### Multinomial Naive Bayes
```
              precision    recall  f1-score   support

Not Disaster     0.8972    0.9719    0.9330      1778
    Disaster     0.7826    0.4762    0.5921       378

    accuracy                         0.8850      2156
   macro avg     0.8399    0.7240    0.7626      2156
weighted avg     0.8771    0.8850    0.8733      2156

```

### Random Forest
```
              precision    recall  f1-score   support

Not Disaster     0.8829    0.9843    0.9309      1778
    Disaster     0.8391    0.3862    0.5290       378

    accuracy                         0.8794      2156
   macro avg     0.8610    0.6852    0.7299      2156
weighted avg     0.8753    0.8794    0.8604      2156

```

### Decision Tree
```
              precision    recall  f1-score   support

Not Disaster     0.9041    0.8645    0.8838      1778
    Disaster     0.4715    0.5688    0.5156       378

    accuracy                         0.8126      2156
   macro avg     0.6878    0.7166    0.6997      2156
weighted avg     0.8283    0.8126    0.8193      2156

```

## Best model
- **Support Vector Machine (LinearSVC)**: test F1 62.40%, precision 56.56%, recall 69.58%, accuracy 85.30%
- Runner-up: Logistic Regression, F1 61.42%
- Highest training-set CV F1: Support Vector Machine (LinearSVC)

## Verification

- [PASS] Loaded Phase 3 features (same split for every model)
- [PASS] All five models trained and predicted
- [PASS] Every model predicts both classes
- [PASS] All saved models reload and give identical predictions
- [PASS] Retraining with the same seed gives identical predictions (reproducible)
- [PASS] best_model.pkl reloads and matches the selected model
- [PASS] Reported best F1 equals F1 recomputed from saved model
- [PASS] Best model = highest test F1 in the comparison table