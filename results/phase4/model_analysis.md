# Phase 4 - Model Analysis and Best Model Justification

Every number below is copied from `results/phase4/model_comparison.csv` and
`results/phase4/phase4_output.txt`, produced by `src/phase4_model_training.py`.
Test set: 2,156 tweets (378 Disaster, 1,778 Not Disaster).
Precision, recall and F1 are for the **Disaster** class (`average='binary'`, `pos_label=1`).

## 1. Results summary

| Rank | Model | Accuracy | Precision | Recall | F1 | CV F1 (train) | Train accuracy |
|---|---|---|---|---|---|---|---|
| 1 | Support Vector Machine (LinearSVC) | 85.30% | 56.56% | 69.58% | **62.40%** | 64.55% | 97.34% |
| 2 | Logistic Regression | 84.32% | 54.02% | 71.16% | 61.42% | 64.35% | 93.37% |
| 3 | Multinomial Naive Bayes | 88.50% | 78.26% | 47.62% | 59.21% | 59.43% | 94.78% |
| 4 | Random Forest | 87.94% | 83.91% | 38.62% | 52.90% | 50.17% | 99.98% |
| 5 | Decision Tree | 81.26% | 47.15% | 56.88% | 51.56% | 48.81% | 99.98% |

Baseline (always predict "Not Disaster"): accuracy 82.47%, Disaster F1 0%.

## 2. What the metrics mean

- **Accuracy**: share of all test tweets classified correctly. Misleading here: a model that
  never predicts "Disaster" already gets 82.47%.
- **Precision**: of the tweets the model *flagged* as Disaster, how many really were.
  Low precision = many false alarms.
- **Recall**: of the *real* Disaster tweets, how many the model found.
  Low recall = disasters missed.
- **F1-score**: the harmonic mean of precision and recall. It is high only when both are
  reasonably high, so it is the main metric for an imbalanced problem.
- **Confusion matrix**: the four counts behind all metrics: TP (disasters found),
  FN (disasters missed), FP (false alarms), TN (normal tweets correctly ignored).

## 3. Strengths and weaknesses of each algorithm

**Support Vector Machine (LinearSVC)**
- How it works: finds the boundary (hyperplane) that separates the two classes with the widest margin.
- Strengths: very effective on high-dimensional, sparse data such as TF-IDF (13,221 features);
  fast (well under a second to train); `class_weight='balanced'` lets it focus on the rare class.
- Weaknesses: no built-in probability output (only a decision score); less interpretable than
  Naive Bayes; training accuracy 97.34% vs test 85.30% shows some overfitting.
- In our results: highest F1 (62.40%), good balance of recall (69.58%) and precision (56.56%).

**Logistic Regression**
- How it works: learns one weight per word/phrase and converts the weighted sum into a probability.
- Strengths: fast, interpretable (weights show which words push toward "Disaster"),
  gives probabilities, smallest train-test gap of the five (93.37% vs 84.32%).
- Weaknesses: linear only - cannot model complex word interactions; with balanced weights it
  produces more false alarms (229 FP).
- In our results: second (F1 61.42%), highest recall (71.16%), only 0.98 points below the SVM.

**Multinomial Naive Bayes**
- How it works: uses word frequencies per class and Bayes' theorem, assuming words are independent.
- Strengths: extremely fast (0.01 s), simple, works well on text with little data.
- Weaknesses: the independence assumption is unrealistic; no class weighting, so it leans toward
  the majority class.
- In our results: high precision (78.26%) and accuracy (88.50%) but low recall (47.62%) -
  it misses 198 of 378 disasters.

**Random Forest**
- How it works: trains 300 decision trees on random subsets and takes a majority vote.
- Strengths: robust, handles non-linear patterns, highest precision (83.91%) - its
  "Disaster" predictions are usually right.
- Weaknesses: slowest (about 30+ seconds); trees split on single features, which suits sparse
  TF-IDF poorly; memorised the training data (99.98% train accuracy).
- In our results: lowest recall (38.62%), missing 232 of 378 disasters, F1 52.90%.

**Decision Tree**
- How it works: asks a sequence of yes/no questions about words ("contains 'fire'?").
- Strengths: easiest to visualise and explain.
- Weaknesses: one tree overfits strongly (99.98% train accuracy vs 81.26% test); unstable.
- In our results: lowest F1 (51.56%) and lowest accuracy (81.26%), below the baseline accuracy.

## 4. Why accuracy alone is not enough

Naive Bayes (88.50%) and Random Forest (87.94%) have the **highest accuracy** but the
**lowest recall**. They achieve high accuracy mainly by predicting "Not Disaster", the
majority class. For a disaster-detection system, missing real disasters is the costly error,
so F1 - which requires both precision and recall - is the fairer ranking metric.

## 5. Best model: Support Vector Machine (LinearSVC)

1. **Highest F1-score** on the test set: 62.40% (runner-up Logistic Regression 61.42%).
2. **Best balance**: recall 69.58% (finds 263 of 378 disasters) with precision 56.56%;
   no other model is better on both.
3. **Confirmed without the test set**: 5-fold cross-validation on the training set also ranks
   LinearSVC first (CV F1 64.55%, standard deviation 0.98 points, the most stable of the five).
4. **Practical**: trains in under a second and predicts instantly - suitable for the web app.

Honest caveat: the gap to Logistic Regression is small (0.98 F1 points on the test set,
0.20 in CV). Logistic Regression would be a reasonable alternative, and it gives probabilities.

## 6. Effect of bigrams (cross-validation, training set only)

| Model | Unigrams F1 | Unigrams + Bigrams F1 | Change |
|---|---|---|---|
| LinearSVC | 63.62% | 64.55% | +0.93 |
| Logistic Regression | 63.88% | 64.35% | +0.47 |
| Multinomial Naive Bayes | 57.85% | 59.43% | +1.57 |
| Random Forest | 52.36% | 50.17% | -2.19 |
| Decision Tree | 49.84% | 48.81% | -1.03 |

Bigrams help the three linear/probabilistic models (including the selected model) and
slightly hurt the tree models, which split on one feature at a time and get diluted by
thousands of extra sparse columns. This supports the Phase 3 choice of `(1, 2)`.

## 7. Limitations

- F1 around 62% is moderate. This dataset is deliberately difficult: the same keywords
  ("fire", "attack", "drown") appear in both classes, often used figuratively.
- About 18% of tweets are truncated by Twitter ("..."), losing context.
- Hyperparameters were fixed in advance (not tuned) to avoid using the test set for tuning;
  cross-validated tuning on the training set could improve results.
