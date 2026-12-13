"""
PHASE 2 - DATA PREPARATION AND TEXT NORMALIZATION
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

What this script does:
  1. Loads the original dataset/tweets.csv
  2. Keeps only the columns needed (drops 'location')
  3. Handles missing values
  4. Removes duplicate tweets (and tweets whose copies have conflicting labels)
  5. Normalizes every tweet with src/preprocessing.py (the same code the web app uses)
  6. Removes tweets that become empty after cleaning
  7. Removes near-duplicates (tweets that become identical after cleaning,
     e.g. the same headline posted with different t.co links)
  8. Shows step-by-step and before/after examples
  9. Saves dataset/processed_tweets.csv and charts/reports in results/phase2/

Run from the project root folder:
    python src/phase2_preprocessing.py
"""

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import STOPWORDS, KEEP_WORDS, preprocess_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "dataset" / "tweets.csv"
PROCESSED_PATH = ROOT / "dataset" / "processed_tweets.csv"
OUT_DIR = ROOT / "results" / "phase2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = {0: "Not Disaster", 1: "Disaster"}
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 220)
sns.set_theme(style="whitegrid")

funnel = []  # (step name, rows remaining) for the data-cleaning chart


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def remove_duplicates(frame, column, step_name):
    """Drop rows whose `column` value is repeated.
    - If the copies have DIFFERENT labels, the text is ambiguous -> drop ALL copies.
    - If the copies have the SAME label, keep the first copy only."""
    labels_per_value = frame.groupby(column)["target"].nunique()
    conflicting = set(labels_per_value[labels_per_value > 1].index)
    n_conflict_rows = frame[column].isin(conflicting).sum()
    frame = frame[~frame[column].isin(conflicting)]
    n_before = len(frame)
    frame = frame.drop_duplicates(subset=column, keep="first")
    print(f"[{step_name}] values with conflicting labels: {len(conflicting)} "
          f"-> {n_conflict_rows} rows removed")
    print(f"[{step_name}] extra copies with the same label removed: {n_before - len(frame)}")
    return frame


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
heading("1. LOAD ORIGINAL DATASET")
df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
print(f"Original shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
funnel.append(("Original dataset", len(df)))

# ---------------------------------------------------------------------------
# 2. Select columns
# ---------------------------------------------------------------------------
heading("2. SELECT RELEVANT COLUMNS")
# 'location' is free text typed by users, 30% missing, and not about the event.
# 'keyword' is kept for reference/reporting only; the model input is the TEXT,
# because the web app only receives a tweet (no keyword).
df = df[["id", "keyword", "text", "target"]].copy()
df["keyword"] = df["keyword"].str.replace("%20", " ", regex=False)  # 'body%20bag' -> 'body bag'
print("Kept columns: id, keyword (reference only), text (input feature), target (label)")
print("Dropped column: location (30% missing, user-typed, not needed for text classification)")

# ---------------------------------------------------------------------------
# 3. Missing values
# ---------------------------------------------------------------------------
heading("3. HANDLE MISSING VALUES")
print(df.isna().sum().to_string())
before = len(df)
df = df.dropna(subset=["text", "target"])
df = df[df["text"].astype(str).str.strip() != ""]
df["target"] = df["target"].astype(int)
print(f"Rows removed for missing/blank text or label: {before - len(df)}")
funnel.append(("After missing values", len(df)))

# ---------------------------------------------------------------------------
# 4. Exact duplicates
# ---------------------------------------------------------------------------
heading("4. REMOVE EXACT DUPLICATE TWEETS")
df = remove_duplicates(df, "text", "exact text")
print(f"Rows remaining: {len(df):,}")
funnel.append(("After exact duplicates", len(df)))

# ---------------------------------------------------------------------------
# 5. Text normalization
# ---------------------------------------------------------------------------
heading("5. TEXT NORMALIZATION (src/preprocessing.py)")
print("Stopwords removed: NLTK English list minus kept words")
print(f"  NLTK list size after keeping meaningful words: {len(STOPWORDS)}")
print(f"  Words deliberately KEPT: {sorted(KEEP_WORDS)}")
steps = df["text"].apply(preprocess_steps)
df["tokens"] = steps.apply(lambda s: s["tokens"])
df["clean_text"] = steps.apply(lambda s: s["clean_text"])
print(f"Normalized {len(df):,} tweets.")

# 5a. Step-by-step demonstration on one real tweet
# Pick a real disaster tweet that contains a hashtag, a mention, a link and an apostrophe,
# so every cleaning step visibly does something.
features = ["#", "@", "http", "['’]", "&amp;", r"\d"]
score = sum(df["text"].str.contains(p, regex=True).astype(int) for p in features)
score = score.where(df["target"] == 1, -1)          # disaster tweets only
demo_row = df.loc[score.idxmax()]                    # tweet with the most features
demo = preprocess_steps(demo_row["text"])
print("\nStep-by-step example (real tweet from the dataset):")
step_lines = []
for k, v in demo.items():
    line = f"  {k:22}: {v}"
    print(line)
    step_lines.append(line)

# ---------------------------------------------------------------------------
# 6. Empty after cleaning
# ---------------------------------------------------------------------------
heading("6. REMOVE TWEETS THAT BECAME EMPTY")
empty = df["clean_text"].str.strip() == ""
print(f"Tweets with no words left after cleaning (only links/symbols/stopwords): {empty.sum()}")
if empty.any():
    print(df[empty][["text", "target"]].head().to_string(index=False))
df = df[~empty]
funnel.append(("After empty-after-cleaning", len(df)))

# ---------------------------------------------------------------------------
# 7. Near-duplicates (identical after cleaning)
# ---------------------------------------------------------------------------
heading("7. REMOVE NEAR-DUPLICATES (identical after cleaning)")
near = df[df["clean_text"].duplicated(keep=False)].sort_values("clean_text")
print("Example near-duplicate group (different raw text, same cleaned text):")
if len(near):
    first = near["clean_text"].iloc[0]
    print(near[near["clean_text"] == first][["text", "target"]].to_string(index=False))
df = remove_duplicates(df, "clean_text", "cleaned text")
print("Why: copies that differ only by a link would end up in BOTH the training and")
print("testing sets, inflating test scores (data leakage).")
print(f"Rows remaining: {len(df):,}")
funnel.append(("After near-duplicates", len(df)))

# ---------------------------------------------------------------------------
# 8. Before/after examples
# ---------------------------------------------------------------------------
heading("8. BEFORE AND AFTER PREPROCESSING (sample)")
examples = pd.concat([
    df[df["target"] == 1].sample(5, random_state=7),
    df[df["target"] == 0].sample(5, random_state=7),
])
examples_out = examples[["text", "clean_text", "target"]].rename(
    columns={"text": "before", "clean_text": "after"})
for _, r in examples_out.iterrows():
    print(f"\n[{r['target']} - {LABEL_NAMES[r['target']]}]")
    print(f"  BEFORE: {r['before']}")
    print(f"  AFTER : {r['after']}")
examples_out.to_csv(OUT_DIR / "before_after_examples.csv", index=False, encoding="utf-8-sig")
(OUT_DIR / "step_by_step_example.txt").write_text("\n".join(step_lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# 9. Statistics before vs after
# ---------------------------------------------------------------------------
heading("9. STATISTICS BEFORE vs AFTER")
raw_tokens = df["text"].str.lower().str.split()
raw_vocab = len(set(w for ws in raw_tokens for w in ws))
clean_vocab = len(set(w for t in df["clean_text"] for w in t.split()))
stats = pd.DataFrame({
    "before": [round(raw_tokens.str.len().mean(), 2), raw_vocab],
    "after": [round(df["clean_text"].str.split().str.len().mean(), 2), clean_vocab],
}, index=["average words per tweet", "vocabulary size (unique words)"])
print(stats.to_string())

counts = df["target"].value_counts().sort_index()
dist = pd.DataFrame({"label": [LABEL_NAMES[i] for i in counts.index], "count": counts.values,
                     "percent": (counts.values / len(df) * 100).round(2)}, index=counts.index)
print("\nClass distribution after cleaning:")
print(dist.to_string())

top_words = {}
for label in [1, 0]:
    c = Counter(w for t in df[df["target"] == label]["clean_text"] for w in t.split())
    top_words[label] = c.most_common(20)
    print(f"\nTop 20 words - {LABEL_NAMES[label]}: {[w for w, _ in top_words[label]]}")

# ---------------------------------------------------------------------------
# 10. Charts
# ---------------------------------------------------------------------------
heading("10. SAVING CHARTS")
fig, ax = plt.subplots(figsize=(8, 4))
names, values = zip(*funnel)
ax.barh(names[::-1], values[::-1], color="#55A868")
for i, v in enumerate(values[::-1]):
    ax.text(v, i, f" {v:,}", va="center")
ax.set_xlim(0, max(values) * 1.12)
ax.set_title("Rows Remaining After Each Cleaning Step")
fig.tight_layout()
fig.savefig(OUT_DIR / "cleaning_steps.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, label, color in zip(axes, [1, 0], ["#DD5144", "#4C72B0"]):
    words, freq = zip(*top_words[label])
    ax.barh(words[::-1], freq[::-1], color=color)
    ax.set_title(f"Top 20 words after cleaning - {LABEL_NAMES[label]}")
    ax.set_xlabel("Frequency")
fig.tight_layout()
fig.savefig(OUT_DIR / "top_words_after_cleaning.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(dist["label"], dist["count"], color=["#4C72B0", "#DD5144"])
for bar, c, p in zip(bars, dist["count"], dist["percent"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{c:,}\n({p}%)",
            ha="center", va="bottom")
ax.set_ylim(0, dist["count"].max() * 1.18)
ax.set_title("Class Distribution After Cleaning")
ax.set_ylabel("Number of tweets")
fig.tight_layout()
fig.savefig(OUT_DIR / "class_distribution_after_cleaning.png", dpi=150)
plt.close(fig)
for f in sorted(OUT_DIR.glob("*")):
    print(f"Saved: {f.relative_to(ROOT)}")

# ---------------------------------------------------------------------------
# 11. Save processed dataset + verify
# ---------------------------------------------------------------------------
heading("11. SAVE AND VERIFY PROCESSED DATASET")
out = df[["id", "keyword", "text", "clean_text", "target"]]
out.to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")
check = pd.read_csv(PROCESSED_PATH, encoding="utf-8-sig", keep_default_na=False)
results = [
    ("File reloads with same number of rows", len(check) == len(out)),
    ("No empty clean_text", (check["clean_text"].str.strip() != "").all()),
    ("No duplicate clean_text", not check["clean_text"].duplicated().any()),
    ("Labels are only 0 and 1", set(check["target"].unique()) <= {0, 1}),
    ("Still at least 5,000 records", len(check) >= 5000),
]
for name, ok in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
print(f"\nSaved: {PROCESSED_PATH.relative_to(ROOT)}  ({len(check):,} rows, columns: {list(check.columns)})")
print("\nPhase 2 complete.")
