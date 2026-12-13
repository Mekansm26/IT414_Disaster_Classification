"""
PHASE 1 - DATASET INSPECTION
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

What this script does:
  1. Loads dataset/tweets.csv
  2. Reports number of records and columns, column types
  3. Finds missing values
  4. Finds duplicate rows and repeated tweet texts (and texts with conflicting labels)
  5. Examines the target labels and class distribution
  6. Shows sample records from each class
  7. Saves charts to results/phase1/
  8. Checks the dataset against the IT414 dataset requirements

Run from the project root folder:
    python src/phase1_inspection.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths (built from this file's location, so the script works from any folder)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "tweets.csv"
OUT_DIR = ROOT / "results" / "phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Print emojis/special characters safely in the Windows terminal
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LABEL_NAMES = {0: "Not Disaster", 1: "Disaster"}

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------------------------
heading("1. LOADING DATASET")
# 'utf-8-sig' removes the invisible BOM character at the start of the file,
# otherwise the first column would be read as '﻿id' instead of 'id'.
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
print(f"File: {DATA_PATH}")
print(f"Number of records (rows, excluding header): {len(df):,}")
print(f"Number of columns: {df.shape[1]}")
print(f"Column names: {list(df.columns)}")
print("\nColumn data types:")
print(df.dtypes.to_string())

# ---------------------------------------------------------------------------
# 2. Missing values
# ---------------------------------------------------------------------------
heading("2. MISSING VALUES")
missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": (df.isna().mean() * 100).round(2),
})
print(missing.to_string())
empty_text = (df["text"].astype(str).str.strip() == "").sum()
print(f"\nTweets whose text is blank/whitespace only: {empty_text}")

# ---------------------------------------------------------------------------
# 3. Duplicates
# ---------------------------------------------------------------------------
heading("3. DUPLICATES")
print(f"Fully duplicated rows (all columns incl. id): {df.duplicated().sum()}")
print(f"Duplicated rows ignoring the 'id' column:    {df.drop(columns='id').duplicated().sum()}")
dup_text_mask = df["text"].duplicated(keep=False)
print(f"Rows whose tweet text appears more than once: {dup_text_mask.sum()}")
print(f"Extra copies of repeated texts (would be removed): {df['text'].duplicated().sum()}")

labels_per_text = df.groupby("text")["target"].nunique()
conflicting = labels_per_text[labels_per_text > 1].index
print(f"Repeated texts that have CONFLICTING labels (0 and 1): {len(conflicting)}")
if len(conflicting) > 0:
    print("\nConflicting examples:")
    print(df[df["text"].isin(conflicting)][["id", "keyword", "text", "target"]]
          .sort_values("text").to_string(index=False))

print("\nMost repeated tweet texts:")
print(df["text"].value_counts().head(5).to_string())

# ---------------------------------------------------------------------------
# 4. Labels / class distribution
# ---------------------------------------------------------------------------
heading("4. TARGET LABELS")
print(f"Unique values in 'target': {sorted(int(v) for v in df["target"].unique())}")
counts = df["target"].value_counts().sort_index()
dist = pd.DataFrame({
    "label": [LABEL_NAMES[i] for i in counts.index],
    "count": counts.values,
    "percent": (counts.values / len(df) * 100).round(2),
}, index=counts.index)
print(dist.to_string())
ratio = counts.max() / counts.min()
print(f"\nImbalance ratio (majority / minority): {ratio:.2f} : 1")

heading("4b. KEYWORD COLUMN")
print(f"Unique keywords: {df['keyword'].nunique()}")
kw_rate = df.groupby("keyword")["target"].agg(["count", "mean"])
kw_rate["mean"] = (kw_rate["mean"] * 100).round(1)
kw_rate = kw_rate.rename(columns={"mean": "percent_disaster"})
print("\nKeywords with the highest share of disaster tweets:")
print(kw_rate.sort_values("percent_disaster", ascending=False).head(10).to_string())
print("\nKeywords with the lowest share of disaster tweets:")
print(kw_rate.sort_values("percent_disaster").head(10).to_string())

# ---------------------------------------------------------------------------
# 5. Text length statistics
# ---------------------------------------------------------------------------
heading("5. TEXT LENGTH STATISTICS")
df["char_length"] = df["text"].astype(str).str.len()
df["word_count"] = df["text"].astype(str).str.split().str.len()
print(df.groupby("target")[["char_length", "word_count"]].describe().round(1).T.to_string())
url_share = df["text"].str.contains(r"https?://", regex=True).mean() * 100
print(f"\nTweets containing a URL: {url_share:.1f}%")

# ---------------------------------------------------------------------------
# 6. Sample records
# ---------------------------------------------------------------------------
heading("6. SAMPLE RECORDS")
print("First 5 rows:")
print(df[["id", "keyword", "location", "text", "target"]].head().to_string(index=False))
for label, name in LABEL_NAMES.items():
    print(f"\nRandom samples labelled {label} ({name}):")
    print(df[df["target"] == label][["keyword", "text"]]
          .sample(5, random_state=42).to_string(index=False))

# ---------------------------------------------------------------------------
# 7. Visualizations
# ---------------------------------------------------------------------------
heading("7. SAVING VISUALIZATIONS")

# 7a. Class distribution bar chart
fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(dist["label"], dist["count"], color=["#4C72B0", "#DD5144"])
for bar, c, p in zip(bars, dist["count"], dist["percent"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{c:,}\n({p}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_title("Class Distribution of Tweets")
ax.set_ylabel("Number of tweets")
ax.set_ylim(0, dist["count"].max() * 1.18)
fig.tight_layout()
fig.savefig(OUT_DIR / "class_distribution.png", dpi=150)
plt.close(fig)

# 7b. Tweet length distribution by class
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, title in zip(axes, ["char_length", "word_count"],
                          ["Characters per tweet", "Words per tweet"]):
    for label, color in zip([0, 1], ["#4C72B0", "#DD5144"]):
        sns.histplot(df[df["target"] == label][col], ax=ax, color=color, alpha=0.5,
                     stat="density", bins=30, label=LABEL_NAMES[label])
    ax.set_title(title)
    ax.legend()
fig.suptitle("Tweet Length Distribution by Class")
fig.tight_layout()
fig.savefig(OUT_DIR / "text_length_distribution.png", dpi=150)
plt.close(fig)

# 7c. Missing values chart
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(missing.index, missing["missing_count"], color="#8172B2")
for i, v in enumerate(missing["missing_count"]):
    ax.text(i, v, str(v), ha="center", va="bottom")
ax.set_title("Missing Values per Column")
ax.set_ylabel("Missing count")
fig.tight_layout()
fig.savefig(OUT_DIR / "missing_values.png", dpi=150)
plt.close(fig)

# 7d. Top keywords for each class
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, label, color in zip(axes, [1, 0], ["#DD5144", "#4C72B0"]):
    top = df[df["target"] == label]["keyword"].value_counts().head(15)
    ax.barh(top.index[::-1], top.values[::-1], color=color)
    ax.set_title(f"Top 15 keywords - {LABEL_NAMES[label]}")
    ax.set_xlabel("Count")
fig.tight_layout()
fig.savefig(OUT_DIR / "top_keywords.png", dpi=150)
plt.close(fig)

for f in sorted(OUT_DIR.glob("*.png")):
    print(f"Saved: {f.relative_to(ROOT)}")

# ---------------------------------------------------------------------------
# 8. Requirement check
# ---------------------------------------------------------------------------
heading("8. IT414 DATASET REQUIREMENT CHECK")
checks = [
    ("At least 5,000 records (excluding header)", len(df) >= 5000, f"{len(df):,} records"),
    ("Text is the primary input feature", "text" in df.columns, "column 'text'"),
    ("Predefined labels for supervised learning", df["target"].notna().all(),
     f"column 'target' with values {sorted(int(v) for v in df["target"].unique())}"),
    ("No missing text or labels", df["text"].notna().all() and df["target"].notna().all(),
     "text and target fully filled"),
]
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ->  {detail}")
print("\nNotes for later phases:")
print(f" - Classes are imbalanced ({ratio:.2f}:1), so precision/recall/F1 matter more than accuracy.")
print(f" - {df['text'].duplicated().sum()} repeated texts will be removed in Phase 2 "
      f"({len(conflicting)} of them have conflicting labels).")
print(" - 'location' has many missing values and is not needed (text is the input).")
print("\nPhase 1 complete.")
