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
