from __future__ import annotations

import json
import math
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


DATA_DIR = Path("data")
MODELS_DIR = Path("models")
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = DATA_DIR / "smsspamcollection.zip"
RAW_PATH = DATA_DIR / "SMSSpamCollection"

MODEL_PATH = MODELS_DIR / "naive_bayes_spam_model.json"

TOKEN_RE = re.compile(r"[a-z0-9']+")


def download_and_extract():
    if RAW_PATH.exists():
        return

    if not ZIP_PATH.exists():
        print(f"Downloading dataset to {ZIP_PATH} ...")
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)

    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)

    if not RAW_PATH.exists():
        raise RuntimeError("Extraction failed: SMSSpamCollection not found.")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    return TOKEN_RE.findall(text)


def load_dataset():
    """
    Returns list of (label, text)
    label is "spam" or "ham"
    """
    rows = []
    with RAW_PATH.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # format: label \t message
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            label, msg = parts[0], parts[1]
            if label not in ("spam", "ham"):
                continue
            rows.append((label, msg))
    return rows


def train_test_split(rows, test_size=0.2, seed=42):
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    n = len(rows)
    split = int(n * (1 - test_size))
    return rows[:split], rows[split:]


def build_vocabulary(train_rows, max_vocab=3000, min_word_freq=2):
    """
    Build vocab from training set only:
    - count all tokens
    - keep top max_vocab tokens with freq >= min_word_freq
    """
    total = Counter()
    for label, msg in train_rows:
        total.update(tokenize(msg))

    # filter rare
    items = [(w, c) for w, c in total.items() if c >= min_word_freq]
    items.sort(key=lambda x: x[1], reverse=True)
    vocab = [w for w, c in items[:max_vocab]]
    return vocab


def train_naive_bayes(train_rows, vocab):
    """
    Multinomial Naive Bayes with Laplace smoothing.
    We store log probabilities for each word in vocab for spam and ham.
    """
    vocab_set = set(vocab)

    spam_counts = Counter()
    ham_counts = Counter()
    spam_msgs = 0
    ham_msgs = 0

    for label, msg in train_rows:
        tokens = tokenize(msg)
        if label == "spam":
            spam_msgs += 1
            spam_counts.update(t for t in tokens if t in vocab_set)
        else:
            ham_msgs += 1
            ham_counts.update(t for t in tokens if t in vocab_set)

    n_train = len(train_rows)
    log_prior_spam = math.log(spam_msgs / n_train)
    log_prior_ham = math.log(ham_msgs / n_train)

    V = len(vocab)
    spam_total_words = sum(spam_counts.values())
    ham_total_words = sum(ham_counts.values())

    # Laplace smoothing:
    # P(word|class) = (count(word,class)+1) / (total_words_class + V)
    log_prob_spam = {}
    log_prob_ham = {}

    denom_spam = spam_total_words + V
    denom_ham = ham_total_words + V

    for w in vocab:
        log_prob_spam[w] = math.log((spam_counts[w] + 1) / denom_spam)
        log_prob_ham[w] = math.log((ham_counts[w] + 1) / denom_ham)

    return {
        "vocab": vocab,
        "log_prior_spam": log_prior_spam,
        "log_prior_ham": log_prior_ham,
        "log_prob_spam": log_prob_spam,
        "log_prob_ham": log_prob_ham,
    }


def predict_one(model, text: str) -> tuple[str, float, float]:
    vocab_set = set(model["vocab"])
    tokens = [t for t in tokenize(text) if t in vocab_set]
    token_counts = Counter(tokens)

    log_spam = model["log_prior_spam"]
    log_ham = model["log_prior_ham"]

    lp_spam = model["log_prob_spam"]
    lp_ham = model["log_prob_ham"]

    for w, c in token_counts.items():
        log_spam += c * lp_spam[w]
        log_ham += c * lp_ham[w]

    label = "spam" if log_spam > log_ham else "ham"
    return label, log_spam, log_ham


def evaluate(model, test_rows):
    tp = fp = tn = fn = 0

    for true_label, msg in test_rows:
        pred, _, _ = predict_one(model, msg)
        if true_label == "spam" and pred == "spam":
            tp += 1
        elif true_label == "ham" and pred == "spam":
            fp += 1
        elif true_label == "ham" and pred == "ham":
            tn += 1
        elif true_label == "spam" and pred == "ham":
            fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "test_size": total,
    }


def main():
    print("Starting SMS Spam Detector training...")  # new log
    download_and_extract()
    rows = load_dataset()
    print(f"Loaded messages: {len(rows)}")

    # Calculate average message length
    avg_len = sum(len(msg) for _, msg in rows) / len(rows)
    print(f"Average message length: {avg_len:.2f} characters")  # new info

    train_rows, test_rows = train_test_split(rows, test_size=0.2, seed=42)
    print(f"Training on {len(train_rows)} messages, testing on {len(test_rows)} messages")  # new log

    vocab = build_vocabulary(train_rows, max_vocab=3000, min_word_freq=2)
    print(f"Vocabulary size: {len(vocab)}")

    core_model = train_naive_bayes(train_rows, vocab)
    print("Model training completed.")  # new log

    metrics = evaluate(core_model, test_rows)
    print("\n=== Evaluation (Test Set) ===")
    print("Confusion Matrix:", metrics["confusion_matrix"])
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1       : {metrics['f1']:.4f}")

    # Save everything needed
    saved = {
        "model_type": "multinomial_naive_bayes",
        "vocab": core_model["vocab"],
        "log_prior_spam": core_model["log_prior_spam"],
        "log_prior_ham": core_model["log_prior_ham"],
        "log_prob_spam": core_model["log_prob_spam"],
        "log_prob_ham": core_model["log_prob_ham"],
        "metrics_test": metrics,
        "average_message_length": avg_len  # new field
    }

    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)  # added indent for readability

    print(f"\nSaved model to: {MODEL_PATH}")
    print("Training and evaluation done successfully.")  # new log

if __name__ == "__main__":
    main()