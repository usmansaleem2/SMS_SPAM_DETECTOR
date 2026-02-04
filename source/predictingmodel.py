import argparse
import json
from collections import Counter
from pathlib import Path
import re

MODEL_PATH = Path("models/naive_bayes_spam_model.json")
TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m source.train")
    with MODEL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_one(model, text: str):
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

    label = "SPAM" if log_spam > log_ham else "HAM"
    return label, log_spam, log_ham


def main():
    model = load_model()

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default=None, help="Message text to classify")
    args = parser.parse_args()

    text = args.text
    if not text:
        text = input("Paste SMS message: ").strip()

    label, log_spam, log_ham = predict_one(model, text)
    print("\nMessage:", text)
    print("Prediction:", label)
    print(f"Scores: log_spam={log_spam:.2f}, log_ham={log_ham:.2f}")


if __name__ == "__main__":
    main()