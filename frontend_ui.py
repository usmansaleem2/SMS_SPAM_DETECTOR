import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from collections import Counter
import re

MODEL_PATH = Path("models/naive_bayes_spam_model.json")
TOKEN_RE = re.compile(r"[a-z0-9']+")

# =========================
# CLASSICAL THEME (Light)
# =========================
BG = "#f3f4f6"          # window background
PANEL = "#ffffff"       # panel background
FG = "#1f2937"          # main text (dark gray)
MUTED = "#6b7280"       # secondary text
ACCENT = "#2563eb"      # blue (ham)
DANGER = "#dc2626"      # red (spam)
TEXT_BG = "#ffffff"     # text box
BORDER = "#d1d5db"      # border
BTN_BG = "#2563eb"      # button
BTN_BG_HOVER = "#1d4ed8"


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m source.train")
    return json.load(MODEL_PATH.open("r", encoding="utf-8"))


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


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SMS Spam Detector")
        self.geometry("720x460")
        self.configure(bg=BG)

        self.model = load_model()

        # ---------------- Header ----------------
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=20, pady=(20, 10))

        tk.Label(
            header,
            text="SMS Spam Detector",
            font=("Segoe UI", 20, "bold"),
            fg=FG,
            bg=BG
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Naive Bayes Classifier • Desktop ML Application",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=BG
        ).pack(anchor="w", pady=(4, 0))

        # ---------------- Main Panel ----------------
        panel = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        panel.pack(fill="both", expand=True, padx=20, pady=10)

        tk.Label(
            panel,
            text="Enter SMS Message",
            font=("Segoe UI", 11, "bold"),
            fg=FG,
            bg=PANEL
        ).pack(anchor="w", padx=16, pady=(16, 6))

        self.text = tk.Text(
            panel,
            height=9,
            bg=TEXT_BG,
            fg=FG,
            insertbackground=FG,
            relief="solid",
            bd=1,
            highlightbackground=BORDER
        )
        self.text.pack(padx=16, pady=(0, 14), fill="x")

        # ---------------- Buttons ----------------
        btn_row = tk.Frame(panel, bg=PANEL)
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        self.predict_btn = tk.Button(
            btn_row,
            text="Predict",
            command=self.on_predict,
            bg=BTN_BG,
            fg="white",
            relief="flat",
            padx=18,
            pady=8,
            font=("Segoe UI", 10, "bold")
        )
        self.predict_btn.pack(side="left")

        clear_btn = tk.Button(
            btn_row,
            text="Clear",
            command=self.on_clear,
            bg="#e5e7eb",
            fg=FG,
            relief="flat",
            padx=18,
            pady=8,
            font=("Segoe UI", 10)
        )
        clear_btn.pack(side="left", padx=(10, 0))

        # ---------------- Result Panel ----------------
        result = tk.Frame(panel, bg="#f9fafb", highlightbackground=BORDER, highlightthickness=1)
        result.pack(fill="x", padx=16, pady=(0, 16))

        self.out = tk.Label(
            result,
            text="Prediction: -",
            font=("Segoe UI", 14, "bold"),
            fg=FG,
            bg="#f9fafb"
        )
        self.out.pack(anchor="w", padx=14, pady=(12, 4))

        self.score = tk.Label(
            result,
            text="Scores: -",
            font=("Consolas", 10),
            fg=MUTED,
            bg="#f9fafb"
        )
        self.score.pack(anchor="w", padx=14, pady=(0, 12))

        # Example text
        self.text.insert(
            "1.0",
            "Congratulations! You have won a free prize. Call now to claim."
        )

        # Hover effect
        self.predict_btn.bind(
            "<Enter>",
            lambda e: self.predict_btn.configure(bg=BTN_BG_HOVER)
        )
        self.predict_btn.bind(
            "<Leave>",
            lambda e: self.predict_btn.configure(bg=BTN_BG)
        )

    def on_clear(self):
        self.text.delete("1.0", tk.END)
        self.out.config(text="Prediction: -", fg=FG)
        self.score.config(text="Scores: -")

    def on_predict(self):
        msg = self.text.get("1.0", tk.END).strip()
        if not msg:
            messagebox.showerror("Error", "Please enter a message.")
            return

        label, ls, lh = predict_one(self.model, msg)

        if label == "SPAM":
            self.out.config(text=f"Prediction: {label}", fg=DANGER)
        else:
            self.out.config(text=f"Prediction: {label}", fg=ACCENT)

        self.score.config(text=f"Scores: log_spam={ls:.2f}   log_ham={lh:.2f}")


if __name__ == "__main__":
    App().mainloop()