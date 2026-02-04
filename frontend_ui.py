import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from collections import Counter
import re

# =========================
# MODEL PATH
# =========================
MODEL_PATH = Path("models/naive_bayes_spam_model.json")
TOKEN_RE = re.compile(r"[a-z0-9']+")

# =========================
# THEMES
# =========================
LIGHT_THEME = {
    "BG": "#f3f4f6",
    "PANEL": "#ffffff",
    "FG": "#1f2937",
    "MUTED": "#6b7280",
    "ACCENT": "#2563eb",
    "DANGER": "#dc2626",
    "TEXT_BG": "#ffffff",
    "BORDER": "#d1d5db",
    "BTN_BG": "#2563eb",
    "BTN_FG": "white",
    "BTN_BG_HOVER": "#1d4ed8",
    "CLEAR_BTN_BG": "#e5e7eb",
    "CLEAR_BTN_FG": "#1f2937",
    "CLEAR_BTN_HOVER": "#6b7280",
    "TOGGLE_BTN_BG": "#2563eb",
    "TOGGLE_BTN_FG": "white",
    "TOGGLE_BTN_HOVER": "#1d4ed8",
    "RESULT_BG": "#f9fafb"
}

DARK_THEME = {
    "BG": "#0b1220",
    "PANEL": "#111a2e",
    "FG": "#e8eefc",
    "MUTED": "#a7b4d6",
    "ACCENT": "#22c55e",
    "DANGER": "#ef4444",
    "TEXT_BG": "#0a1020",
    "BORDER": "#23304f",
    "BTN_BG": "#1f7a3f",
    "BTN_FG": "white",
    "BTN_BG_HOVER": "#166534",
    "CLEAR_BTN_BG": "#24314f",
    "CLEAR_BTN_FG": "white",
    "CLEAR_BTN_HOVER": "#1f7a3f",
    "TOGGLE_BTN_BG": "#1f7a3f",
    "TOGGLE_BTN_FG": "white",
    "TOGGLE_BTN_HOVER": "#166534",
    "RESULT_BG": "#111a2e"
}

# =========================
# HELPER FUNCTIONS
# =========================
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

# =========================
# BUTTON MAKER
# =========================
def make_button(parent, text, command, bg, fg, hover_bg):
    """Creates a clickable label button with hover effect."""
    btn = tk.Label(parent, text=text, bg=bg, fg=fg,
                   font=("Segoe UI", 10, "bold"), bd=0, relief="raised", padx=14, pady=6, cursor="hand2")
    btn.bind("<Button-1>", lambda e: command())
    btn.bind("<Enter>", lambda e: btn.configure(bg=hover_bg))
    btn.bind("<Leave>", lambda e: btn.configure(bg=bg))
    return btn

# =========================
# MAIN APP
# =========================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SMS Spam Detector")
        self.geometry("720x460")

        self.model = load_model()
        self.theme = LIGHT_THEME

        # Header
        self.header = tk.Frame(self)
        self.header.pack(fill="x", padx=20, pady=(20, 10))

        self.title_label = tk.Label(self.header, text="SMS Spam Detector", font=("Segoe UI", 20, "bold"))
        self.title_label.pack(anchor="w")

        self.sub_label = tk.Label(self.header, text="Naive Bayes Classifier • Desktop ML Application", font=("Segoe UI", 10))
        self.sub_label.pack(anchor="w", pady=(4, 0))

        # Toggle theme button
        self.toggle_btn = make_button(self.header, "Toggle Theme", self.toggle_theme,
                                      self.theme["TOGGLE_BTN_BG"], self.theme["TOGGLE_BTN_FG"], self.theme["TOGGLE_BTN_HOVER"])
        self.toggle_btn.pack(anchor="ne", side="right")

        # Main Panel
        self.panel = tk.Frame(self)
        self.panel.pack(fill="both", expand=True, padx=20, pady=10)

        tk.Label(self.panel, text="Enter SMS Message", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(16, 6))

        self.text = tk.Text(self.panel, height=9, relief="solid", bd=1)
        self.text.pack(padx=16, pady=(0, 14), fill="x")

        # Buttons row
        self.btn_row = tk.Frame(self.panel)
        self.btn_row.pack(fill="x", padx=16, pady=(0, 14))

        self.predict_btn = make_button(self.btn_row, "Predict", self.on_predict,
                                       self.theme["BTN_BG"], self.theme["BTN_FG"], self.theme["BTN_BG_HOVER"])
        self.predict_btn.pack(side="left", padx=(0,5))

        self.clear_btn = make_button(self.btn_row, "Clear", self.on_clear,
                                     self.theme["CLEAR_BTN_BG"], self.theme["CLEAR_BTN_FG"], self.theme["CLEAR_BTN_HOVER"])
        self.clear_btn.pack(side="left", padx=(5,0))

        # Result Panel
        self.result_panel = tk.Frame(self.panel, relief="solid", bd=1)
        self.result_panel.pack(fill="x", padx=16, pady=(0, 16))

        self.out = tk.Label(self.result_panel, text="Prediction: -", font=("Segoe UI", 14, "bold"))
        self.out.pack(anchor="w", padx=14, pady=(12, 4))
        self.score = tk.Label(self.result_panel, text="Scores: -", font=("Consolas", 10))
        self.score.pack(anchor="w", padx=14, pady=(0, 12))

        # Example text
        self.text.insert("1.0", "Congratulations! You have won a free prize. Call now to claim.")

        # Apply theme
        self.apply_theme()

    # =========================
    # THEME FUNCTIONS
    # =========================
    def apply_theme(self):
        t = self.theme
        # Window
        self.configure(bg=t["BG"])

        # Header
        self.header.configure(bg=t["BG"])
        self.title_label.configure(bg=t["BG"], fg=t["FG"])
        self.sub_label.configure(bg=t["BG"], fg=t["MUTED"])

        # Panel
        self.panel.configure(bg=t["PANEL"])
        for widget in self.panel.winfo_children():
            if isinstance(widget, tk.Label):
                widget.configure(bg=t["PANEL"], fg=t["FG"])
        self.text.configure(bg=t["TEXT_BG"], fg=t["FG"], insertbackground=t["FG"])

        # Result panel
        self.result_panel.configure(bg=t["RESULT_BG"])
        self.out.configure(bg=t["RESULT_BG"], fg=t["FG"])
        self.score.configure(bg=t["RESULT_BG"], fg=t["MUTED"])

        # Update buttons colors
        self.predict_btn.configure(bg=t["BTN_BG"], fg=t["BTN_FG"])
        self.clear_btn.configure(bg=t["CLEAR_BTN_BG"], fg=t["CLEAR_BTN_FG"])
        self.toggle_btn.configure(bg=t["TOGGLE_BTN_BG"], fg=t["TOGGLE_BTN_FG"])

    def toggle_theme(self):
        self.theme = DARK_THEME if self.theme == LIGHT_THEME else LIGHT_THEME
        self.apply_theme()

    # =========================
    # BUTTON FUNCTIONS
    # =========================
    def on_clear(self):
        self.text.delete("1.0", tk.END)
        self.out.config(text="Prediction: -", fg=self.theme["FG"])
        self.score.config(text="Scores: -")

    def on_predict(self):
        msg = self.text.get("1.0", tk.END).strip()
        if not msg:
            messagebox.showerror("Error", "Please enter a message.")
            return
        label, ls, lh = predict_one(self.model, msg)
        if label == "SPAM":
            self.out.config(text=f"Prediction: {label}", fg=self.theme["DANGER"])
        else:
            self.out.config(text=f"Prediction: {label}", fg=self.theme["ACCENT"])
        self.score.config(text=f"Scores: log_spam={ls:.2f}   log_ham={lh:.2f}")

# =========================
# RUN
# =========================
if __name__ == "__main__":
    App().mainloop()

