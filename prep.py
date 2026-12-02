
"""Shared preprocessing for the Steam review sentiment project.
 
Reads the raw review CSV, cleans text, removes duplicates, filters very short
reviews, caps reviews per game, derives numeric features, and splits the data
BY GAME (app_id) so test games are never seen during training.
 
Usage: python3 -I prep.py <raw_csv> <out_dir>
"""
import re
import sys
import numpy as np
import pandas as pd
 
SEED = 42
MIN_WORDS = 5          # drop reviews shorter than this 
MAX_PER_GAME = 3000    # max reviews so big games dont dominate
 
 
def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)       # urls
    s = re.sub(r"[^a-z0-9!?'\s]", " ", s)                # keep letters, digits, ! ? '
    return re.sub(r"\s+", " ", s).strip()
 
 
def main(raw_csv, out_dir):
    df = pd.read_csv(raw_csv, low_memory=False)
    df["content"] = df["content"].fillna("").astype(str)
    df["label"] = (df["is_positive"] == "Positive").astype(int)
    n0 = len(df)
 
    # numeric features derived from the RAW text
    raw = df["content"]
    df["n_chars"] = raw.str.len()
    df["n_words"] = raw.str.split().str.len().fillna(0)
    df["excl_ratio"] = raw.str.count("!") / df["n_chars"].clip(lower=1)
    df["caps_ratio"] = raw.str.count(r"[A-Z]") / df["n_chars"].clip(lower=1)
    df["avg_word_len"] = df["n_chars"] / df["n_words"].clip(lower=1)
 
    df["text"] = raw.map(clean_text)
    df = df[df["text"].str.len() > 0]
    n_empty = n0 - len(df)
 
    df["clean_words"] = df["text"].str.split().str.len()
    df = df[df["clean_words"] >= MIN_WORDS]
    n_short = n0 - n_empty - len(df)
 
    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    n_dup = before - len(df)
 
    # cap per game
    df = df.sample(frac=1, random_state=SEED)                      # shuffle
    df = df[df.groupby("app_id").cumcount() < MAX_PER_GAME].reset_index(drop=True)
 
    # split by game: 35 train / 5 val / 10 test (games with >=1 kept review)
    games = np.array(sorted(df["app_id"].unique()))
    rng = np.random.RandomState(SEED)
    rng.shuffle(games)
    n = len(games)
    n_test, n_val = round(n * 0.2), round(n * 0.1)
    test_g, val_g, train_g = games[:n_test], games[n_test:n_test + n_val], games[n_test + n_val:]
    df["split"] = np.where(df.app_id.isin(test_g), "test",
                   np.where(df.app_id.isin(val_g), "val", "train"))
 
    keep = ["app_id", "label", "text", "n_chars", "n_words", "excl_ratio",
            "caps_ratio", "avg_word_len", "split"]
    df[keep].to_csv(f"{out_dir}/clean.csv", index=False)
 
    print(f"raw rows: {n0}")
    print(f"dropped empty: {n_empty}, too short (<{MIN_WORDS} words): {n_short}, duplicates: {n_dup}")
    print(f"after per-game cap ({MAX_PER_GAME}): {len(df)} rows over {n} games")
    print(df.groupby("split").agg(rows=("label", "size"), games=("app_id", "nunique"),
                                  pos_rate=("label", "mean")).round(3).to_string())
 
 
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
