"""
download_data.py
-----------------
Downloads the GoEmotions dataset and saves it to data/goemotions_raw.csv
in a unified format (a text column + a labels column with the original
emotion names comma-separated).

Tries two methods, in order:
    1) The HuggingFace `datasets` library - "simplified" version (comes
       with ready-made train/val/test splits, this is the recommended source
       since it's cleaner and easier to work with).
    2) If HuggingFace isn't reachable, falls back to downloading the raw
       CSVs directly from Google Storage and aggregating them.

Run it like this:
    python data/download_data.py
"""

import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

GOOGLE_STORAGE_FILES = [
    "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_1.csv",
    "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_2.csv",
    "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_3.csv",
]

EMOTIONS_ORDER = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]


def download_via_huggingface():
    """Recommended method: the simplified version with ready-made splits."""
    print("[1] Trying to download via the `datasets` library (HuggingFace, simplified split)...")
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")

    frames = []
    for split_name in ["train", "validation", "test"]:
        df = ds[split_name].to_pandas()
        df["split"] = split_name
        # the "labels" column holds a list of ints (0-27) -> convert to names
        df["labels"] = df["labels"].apply(
            lambda ids: ",".join(EMOTIONS_ORDER[i] for i in ids)
        )
        frames.append(df[["text", "labels", "split"]])

    return pd.concat(frames, ignore_index=True)


def download_via_google_storage():
    """Fallback method: download the raw csv (one row per rater) and aggregate it."""
    print("[2] Trying to download the raw CSVs directly from Google Storage and aggregate them...")
    frames = []
    for url in GOOGLE_STORAGE_FILES:
        print(f"    downloading: {url}")
        frames.append(pd.read_csv(url))
    raw_df = pd.concat(frames, ignore_index=True)

    # Each comment (id) has multiple rows (one per rater). We aggregate the
    # votes: any emotion chosen by at least half the raters (minimum 2)
    # becomes a label for that comment.
    emo_cols = [c for c in EMOTIONS_ORDER if c in raw_df.columns]

    def aggregate(group):
        votes = group[emo_cols].sum()
        n_raters = len(group)
        threshold = max(2, n_raters // 2)
        chosen = votes[votes >= threshold].index.tolist()
        return pd.Series({
            "text": group["text"].iloc[0],
            "labels": ",".join(chosen),
        })

    agg_df = raw_df.groupby("id").apply(aggregate).reset_index(drop=True)
    agg_df["split"] = "train"  # no ready-made split here, build_dataset.py will handle splitting
    return agg_df


def main():
    if os.path.exists(config.RAW_DATA_PATH):
        print(f"Data already exists at: {config.RAW_DATA_PATH}")
        print("If you want to re-download it, delete that file first.")
        return

    full_df = None
    try:
        full_df = download_via_huggingface()
    except Exception as e:
        print(f"    First method failed ({e}). Trying the second method...")
        try:
            full_df = download_via_google_storage()
        except Exception as e2:
            raise RuntimeError(
                "Both download methods failed. Make sure you have an internet connection.\n"
                "You can also download it manually from:\n"
                "https://github.com/google-research/google-research/tree/master/goemotions/data\n"
                f"Original error: {e2}"
            )

    full_df.to_csv(config.RAW_DATA_PATH, index=False)
    print(f"Done! Data saved to: {config.RAW_DATA_PATH}")
    print(f"Total rows: {len(full_df)}")


if __name__ == "__main__":
    main()
