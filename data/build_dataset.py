"""
build_dataset.py
-----------------
Takes data/goemotions_raw.csv (columns: text, labels [comma-separated
names], split) and produces data/goemotions_6class.csv, ready for
training, containing only:
    - text     : the sentence (lightly cleaned - just extra whitespace,
                  no major changes here)
    - emotion  : one of the 6 target classes (joy/sadness/anger/fear/surprise/disgust)
    - split    : train / validation / test

Filtering rules:
    - Any sentence whose labels don't include any of the 6 target
      emotions -> dropped.
    - Any sentence whose labels resolve to more than one target class
      (conflicting) -> dropped (since we're doing multi-class, not multi-label).
    - Any sentence that's empty after cleaning -> dropped.

Run it like this (after running download_data.py):
    python data/build_dataset.py
"""

import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from label_mapping import map_label_list, TARGET_EMOTIONS


def clean_text_light(text):
    """Light cleanup before saving (full cleaning happens in preprocessing.py at training time)."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.split()).strip()


def build():
    if not os.path.exists(config.RAW_DATA_PATH):
        raise FileNotFoundError(
            f"No raw data file found at {config.RAW_DATA_PATH}\n"
            "Run this first: python data/download_data.py"
        )

    df = pd.read_csv(config.RAW_DATA_PATH)
    df["text"] = df["text"].apply(clean_text_light)
    df = df[df["text"].str.len() > 0]

    def resolve_label(labels_str):
        if not isinstance(labels_str, str) or labels_str.strip() == "":
            return None
        label_list = [l.strip() for l in labels_str.split(",") if l.strip()]
        mapped = map_label_list(label_list)
        if len(mapped) == 1:
            return next(iter(mapped))
        return None  # no clear class, or conflicting -> drop it

    df["emotion"] = df["labels"].apply(resolve_label)
    clean_df = df[df["emotion"].notna()].copy()

    # If the data doesn't have a ready-made split column (the Google
    # Storage fallback case), we build a stratified split ourselves.
    if "split" not in clean_df.columns or clean_df["split"].nunique() == 1:
        from sklearn.model_selection import train_test_split

        train_df, temp_df = train_test_split(
            clean_df, test_size=(config.VALIDATION_SPLIT + config.TEST_SPLIT),
            stratify=clean_df["emotion"], random_state=config.RANDOM_SEED,
        )
        rel_test = config.TEST_SPLIT / (config.VALIDATION_SPLIT + config.TEST_SPLIT)
        val_df, test_df = train_test_split(
            temp_df, test_size=rel_test,
            stratify=temp_df["emotion"], random_state=config.RANDOM_SEED,
        )
        train_df["split"] = "train"
        val_df["split"] = "validation"
        test_df["split"] = "test"
        clean_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    final_df = clean_df[["text", "emotion", "split"]].reset_index(drop=True)
    final_df.to_csv(config.CLEAN_DATA_PATH, index=False)

    print(f"Final dataset created at: {config.CLEAN_DATA_PATH}")
    print(f"Total sentences after filtering: {len(final_df)}")
    print("\nClass distribution:")
    print(final_df["emotion"].value_counts().reindex(TARGET_EMOTIONS))
    print("\nSplit distribution:")
    print(final_df["split"].value_counts())

    return final_df


if __name__ == "__main__":
    build()
