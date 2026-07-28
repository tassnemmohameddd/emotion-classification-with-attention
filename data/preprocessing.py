"""
preprocessing.py
-----------------
Responsible for:
    1. Cleaning the text (clean_text)
    2. Building the Tokenizer and turning text into numbers (sequences)
    3. Padding so every sentence has the same length
    4. Encoding the labels (LabelEncoder) and converting them to one-hot

This module is used both during training (train.py) and at inference
time (app), so any new text gets converted into the exact same shape
the model was trained on.
"""

import os
import re
import pickle
import sys

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# regex patterns for cleaning - compiled once for performance
URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HTML_ENTITY_RE = re.compile(r"&\w+;")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s']")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text):
    """
    Full text cleaning before tokenization:
        - lowercase
        - strip URLs and mentions (@user)
        - strip [NAME] and anything in square brackets (GoEmotions uses these as masks)
        - strip any non-English-letter / non-space / non-apostrophe character
        - collapse extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HTML_ENTITY_RE.sub(" ", text)
    text = re.sub(r"\[.*?\]", " ", text)  # e.g. [NAME], [RELIGION]
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def build_tokenizer(texts, max_vocab_size=config.MAX_VOCAB_SIZE):
    """Builds a brand-new Tokenizer from scratch"""
    tokenizer = Tokenizer(num_words=max_vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(texts, tokenizer, max_len=config.MAX_SEQUENCE_LENGTH):
    """Converts a list of sentences (text) into a padded numpy array ready for the model"""
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return padded


def save_tokenizer(tokenizer, path=config.TOKENIZER_PATH):
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)


def load_tokenizer(path=config.TOKENIZER_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_label_encoder(label_encoder, path=config.LABEL_ENCODER_PATH):
    with open(path, "wb") as f:
        pickle.dump(label_encoder, f)


def load_label_encoder(path=config.LABEL_ENCODER_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_and_prepare_data(csv_path=config.CLEAN_DATA_PATH, fit_new_tokenizer=True):
    """
    Reads data/goemotions_6class.csv and returns everything ready for training:
    X_train, X_val, X_test, y_train, y_val, y_test, tokenizer, label_encoder

    If fit_new_tokenizer=True: builds a new tokenizer and label_encoder and saves them.
    If False: loads the ones already saved (useful when retraining or evaluating only).
    """
    df = pd.read_csv(csv_path)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    if fit_new_tokenizer:
        tokenizer = build_tokenizer(train_df["clean_text"].tolist())
        label_encoder = LabelEncoder()
        label_encoder.fit(config.TARGET_EMOTIONS)
        save_tokenizer(tokenizer)
        save_label_encoder(label_encoder)
    else:
        tokenizer = load_tokenizer()
        label_encoder = load_label_encoder()

    X_train = texts_to_padded_sequences(train_df["clean_text"].tolist(), tokenizer)
    X_val = texts_to_padded_sequences(val_df["clean_text"].tolist(), tokenizer)
    X_test = texts_to_padded_sequences(test_df["clean_text"].tolist(), tokenizer)

    y_train = label_encoder.transform(train_df["emotion"].tolist())
    y_val = label_encoder.transform(val_df["emotion"].tolist())
    y_test = label_encoder.transform(test_df["emotion"].tolist())

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "train_texts": train_df["clean_text"].tolist(),
        "val_texts": val_df["clean_text"].tolist(),
        "test_texts": test_df["clean_text"].tolist(),
        "tokenizer": tokenizer,
        "label_encoder": label_encoder,
    }


if __name__ == "__main__":
    # quick smoke test
    data = load_and_prepare_data()
    print("X_train shape:", data["X_train"].shape)
    print("y_train shape:", data["y_train"].shape)
    print("Vocabulary size:", len(data["tokenizer"].word_index))
