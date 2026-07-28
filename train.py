"""
train.py
--------
Main training script. Trains any of the four models in the project:
    lstm | gru | bilstm_attention | transformer

Usage examples:
    python train.py --model lstm
    python train.py --model gru
    python train.py --model bilstm_attention
    python train.py --model transformer
    python train.py --model all          # trains all four, one after another

Trained models are saved in saved_models/, and each model's training
history is saved alongside it (useful for plotting loss/accuracy curves later).
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
import utils
from data.preprocessing import load_and_prepare_data
from embeddings.load_embeddings import load_glove_index, build_embedding_matrix


def compute_class_weights(y_train, num_classes=config.NUM_CLASSES):
    """
    Computes a weight for each class inversely proportional to how many
    samples it has: a rare class (like fear) gets a higher weight, and a
    common class (like joy) gets a lower weight, so the model doesn't
    just learn to always predict the majority class.
    Returns a dict shaped like: {0: weight0, 1: weight1, ...}, which is
    the format Keras expects in fit(class_weight=...).
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Class weights (to handle class imbalance):")
    for c, w in weight_dict.items():
        print(f"    class {c}: {w:.3f}")
    return weight_dict


def train_keras_model(model_name):
    """Trains any of LSTM / GRU / BiLSTM+Attention (same pipeline for all three)."""
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    print(f"\n{'='*60}\nStarting training: {model_name}\n{'='*60}")
    utils.set_seeds()

    # We only build the tokenizer once (on the first model trained); the
    # rest reuse the saved tokenizer so results stay comparable.
    fit_new = not os.path.exists(config.TOKENIZER_PATH)
    data = load_and_prepare_data(fit_new_tokenizer=fit_new)

    class_weight_dict = compute_class_weights(data["y_train"])

    tokenizer = data["tokenizer"]
    vocab_size = min(config.MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)

    embeddings_index = load_glove_index()
    embedding_matrix = build_embedding_matrix(tokenizer, embeddings_index)

    if model_name == "lstm":
        from models.lstm_model import build_lstm_model
        model = build_lstm_model(vocab_size, embedding_matrix)
    elif model_name == "gru":
        from models.gru_model import build_gru_model
        model = build_gru_model(vocab_size, embedding_matrix)
    elif model_name == "bilstm_attention":
        from models.bilstm_attention_model import build_bilstm_attention_model
        model, _ = build_bilstm_attention_model(vocab_size, embedding_matrix)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = utils.get_model_path(model_name)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1,
    )

    with open(utils.get_history_path(model_name), "wb") as f:
        pickle.dump(history.history, f)

    print(f"Model saved to: {model_path}")
    return model, data


def train_transformer():
    """Fine-tunes DistilBERT using the HuggingFace Trainer API."""
    import pandas as pd
    from models.transformer_model import (
        load_transformer_and_tokenizer, build_encodings,
        EmotionTorchDataset, build_trainer,
    )
    from sklearn.preprocessing import LabelEncoder

    print(f"\n{'='*60}\nStarting training: transformer (DistilBERT)\n{'='*60}")
    utils.set_seeds()

    df = pd.read_csv(config.CLEAN_DATA_PATH)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]

    label_encoder = LabelEncoder()
    label_encoder.fit(config.TARGET_EMOTIONS)

    model, tokenizer = load_transformer_and_tokenizer()

    train_encodings = build_encodings(train_df["text"].tolist(), tokenizer)
    val_encodings = build_encodings(val_df["text"].tolist(), tokenizer)

    train_labels = label_encoder.transform(train_df["emotion"].tolist())
    val_labels = label_encoder.transform(val_df["emotion"].tolist())

    class_weight_dict = compute_class_weights(train_labels)
    class_weights_list = [class_weight_dict[i] for i in range(config.NUM_CLASSES)]

    train_dataset = EmotionTorchDataset(train_encodings, train_labels)
    val_dataset = EmotionTorchDataset(val_encodings, val_labels)

    output_dir = os.path.join(config.SAVED_MODELS_DIR, "transformer_checkpoints")
    trainer = build_trainer(model, train_dataset, val_dataset, output_dir, class_weights=class_weights_list)
    trainer.train()

    final_dir = os.path.join(config.SAVED_MODELS_DIR, "transformer_final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Transformer model saved to: {final_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train emotion classification models")
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["lstm", "gru", "bilstm_attention", "transformer", "all"],
        help="Which model to train",
    )
    args = parser.parse_args()

    if not os.path.exists(config.CLEAN_DATA_PATH):
        raise FileNotFoundError(
            f"No clean dataset found at {config.CLEAN_DATA_PATH}\n"
            "Run this first:\n  python data/download_data.py\n  python data/build_dataset.py"
        )

    keras_models = ["lstm", "gru", "bilstm_attention"]

    if args.model == "all":
        for m in keras_models:
            train_keras_model(m)
        train_transformer()
    elif args.model == "transformer":
        train_transformer()
    else:
        train_keras_model(args.model)


if __name__ == "__main__":
    main()
