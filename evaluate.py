"""
evaluate.py
-----------
Evaluates any trained model (or all four together) on the test set, and reports:
    - Accuracy
    - Macro F1
    - Per-class precision / recall / f1 (classification_report)
    - Confusion matrix (plotted and saved in outputs/)

Usage:
    python evaluate.py --model lstm
    python evaluate.py --model all     # compares all four side by side
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # so it works headless (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
import utils
from data.preprocessing import load_and_prepare_data


def plot_confusion_matrix(cm, labels, title, save_path):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"    Confusion matrix saved to: {save_path}")


def evaluate_keras_model(model_name, data=None):
    from tensorflow.keras.models import load_model
    from models.bilstm_attention_model import AdditiveAttention

    print(f"\n{'='*60}\nEvaluating: {model_name}\n{'='*60}")

    if data is None:
        data = load_and_prepare_data(fit_new_tokenizer=False)

    model_path = utils.get_model_path(model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No saved model found at {model_path}. Train it first with train.py")

    custom_objects = {"AdditiveAttention": AdditiveAttention} if model_name == "bilstm_attention" else None
    model = load_model(model_path, custom_objects=custom_objects)

    y_pred_probs = model.predict(data["X_test"], verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = data["y_test"]

    return _report(model_name, y_true, y_pred, data["label_encoder"].classes_)


def evaluate_transformer(data=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.preprocessing import LabelEncoder

    print(f"\n{'='*60}\nEvaluating: transformer\n{'='*60}")

    final_dir = os.path.join(config.SAVED_MODELS_DIR, "transformer_final")
    if not os.path.exists(final_dir):
        raise FileNotFoundError(f"No saved transformer model found at {final_dir}. Train it first with train.py --model transformer")

    tokenizer = AutoTokenizer.from_pretrained(final_dir)
    model = AutoModelForSequenceClassification.from_pretrained(final_dir)
    model.eval()

    df = pd.read_csv(config.CLEAN_DATA_PATH)
    test_df = df[df["split"] == "test"]

    label_encoder = LabelEncoder()
    label_encoder.fit(config.TARGET_EMOTIONS)
    y_true = label_encoder.transform(test_df["emotion"].tolist())

    preds = []
    batch_size = 32
    texts = test_df["text"].tolist()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, truncation=True, padding=True,
                             max_length=config.TRANSFORMER_MAX_LENGTH, return_tensors="pt")
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=1).tolist())

    return _report("transformer", y_true, np.array(preds), label_encoder.classes_)


def _report(model_name, y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}\n")
    print("Per-class precision / recall / f1:")
    print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    save_path = os.path.join(config.OUTPUTS_DIR, f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(cm, labels, f"Confusion Matrix - {model_name}", save_path)

    return {"model": model_name, "accuracy": acc, "macro_f1": macro_f1}


def main():
    parser = argparse.ArgumentParser(description="Evaluate emotion classification models")
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["lstm", "gru", "bilstm_attention", "transformer", "all"],
    )
    args = parser.parse_args()

    results = []
    keras_models = ["lstm", "gru", "bilstm_attention"]

    if args.model == "all":
        data = load_and_prepare_data(fit_new_tokenizer=False)
        for m in keras_models:
            if os.path.exists(utils.get_model_path(m)):
                results.append(evaluate_keras_model(m, data))
        if os.path.exists(os.path.join(config.SAVED_MODELS_DIR, "transformer_final")):
            results.append(evaluate_transformer())
    elif args.model == "transformer":
        results.append(evaluate_transformer())
    else:
        results.append(evaluate_keras_model(args.model))

    if len(results) > 1:
        print(f"\n{'='*60}\nFinal comparison across models\n{'='*60}")
        comparison_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
        print(comparison_df.to_string(index=False))
        comparison_df.to_csv(os.path.join(config.OUTPUTS_DIR, "models_comparison.csv"), index=False)
        print(f"\nComparison table saved to: {config.OUTPUTS_DIR}/models_comparison.csv")


if __name__ == "__main__":
    main()
