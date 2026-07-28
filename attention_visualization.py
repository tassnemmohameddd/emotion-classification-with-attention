"""
attention_visualization.py
----------------------------
Plots an "attention heatmap" for a given sentence: shows which words
the BiLSTM+Attention model "looked at" most when deciding the emotion.

Usage:
    python attention_visualization.py --text "I am so happy today!"
    python attention_visualization.py --text "I am so happy today!" --save
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from data.preprocessing import clean_text, texts_to_padded_sequences, load_tokenizer, load_label_encoder


def get_attention_for_sentence(text, model=None):
    """
    Returns (tokens, attention_weights, predicted_label, confidence) for one sentence.
    """
    from tensorflow.keras.models import load_model
    from models.bilstm_attention_model import AdditiveAttention, build_bilstm_attention_model

    tokenizer = load_tokenizer()
    label_encoder = load_label_encoder()

    cleaned = clean_text(text)
    padded = texts_to_padded_sequences([cleaned], tokenizer)

    if model is None:
        vocab_size = min(config.MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
        _, attention_model = build_bilstm_attention_model(vocab_size)
        weights_path = os.path.join(config.SAVED_MODELS_DIR, "bilstm_attention_model.keras")
        trained = load_model(weights_path, custom_objects={"AdditiveAttention": AdditiveAttention})
        attention_model.set_weights(trained.get_weights())
        model = attention_model

    preds, attn_weights = model.predict(padded, verbose=0)
    predicted_idx = int(np.argmax(preds[0]))
    predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
    confidence = float(preds[0][predicted_idx])

    tokens = cleaned.split()[: config.MAX_SEQUENCE_LENGTH]
    weights = attn_weights[0][: len(tokens)]

    return tokens, weights, predicted_label, confidence


def plot_attention_heatmap(tokens, weights, predicted_label, confidence, save_path=None):
    fig, ax = plt.subplots(figsize=(max(6, len(tokens) * 0.7), 2.5))
    weights_2d = np.array(weights).reshape(1, -1)

    im = ax.imshow(weights_2d, cmap="OrRd", aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_yticks([])
    ax.set_title(f"Predicted: {predicted_label} (confidence: {confidence:.2%})")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.4, label="Attention weight")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Heatmap saved to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Show an attention heatmap for a given sentence")
    parser.add_argument("--text", type=str, required=True, help="The sentence to analyze")
    parser.add_argument("--save", action="store_true", help="Save the image in outputs/")
    args = parser.parse_args()

    tokens, weights, predicted_label, confidence = get_attention_for_sentence(args.text)

    print(f"\nSentence: {args.text}")
    print(f"Predicted emotion: {predicted_label} (confidence: {confidence:.2%})\n")
    print("Attention weight per word:")
    for tok, w in zip(tokens, weights):
        bar = "█" * int(w * 50)
        print(f"  {tok:<15} {w:.3f}  {bar}")

    save_path = None
    if args.save:
        safe_name = "".join(c if c.isalnum() else "_" for c in args.text[:30])
        save_path = os.path.join(config.OUTPUTS_DIR, f"attention_{safe_name}.png")

    plot_attention_heatmap(tokens, weights, predicted_label, confidence, save_path)


if __name__ == "__main__":
    main()
