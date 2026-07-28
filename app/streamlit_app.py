"""
streamlit_app.py
-----------------
تطبيق Streamlit تفاعلي: المستخدم بيكتب جملة، والتطبيق بيرجع:
    - المشاعر الغالبة (dominant emotion) من الـ 6 كلاسات
    - Bar chart بالثقة (confidence) لكل الكلاسات الستة
    - (اختياري) attention heatmap لو الموديل المختار هو BiLSTM+Attention

تشغيل:
    streamlit run app/streamlit_app.py

ملحوظة: التطبيق بيدور على الموديلات المتحفظة في saved_models/، فلازم تكوني
دربتي على الأقل موديل واحد بـ train.py قبل ما تشغلي التطبيق.
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.preprocessing import clean_text, texts_to_padded_sequences, load_tokenizer, load_label_encoder

st.set_page_config(page_title="Emotion Classifier", page_icon="🎭", layout="centered")


# ------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ------------------------------------------------------------------
@st.cache_resource
def load_keras_model(model_name):
    from tensorflow.keras.models import load_model
    from models.bilstm_attention_model import AdditiveAttention, build_bilstm_attention_model

    model_path = utils_get_model_path(model_name)
    if not os.path.exists(model_path):
        return None

    custom_objects = {"AdditiveAttention": AdditiveAttention} if model_name == "bilstm_attention" else None
    model = load_model(model_path, custom_objects=custom_objects)

    attention_model = None
    if model_name == "bilstm_attention":
        tokenizer = load_tokenizer()
        vocab_size = min(config.MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
        _, attention_model = build_bilstm_attention_model(vocab_size)
        attention_model.set_weights(model.get_weights())

    return model, attention_model


@st.cache_resource
def load_transformer_pipeline():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    final_dir = os.path.join(config.SAVED_MODELS_DIR, "transformer_final")
    if not os.path.exists(final_dir):
        return None
    tokenizer = AutoTokenizer.from_pretrained(final_dir)
    model = AutoModelForSequenceClassification.from_pretrained(final_dir)
    model.eval()
    return model, tokenizer


def utils_get_model_path(model_name):
    return os.path.join(config.SAVED_MODELS_DIR, f"{model_name}_model.keras")


def available_models():
    names = {
        "bilstm_attention": "BiLSTM + Attention",
        "lstm": "LSTM",
        "gru": "GRU",
    }
    options = {k: v for k, v in names.items() if os.path.exists(utils_get_model_path(k))}
    if os.path.exists(os.path.join(config.SAVED_MODELS_DIR, "transformer_final")):
        options["transformer"] = "Fine-tuned Transformer (DistilBERT)"
    return options


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.title("🎭 Emotion Classification with Attention")
st.write("Type an English sentence, and the app will identify its dominant emotion out of 6 core emotions.")

options = available_models()
if not options:
    st.error(
        "No trained model was found yet in `saved_models/`.\n\n"
        "Train a model first by running: `python train.py --model bilstm_attention` "
        "(or any other model from the project)."
    )
    st.stop()

model_choice = st.selectbox("Choose a model:", options=list(options.keys()), format_func=lambda k: options[k])
user_text = st.text_area("Enter your sentence:", placeholder="e.g. I can't believe you did that, it's amazing!")

if st.button("Analyze Emotion 🔍", type="primary") and user_text.strip():
    label_encoder = load_label_encoder()

    if model_choice == "transformer":
        result = load_transformer_pipeline()
        if result is None:
            st.error("The Transformer model hasn't been trained yet.")
            st.stop()
        model, tokenizer = result
        import torch

        enc = tokenizer([user_text], truncation=True, padding=True,
                         max_length=config.TRANSFORMER_MAX_LENGTH, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).numpy()[0]

    else:
        result = load_keras_model(model_choice)
        if result is None or result[0] is None:
            st.error(f"The {options[model_choice]} model hasn't been trained yet.")
            st.stop()
        model, attention_model = result

        tokenizer = load_tokenizer()
        cleaned = clean_text(user_text)
        padded = texts_to_padded_sequences([cleaned], tokenizer)

        if model_choice == "bilstm_attention" and attention_model is not None:
            preds, attn_weights = attention_model.predict(padded, verbose=0)
            probs = preds[0]
        else:
            probs = model.predict(padded, verbose=0)[0]

    predicted_idx = int(np.argmax(probs))
    predicted_label = label_encoder.inverse_transform([predicted_idx])[0]

    st.subheader(f"Dominant emotion: **{predicted_label.upper()}** ({probs[predicted_idx]:.1%})")

    chart_df = pd.DataFrame({
        "Emotion": label_encoder.classes_,
        "Confidence": probs,
    }).sort_values("Confidence", ascending=False)

    st.bar_chart(chart_df.set_index("Emotion"))

    if model_choice == "bilstm_attention":
        st.subheader("🔍 Which words influenced the decision most (Attention)")
        cleaned = clean_text(user_text)
        tokens = cleaned.split()[: config.MAX_SEQUENCE_LENGTH]
        weights = attn_weights[0][: len(tokens)]
        attn_df = pd.DataFrame({"Token": tokens, "Attention Weight": weights})
        st.bar_chart(attn_df.set_index("Token"))

st.markdown("---")
st.caption("Graduation-style project: Emotion Classification with Attention — Guardians / CS coursework helper.")
