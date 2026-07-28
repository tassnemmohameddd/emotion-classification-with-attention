# Emotion Classification: From LSTM to DistilBERT

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-Hugging%20Face-FFD21E)](https://huggingface.co/docs/transformers) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end emotion-classification project built on Google's **GoEmotions** dataset. It maps fine-grained emotions to six core classes and compares LSTM, GRU, BiLSTM with additive attention, and fine-tuned DistilBERT. Predictions are served through an interactive Streamlit app.

![Project pipeline](images/pipeline.svg)

## Highlights

- Six classes: **joy, sadness, anger, fear, surprise, and disgust**.
- Fair model comparison across LSTM, GRU, BiLSTM + Attention, and DistilBERT.
- GloVe word embeddings for recurrent models and additive attention visualization.
- Accuracy, macro F1, per-class reports, and confusion matrices.
- Streamlit interface with confidence scores and attention weights.

## Dataset

The project uses [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions). Its original fine-grained annotations are filtered into six mutually exclusive core-emotion classes; the mapping is documented in `data/label_mapping.py`.

## Architecture

![BiLSTM with attention architecture](images/architecture.svg)

## Model Comparison

| Model | Main idea |
| --- | --- |
| LSTM | Word embeddings followed by an LSTM classifier. |
| GRU | A lighter recurrent baseline with gated recurrent units. |
| BiLSTM + Attention | Bidirectional context plus learned token importance weights. |
| DistilBERT | Fine-tuned pretrained transformer classifier. |

Run the following after training to generate the real Accuracy, Macro F1, and confusion-matrix outputs:

```bash
python evaluate.py --model all
```

> No trained checkpoints or evaluation outputs were included in this repository, so performance figures are intentionally not fabricated.

## Prediction Example

![Emotion prediction example](images/prediction_example.svg)

## Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Choose a trained model, enter English text, then view the predicted emotion and confidence distribution. BiLSTM + Attention also shows token-level attention weights.

![Streamlit interface concept](images/streamlit_demo.svg)

## Getting Started

```bash
git clone <your-repository-url>
cd emotion_classification
python -m venv .venv
```

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python data/download_data.py
python data/build_dataset.py
```

Download `glove.6B.100d.txt` into `embeddings/` (or use the command documented in the original notebook), then train:

```bash
python train.py --model lstm
python train.py --model gru
python train.py --model bilstm_attention
python train.py --model transformer
```

## Repository Structure

```text
emotion_classification/
├── app/                    # Streamlit application
├── data/                   # Downloading, mapping, and preprocessing
├── embeddings/             # GloVe loader (embedding files are ignored)
├── images/                 # README diagrams
├── models/                 # LSTM, GRU, attention, and transformer models
├── outputs/                # Generated metrics and visualizations
├── saved_models/           # Generated checkpoints
├── train.py
├── evaluate.py
└── attention_visualization.py
```

## Links

- **Live Demo:** Add your Streamlit Community Cloud URL after deployment.
- **Kaggle Notebook:** [Emotion Classification](https://www.kaggle.com/code/tassnemmohamed/emotion-classification)
- **LinkedIn Post:** Add your post URL after publishing.

## License

Distributed under the [MIT License](LICENSE).
