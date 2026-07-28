"""
config.py
---------
All project settings live here in one place, so if you want to change
something (like the sequence length or embedding size), you only need
to edit this file instead of hunting through every module.
"""

import os

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "goemotions_raw.csv")
CLEAN_DATA_PATH = os.path.join(DATA_DIR, "goemotions_6class.csv")

EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")
GLOVE_PATH = os.path.join(EMBEDDINGS_DIR, "glove.6B.100d.txt")  # you need to download this yourself (see README)

SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")  # confusion matrices and attention heatmaps get saved here

TOKENIZER_PATH = os.path.join(SAVED_MODELS_DIR, "tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(SAVED_MODELS_DIR, "label_encoder.pkl")

# ============================================================
# Target classes (the 6 core emotions)
# ============================================================
TARGET_EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust"]
NUM_CLASSES = len(TARGET_EMOTIONS)

# ============================================================
# Text preprocessing settings
# ============================================================
MAX_VOCAB_SIZE = 20000     # max number of words kept by the tokenizer
MAX_SEQUENCE_LENGTH = 50   # sentence length after padding (in tokens)
EMBEDDING_DIM = 100        # must match the GloVe file you download (glove.6B.100d = 100)

# ============================================================
# Training settings
# ============================================================
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# ============================================================
# Transformer (DistilBERT) settings
# ============================================================
TRANSFORMER_MODEL_NAME = "distilbert-base-uncased"
TRANSFORMER_MAX_LENGTH = 64
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_EPOCHS = 4
TRANSFORMER_LR = 2e-5

# make sure all directories exist
for d in [DATA_DIR, EMBEDDINGS_DIR, SAVED_MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)
