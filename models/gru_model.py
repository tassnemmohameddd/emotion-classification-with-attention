"""
gru_model.py
------------
Model: Embedding (GloVe) -> GRU -> Dense -> softmax (6 classes)
GRU is similar to LSTM but simpler (two gates instead of three), so it
usually trains a bit faster.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, Dropout


def build_gru_model(vocab_size, embedding_matrix=None, num_classes=config.NUM_CLASSES,
                     max_len=config.MAX_SEQUENCE_LENGTH, embedding_dim=config.EMBEDDING_DIM):
    inputs = Input(shape=(max_len,), name="input_tokens")

    if embedding_matrix is not None:
        embedding = Embedding(
            input_dim=vocab_size, output_dim=embedding_dim,
            weights=[embedding_matrix], trainable=True, mask_zero=True,
            name="embedding",
        )(inputs)
    else:
        embedding = Embedding(
            input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, name="embedding"
        )(inputs)

    x = GRU(128, return_sequences=False, name="gru")(embedding)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax", name="output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="GRU_Model")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    m = build_gru_model(vocab_size=1000)
    m.summary()
