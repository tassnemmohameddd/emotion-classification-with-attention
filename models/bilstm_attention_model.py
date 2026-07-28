"""
bilstm_attention_model.py
--------------------------
Model: Embedding (GloVe) -> BiLSTM(return_sequences=True) -> Attention Layer -> Dense -> softmax

The Attention Layer here is "additive / Bahdanau-style attention": for
every word in the sentence it computes a "score" expressing how
important that word is, then applies softmax over the scores so they
become weights that sum to 1, and finally combines all the words
weighted by their importance into a single "context vector" that
represents the whole sentence — while keeping the weights themselves
(attention_weights) so we can plot them later as a heatmap and
understand which words the model focused on most when deciding the emotion.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dense, Dropout, Layer


class AdditiveAttention(Layer):
    """
    Bahdanau-style additive attention that turns all the BiLSTM hidden
    states into a single context vector, while also exposing the
    attention weights per token (very useful for attention_visualization.py).
    """

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        # input_shape = (batch, time_steps, hidden_dim)
        self.W = self.add_weight(
            name="attn_W", shape=(input_shape[-1], self.units),
            initializer="glorot_uniform", trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b", shape=(self.units,), initializer="zeros", trainable=True,
        )
        self.u = self.add_weight(
            name="attn_u", shape=(self.units, 1),
            initializer="glorot_uniform", trainable=True,
        )
        super().build(input_shape)

    def call(self, hidden_states, mask=None):
        # score per token: tanh(W.h + b) . u  -> shape (batch, time_steps, 1)
        score = tf.tanh(tf.tensordot(hidden_states, self.W, axes=1) + self.b)
        score = tf.tensordot(score, self.u, axes=1)  # (batch, time_steps, 1)
        score = tf.squeeze(score, axis=-1)  # (batch, time_steps)

        if mask is not None:
            # give padded positions a large negative value before softmax
            # so softmax pushes them to ~0
            score += (1.0 - tf.cast(mask, score.dtype)) * -1e9

        attention_weights = tf.nn.softmax(score, axis=1)  # (batch, time_steps)
        attention_weights_expanded = tf.expand_dims(attention_weights, axis=-1)

        context_vector = hidden_states * attention_weights_expanded
        context_vector = tf.reduce_sum(context_vector, axis=1)  # (batch, hidden_dim)

        return context_vector, attention_weights

    def compute_mask(self, inputs, mask=None):
        return None  # don't propagate the mask to layers after this one


def build_bilstm_attention_model(vocab_size, embedding_matrix=None, num_classes=config.NUM_CLASSES,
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

    hidden_states = Bidirectional(
        LSTM(128, return_sequences=True), name="bilstm"
    )(embedding)

    context_vector, attention_weights = AdditiveAttention(units=64, name="attention")(hidden_states)

    x = Dropout(0.4)(context_vector)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax", name="output")(x)

    # regular training model (returns predictions only)
    train_model = Model(inputs=inputs, outputs=outputs, name="BiLSTM_Attention_Model")
    train_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # second model (identical weights) that also returns the attention
    # weights, used only for visualization, not for training.
    attention_model = Model(inputs=inputs, outputs=[outputs, attention_weights],
                             name="BiLSTM_Attention_Model_with_weights")

    return train_model, attention_model


if __name__ == "__main__":
    train_model, attention_model = build_bilstm_attention_model(vocab_size=1000)
    train_model.summary()
