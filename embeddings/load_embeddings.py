"""
load_embeddings.py
-------------------
Loads a GloVe file (or any other embeddings in the same format, like
FastText .vec) and builds an "embedding matrix" that gets placed inside
the Embedding layer of the models (LSTM/GRU/BiLSTM).

The GloVe file is not included here (it's large), you need to download
it yourself:

    Method 1 (original GloVe from Stanford):
        https://nlp.stanford.edu/data/glove.6B.zip
        Unzip it and place "glove.6B.100d.txt" inside the embeddings/ folder

    Method 2 (easier, via gensim, downloads automatically):
        pip install gensim
        python -c "import gensim.downloader as api; \
                   m = api.load('glove-wiki-gigaword-100'); \
                   m.save_word2vec_format('embeddings/glove.6B.100d.txt')"

If you want to use FastText instead of GloVe, download a .vec file from:
    https://fasttext.cc/docs/en/english-vectors.html
and change GLOVE_PATH in config.py to point to the new file (the code
here works with any text file in the format: "word val1 val2 val3 ...")
"""

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_glove_index(glove_path=config.GLOVE_PATH):
    """
    Reads the embeddings file and returns a dict: { "word": np.array([...]) }
    """
    if not os.path.exists(glove_path):
        raise FileNotFoundError(
            f"No embeddings file found at: {glove_path}\n"
            "See the instructions at the top of this file (load_embeddings.py) for how to download it."
        )

    embeddings_index = {}
    with open(glove_path, encoding="utf-8") as f:
        for line in f:
            values = line.rstrip().split(" ")
            word = values[0]
            try:
                vector = np.asarray(values[1:], dtype="float32")
            except ValueError:
                # the first line of some fasttext .vec files is "num_words dim" -> skip it
                continue
            if vector.shape[0] == config.EMBEDDING_DIM:
                embeddings_index[word] = vector

    print(f"Loaded {len(embeddings_index)} words from the embeddings file.")
    return embeddings_index


def build_embedding_matrix(tokenizer, embeddings_index=None, embedding_dim=config.EMBEDDING_DIM):
    """
    Builds an embedding matrix of shape (vocab_size, embedding_dim), where
    row i is the vector for the word whose index in the tokenizer is i.
    Any word not found in GloVe gets a small random vector instead of
    zeros, so the model can still learn something for it during training.
    """
    if embeddings_index is None:
        embeddings_index = load_glove_index()

    vocab_size = min(config.MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
    embedding_matrix = np.random.normal(
        scale=0.1, size=(vocab_size, embedding_dim)
    ).astype("float32")
    embedding_matrix[0] = np.zeros(embedding_dim)  # index 0 is always padding

    found = 0
    for word, i in tokenizer.word_index.items():
        if i >= vocab_size:
            continue
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[i] = vector
            found += 1

    print(f"Found pretrained embeddings for {found} out of {vocab_size} words in the vocabulary.")
    return embedding_matrix


if __name__ == "__main__":
    # smoke test: builds a random embedding matrix without needing an actual GloVe file
    # (useful to confirm the code works before downloading the large file)
    class DummyTokenizer:
        word_index = {"good": 1, "bad": 2, "happy": 3}

    dummy_index = {"good": np.ones(config.EMBEDDING_DIM), "happy": np.ones(config.EMBEDDING_DIM) * 2}
    matrix = build_embedding_matrix(DummyTokenizer(), embeddings_index=dummy_index)
    print("Embedding matrix shape:", matrix.shape)
