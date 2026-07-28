"""
utils.py
--------
Small helper functions shared across training, evaluation, and the app.
"""

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config


def set_seeds(seed=config.RANDOM_SEED):
    """Fix the random seed for every library so results are reproducible."""
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_model_path(model_name):
    """Returns the path a given model gets saved to, e.g. saved_models/lstm_model.keras"""
    filename = f"{model_name}_model.keras"
    return os.path.join(config.SAVED_MODELS_DIR, filename)


def get_history_path(model_name):
    return os.path.join(config.SAVED_MODELS_DIR, f"{model_name}_history.pkl")
