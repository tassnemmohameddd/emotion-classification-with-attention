"""
label_mapping.py
-----------------
GoEmotions has 27 emotions + neutral, but we only need 6:
joy, sadness, anger, fear, surprise, disgust

This file maps the original 27 emotions down to those 6 classes only.
Any emotion not in the mapping (like neutral, love, gratitude...) is
dropped from the dataset entirely (we don't force it onto a class it
doesn't belong to).

Note: each GoEmotions record can have more than one label (it's a
multi-label dataset). Since we're doing multi-class (one label per
sentence), we only keep rows whose label(s) resolve to exactly one of
the 6 target classes; anything ambiguous or conflicting is dropped
(see build_dataset.py for the actual filtering).
"""

# Mapping from every GoEmotions emotion to one of the 6 target classes.
# Any original emotion NOT listed here (like neutral) gets dropped from the data.
GOEMOTIONS_TO_6CLASS = {
    # ---- joy ----
    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "love": "joy",
    "gratitude": "joy",
    "admiration": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "approval": "joy",
    "caring": "joy",

    # ---- sadness ----
    "sadness": "sadness",
    "grief": "sadness",
    "disappointment": "sadness",
    "remorse": "sadness",

    # ---- anger ----
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",

    # ---- fear ----
    "fear": "fear",
    "nervousness": "fear",

    # ---- surprise ----
    "surprise": "surprise",
    "realization": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",

    # ---- disgust ----
    "disgust": "disgust",
    "embarrassment": "disgust",

    # Emotions that are not mapped at all:
    # "neutral", "desire" -> dropped from the data because they don't
    # clearly fall under any of the 6 target classes.
}

# Final class order (must stay consistent everywhere in the project)
TARGET_EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust"]


def map_label_list(label_names):
    """
    Takes a list of original emotion names (from one GoEmotions column)
    and returns a set of the target classes this sentence falls under.

    Example:
        map_label_list(["joy", "excitement"]) -> {"joy"}
        map_label_list(["joy", "anger"])      -> {"joy", "anger"}   (conflicting -> dropped later)
        map_label_list(["neutral"])           -> set()              (no class -> dropped)
    """
    mapped = set()
    for label in label_names:
        label = label.strip().lower()
        if label in GOEMOTIONS_TO_6CLASS:
            mapped.add(GOEMOTIONS_TO_6CLASS[label])
    return mapped
