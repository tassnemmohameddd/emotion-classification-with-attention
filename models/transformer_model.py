"""
transformer_model.py
---------------------
Fine-tunes a pretrained DistilBERT model (from HuggingFace) on the
6-emotion classification task, using the Trainer API (easier and
cleaner than writing a manual training loop).

This model is entirely different from LSTM/GRU/BiLSTM: there's no
custom Tokenizer or embedding matrix here; the model uses DistilBERT's
original tokenizer (WordPiece) that it was pretrained with, which
usually gives higher accuracy since it has already seen millions of
sentences before.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_transformer_and_tokenizer(num_labels=config.NUM_CLASSES):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.TRANSFORMER_MODEL_NAME, num_labels=num_labels
    )
    return model, tokenizer


class EmotionTorchDataset:
    """Simple dataset that wraps encodings + labels so the Trainer can use it."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        import torch

        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item


def build_encodings(texts, tokenizer, max_length=config.TRANSFORMER_MAX_LENGTH):
    return tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )


def compute_metrics(eval_pred):
    """Computed by the Trainer after every evaluation: accuracy + macro F1"""
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


class WeightedLossTrainer:
    """
    Same idea as the `class_weight` we use with Keras, but done manually
    here since the HuggingFace Trainer API has no built-in parameter for
    class weights. We build a Trainer subclass and override
    compute_loss to use a CrossEntropyLoss with different weights per
    class (a rare class like fear gets a higher weight).

    This class is a factory function: it returns a new Trainer subclass
    bound to these weights, so we avoid importing torch at module level
    (in case someone isn't using the transformer at all).
    """

    def __new__(cls, class_weights):
        import torch
        from transformers import Trainer

        weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

        class _WeightedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(weight=weights_tensor.to(logits.device))
                loss = loss_fct(logits, labels)
                return (loss, outputs) if return_outputs else loss

        return _WeightedTrainer


def build_trainer(model, train_dataset, val_dataset, output_dir, class_weights=None):
    """
    class_weights (optional): a list of weights in class order (same
    order as config.TARGET_EMOTIONS). If provided, WeightedLossTrainer
    is used to handle class imbalance; if None, the regular Trainer is used.
    """
    from transformers import TrainingArguments, Trainer

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.TRANSFORMER_EPOCHS,
        per_device_train_batch_size=config.TRANSFORMER_BATCH_SIZE,
        per_device_eval_batch_size=config.TRANSFORMER_BATCH_SIZE,
        learning_rate=config.TRANSFORMER_LR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to=[],  # don't auto-log to wandb/etc.
    )

    TrainerClass = WeightedLossTrainer(class_weights) if class_weights is not None else Trainer

    trainer = TrainerClass(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    return trainer


if __name__ == "__main__":
    # smoke test: just confirms imports work (actually loading the model needs internet)
    print("transformer_model.py is ready. Run train.py --model transformer to actually train this model.")
