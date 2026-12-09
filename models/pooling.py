"""Pooling heads for the finetuned encoders."""
import json
import os

import torch
from torch import nn


class LastContentTokenPooling(nn.Module):
    """Pool the last *content* token -- the token right before the final ``[SEP]``.

    A drop-in replacement for sentence-transformers' mean ``Pooling`` module for
    BERT-style encoders whose inputs end in a single ``[SEP]``. ``finetune_embedding.py
    --pooling last`` swaps it in; it suits decoder-style encoders and discards what a
    BERT-style model (MiniLM, bge) was distilled to produce.
    """

    def __init__(self, word_embedding_dimension):
        super().__init__()
        self.word_embedding_dimension = word_embedding_dimension
        self.config_keys = ["word_embedding_dimension"]

    def forward(self, features):
        tok = features["token_embeddings"]        # [B, T, D]
        mask = features["attention_mask"]         # [B, T]
        seq_len = mask.sum(dim=1)                 # [SEP] sits at seq_len - 1
        idx = (seq_len - 2).clamp(min=1)          # the token before it; never [CLS]
        rows = torch.arange(tok.size(0), device=tok.device)
        features["sentence_embedding"] = tok[rows, idx]
        return features

    def get_sentence_embedding_dimension(self):
        return self.word_embedding_dimension

    def get_config_dict(self):
        return {k: self.__dict__[k] for k in self.config_keys}

    def save(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, "config.json"), "w") as f:
            json.dump(self.get_config_dict(), f, indent=2)

    @staticmethod
    def load(input_path):
        with open(os.path.join(input_path, "config.json")) as f:
            return LastContentTokenPooling(**json.load(f))
