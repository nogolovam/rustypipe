"""BERT-family encoders (BERT, RoBERTa, XLM-RoBERTa) in plain PyTorch.

Loads HuggingFace `model.safetensors` + `config.json` without the
`transformers` package. Only inference (no dropout) is supported.
"""

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import safetensors


class EncoderLayer(nn.Module):
    def __init__(self, hidden, heads, intermediate, eps):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.attention_output = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=eps)
        self.intermediate = nn.Linear(hidden, intermediate)
        self.output = nn.Linear(intermediate, hidden)
        self.output_norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, hidden, attention_bias):
        batch, length, dim = hidden.shape
        head_dim = dim // self.heads

        def split(x):
            return x.view(batch, length, self.heads, head_dim).transpose(1, 2)

        query, key, value = split(self.query(hidden)), split(self.key(hidden)), split(self.value(hidden))
        scores = query @ key.transpose(2, 3) / math.sqrt(head_dim) + attention_bias
        context = (F.softmax(scores, dim=-1) @ value).transpose(1, 2).reshape(batch, length, dim)
        hidden = self.attention_norm(hidden + self.attention_output(context))
        return self.output_norm(hidden + self.output(F.gelu(self.intermediate(hidden))))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("hidden_act", "gelu") != "gelu":
            raise ValueError(f"Unsupported activation {config['hidden_act']}")
        if config.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Only absolute position embeddings are supported")
        self.model_type = config["model_type"]
        self.pad_token_id = config.get("pad_token_id", 0)
        hidden, eps = config["hidden_size"], config["layer_norm_eps"]
        self.word_embeddings = nn.Embedding(config["vocab_size"], hidden)
        self.position_embeddings = nn.Embedding(config["max_position_embeddings"], hidden)
        self.token_type_embeddings = nn.Embedding(config["type_vocab_size"], hidden)
        self.embeddings_norm = nn.LayerNorm(hidden, eps=eps)
        self.layers = nn.ModuleList(
            EncoderLayer(hidden, config["num_attention_heads"], config["intermediate_size"], eps)
            for _ in range(config["num_hidden_layers"]))

    def forward(self, input_ids, attention_mask):
        """Return all hidden states (embeddings output + every layer), as HF `output_hidden_states`."""
        length = input_ids.shape[1]
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        if self.model_type in ("roberta", "xlm-roberta"):
            # RoBERTa numbers the non-padding positions from pad_token_id + 1; inputs are
            # right-padded, so valid tokens get pad_token_id + 1 + index.
            positions = positions + self.pad_token_id + 1
        hidden = self.word_embeddings(input_ids) + self.position_embeddings(positions) \
            + self.token_type_embeddings(torch.zeros_like(input_ids))
        hidden = self.embeddings_norm(hidden)
        attention_bias = (1.0 - attention_mask[:, None, None, :].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
        hidden_states = [hidden]
        for layer in self.layers:
            hidden = layer(hidden, attention_bias)
            hidden_states.append(hidden)
        return hidden_states


_RENAMES = [
    ("embeddings.word_embeddings.", "word_embeddings."),
    ("embeddings.position_embeddings.", "position_embeddings."),
    ("embeddings.token_type_embeddings.", "token_type_embeddings."),
    ("embeddings.LayerNorm.", "embeddings_norm."),
    ("attention.self.query.", "query."),
    ("attention.self.key.", "key."),
    ("attention.self.value.", "value."),
    ("attention.output.dense.", "attention_output."),
    ("attention.output.LayerNorm.", "attention_norm."),
    ("intermediate.dense.", "intermediate."),
    ("output.dense.", "output."),
    ("output.LayerNorm.", "output_norm."),
    ("encoder.layer.", "layers."),
]


def load_encoder(directory, device="cpu"):
    """Load an encoder from a directory with HF `config.json` and `model.safetensors`."""
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as config_file:
        config = json.load(config_file)
    encoder = Encoder(config)
    state = {}
    for name, tensor in safetensors.load_file(os.path.join(directory, "model.safetensors")).items():
        for prefix in ("roberta.", "bert.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if not (name.startswith("embeddings.") or name.startswith("encoder.")):
            continue  # pooler, LM head, ...
        if name.endswith(".gamma"):
            name = name[:-len(".gamma")] + ".weight"
        elif name.endswith(".beta"):
            name = name[:-len(".beta")] + ".bias"
        for old, new in _RENAMES:
            name = name.replace(old, new)
        state[name] = tensor
    state = {name: tensor for name, tensor in state.items() if not name.endswith("position_ids")}
    encoder.load_state_dict(state, strict=True)
    return encoder.to(device).eval()
