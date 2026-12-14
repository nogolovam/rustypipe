# This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
#
# Copyright 2026 Michaela Nogolová and Lennert De Smet.
# Based on the wembedding_service of UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2>,
# Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
# Mathematics and Physics, Charles University, Czech Republic.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Contextualized word embeddings, replicating UDPipe 2's `wembedding_service`.

For each sentence (a list of word forms), the words are split into subwords,
the sentence is run through a BERT-family encoder, the requested hidden layers
are averaged, and the subword vectors of each word are averaged into one vector.
"""

import os

import torch

from .timing import timer
from .transformer import load_encoder

# Model name -> (HuggingFace repository, pinned revision, first layer, last layer (exclusive)).
MODELS = {
    "bert-base-multilingual-uncased-last4": (
        "google-bert/bert-base-multilingual-uncased", "7cbf9a625e29989f6b9c6c2fa68234c304f7e38f", -4, None),
    "robeczech-base-last4": ("ufal/robeczech-base", "98c2170e7b81703dce391ed4c43ac31460a80b1c", -4, None),
}

MAX_FORM_LEN = 64
MAX_SUBWORDS_PER_SENTENCE = 510


def model_directory(root, name):
    repository, revision, _, _ = MODELS[name]
    return os.path.join(root, repository.replace("/", "--"), revision)


class ContextualEmbeddings:
    def __init__(self, name, root, device="cpu"):
        import tokenizers  # Temporary: replaced by the Rust core.

        if name not in MODELS:
            raise ValueError(f"Unknown contextualized embeddings model {name}")
        _, _, self.layer_start, self.layer_end = MODELS[name]
        directory = model_directory(root, name)
        self.device = device
        self.tokenizer = tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        self.encoder = load_encoder(directory, device)
        if self.encoder.model_type in ("roberta", "xlm-roberta"):
            special = ("[CLS]", "[SEP]") if self.tokenizer.token_to_id("<s>") is None else ("<s>", "</s>")
        else:
            special = ("[CLS]", "[SEP]")
        self.cls_id, self.sep_id = (self.tokenizer.token_to_id(token) for token in special)
        if self.cls_id is None or self.sep_id is None:
            raise ValueError("Cannot find the special tokens of the tokenizer")

    def tokenize(self, sentences):
        """Return (subwords, segments, parts) exactly as UDPipe 2's `WEmbeddings.compute_embeddings`."""
        texts = [(" " if i else "") + word[:MAX_FORM_LEN] for sentence in sentences for i, word in enumerate(sentence)]
        encoded = [encoding.ids for encoding in self.tokenizer.encode_batch(texts, add_special_tokens=False)] if texts else []

        subwords, segments, parts = [], [], []
        position = 0
        for sentence in sentences:
            segments.append([])
            subwords.append([])
            parts.append([0])
            for word_subwords in encoded[position:position + len(sentence)]:
                if len(subwords[-1]) + len(word_subwords) > MAX_SUBWORDS_PER_SENTENCE:
                    subwords[-1] = [self.cls_id] + subwords[-1] + [self.sep_id]
                    segments.append([])
                    subwords.append([])
                    parts[-1].append(0)
                segments[-1].extend([parts[-1][-1]] * len(word_subwords))
                subwords[-1].extend(word_subwords)
                parts[-1][-1] += 1
            subwords[-1] = [self.cls_id] + subwords[-1] + [self.sep_id]
            position += len(sentence)
        return subwords, segments, parts

    @torch.inference_mode()
    def compute(self, sentences, timings=None):
        """Compute embeddings: a list of float32 tensors [len(sentence), dim] (on CPU)."""
        if not sentences:
            return []
        time = timer(timings)
        with time("embeddings: subword tokenization"):
            subwords, segments, parts = self.tokenize(sentences)

            max_subwords = max(len(row) for row in subwords)
            input_ids = torch.zeros(len(subwords), max_subwords, dtype=torch.long)
            attention_mask = torch.zeros(len(subwords), max_subwords, dtype=torch.long)
            for i, row in enumerate(subwords):
                input_ids[i, :len(row)] = torch.tensor(row)
                attention_mask[i, :len(row)] = 1
        with time("embeddings: transformer"):
            hidden_states = self.encoder(input_ids.to(self.device), attention_mask.to(self.device))
            subword_embeddings = torch.stack(hidden_states[self.layer_start:self.layer_end]).mean(dim=0).float().cpu()
        with time("embeddings: pooling"):
            return _pool(subword_embeddings, segments, parts)


def _pool(subword_embeddings, segments, parts):
    """Per-sentence word embeddings from the subword embeddings of all parts."""
    # Average the subwords of every word (tf.math.segment_mean); words without
    # any subword get a zero vector.
    part_embeddings = []
    for i, segment in enumerate(segments):
        part_embeddings.append(_segment_mean(subword_embeddings[i, 1:1 + len(segment)], segment))

    embeddings, current = [], 0
    for sentence_parts in parts:
        embeddings.append(torch.cat([_pad_rows(part_embeddings[current + j], length)
                                     for j, length in enumerate(sentence_parts)], dim=0))
        current += len(sentence_parts)
    return embeddings


def _segment_mean(values, segment):
    """Mean of `values` rows grouped by sorted `segment` ids; missing ids are zero."""
    count = (segment[-1] + 1) if segment else 0
    sums = values.new_zeros(count, values.shape[1])
    counts = values.new_zeros(count)
    if segment:
        index = torch.tensor(segment)
        sums.index_add_(0, index, values)
        counts.index_add_(0, index, values.new_ones(len(segment)))
    return sums / counts.clamp(min=1).unsqueeze(1)


def _pad_rows(values, length):
    """Return exactly `length` rows: extra words without subwords get zero vectors."""
    if values.shape[0] >= length:
        return values[:length]
    return torch.cat([values, values.new_zeros(length - values.shape[0], values.shape[1])], dim=0)
