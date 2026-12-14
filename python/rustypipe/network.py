# This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
#
# Copyright 2026 Michaela Nogolová and Lennert De Smet.
# Based on the network of UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> (udpipe2.py),
# Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
# Mathematics and Physics, Charles University in Prague, Czech Republic.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""PyTorch reimplementation of the UDPipe 2 network (inference only).

Mirrors `UDPipe2.construct` in the original `udpipe2.py`, so that the weights
of the original TensorFlow checkpoints can be loaded after conversion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .timing import timer

TAG_EMBEDDINGS_DIM = 128


class TFGRU(nn.Module):
    """Unidirectional GRU with the formulation of TF 1 `tf.nn.rnn_cell.GRUCell`.

    TF applies the reset gate to the state *before* the candidate matmul:
        r, u = sigmoid([x, h] @ W_gates + b_gates)
        c = tanh([x, r * h] @ W_candidate + b_candidate)
        h' = u * h + (1 - u) * c
    which differs from torch.nn.GRU, so we implement it directly. The kernels are
    kept in the TF layout [input + hidden, output].
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.gates_kernel = nn.Parameter(torch.empty(input_dim + hidden_dim, 2 * hidden_dim))
        self.gates_bias = nn.Parameter(torch.empty(2 * hidden_dim))
        self.candidate_kernel = nn.Parameter(torch.empty(input_dim + hidden_dim, hidden_dim))
        self.candidate_bias = nn.Parameter(torch.empty(hidden_dim))

    def forward(self, inputs, lengths, reverse=False):
        """Run over `inputs` [N, L, input_dim] with per-sequence `lengths` [N].

        Returns (outputs [N, L, hidden], final_state [N, hidden]); outputs beyond
        each sequence length are zero and the final state is the state after the
        last valid step, as in `tf.nn.dynamic_rnn` with `sequence_length`. With
        `reverse`, each sequence is processed from its last valid element, and the
        outputs are returned in the original order (as the backward direction of
        `tf.nn.bidirectional_dynamic_rnn`).
        """
        batch, steps = inputs.shape[:2]
        if reverse:
            inputs = _reverse_padded(inputs, lengths)
        state = inputs.new_zeros(batch, self.hidden_dim)
        outputs = inputs.new_zeros(batch, steps, self.hidden_dim)
        x_gates = inputs @ self.gates_kernel[:self.input_dim] + self.gates_bias
        x_candidate = inputs @ self.candidate_kernel[:self.input_dim] + self.candidate_bias
        h_gates_kernel = self.gates_kernel[self.input_dim:]
        h_candidate_kernel = self.candidate_kernel[self.input_dim:]
        max_length = int(lengths.max()) if batch else 0
        for t in range(max_length):
            gates = torch.sigmoid(x_gates[:, t] + state @ h_gates_kernel)
            reset, update = gates.chunk(2, dim=1)
            candidate = torch.tanh(x_candidate[:, t] + (reset * state) @ h_candidate_kernel)
            new_state = update * state + (1 - update) * candidate
            valid = (t < lengths).unsqueeze(1)
            state = torch.where(valid, new_state, state)
            outputs[:, t] = torch.where(valid, new_state, torch.zeros_like(new_state))
        if reverse:
            outputs = _reverse_padded(outputs, lengths)
        return outputs, state


def _reverse_padded(inputs, lengths):
    """Reverse each sequence within its length, keeping padding in place (tf.reverse_sequence)."""
    steps = inputs.shape[1]
    positions = torch.arange(steps, device=inputs.device).unsqueeze(0)
    lengths = lengths.unsqueeze(1)
    indices = torch.where(positions < lengths, lengths - 1 - positions, positions)
    return inputs.gather(1, indices.unsqueeze(2).expand(-1, -1, inputs.shape[2]))


class BiRNN(nn.Module):
    """Bidirectional word-level RNN returning the *sum* of both directions."""

    def __init__(self, cell, input_dim, hidden_dim):
        super().__init__()
        self.cell, self.hidden_dim = cell, hidden_dim
        if cell == "LSTM":
            # TF LSTMCell (no peepholes, no projection) equals torch.nn.LSTM after converting
            # the gate order (i, j, f, o) -> (i, f, g, o) and folding forget_bias into the bias.
            self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        elif cell == "GRU":
            self.fw, self.bw = TFGRU(input_dim, hidden_dim), TFGRU(input_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown rnn_cell {cell}")

    def forward(self, inputs, lengths):
        if self.cell == "LSTM":
            packed = nn.utils.rnn.pack_padded_sequence(inputs, lengths.cpu(), batch_first=True, enforce_sorted=False)
            outputs, _ = self.lstm(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True, total_length=inputs.shape[1])
            return outputs[..., :self.hidden_dim] + outputs[..., self.hidden_dim:]
        return self.fw(inputs, lengths)[0] + self.bw(inputs, lengths, reverse=True)[0]


class UDPipe2Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config
        self.tags = list(c["tags"])
        dim = c["rnn_cell_dim"]

        # Input embeddings
        if c["we_dim"]:
            self.word_embeddings = nn.Embedding(c["num_words"], c["we_dim"])
        self.character_embeddings = nn.Embedding(c["num_chars"], c["cle_dim"])
        self.cle_fw, self.cle_bw = TFGRU(c["cle_dim"], c["cle_dim"]), TFGRU(c["cle_dim"], c["cle_dim"])
        self.cle_added = 2 * c["cle_dim"] == c["we_dim"]
        input_dim = c["we_dim"] + (0 if self.cle_added else 2 * c["cle_dim"])
        if c["num_variants"] > 1:
            self.variant_embeddings = nn.Embedding(c["num_variants"], c["variant_dim"])
            input_dim += c["variant_dim"]
        input_dim += c["embeddings_size"]

        # Shared RNN layers
        self.rnn = nn.ModuleList()
        for i in range(c["rnn_layers"]):
            self.rnn.append(BiRNN(c["rnn_cell"], input_dim if i == 0 else dim, dim))
        hidden_dim = dim if c["rnn_layers"] else input_dim

        # Tagger
        self.tag_rnn = nn.ModuleList()
        for i in range(c["rnn_layers_tagger"]):
            self.tag_rnn.append(BiRNN(c["rnn_cell"], hidden_dim if i == 0 else dim, dim))
        tag_dim = dim if c["rnn_layers_tagger"] else hidden_dim
        self.tag_layers, self.tag_outputs = nn.ModuleDict(), nn.ModuleDict()
        for tag in self.tags:
            self.tag_layers[tag] = nn.ModuleList(nn.Linear(tag_dim, dim) for _ in range(c["tag_layers"]))
            output_dim = (dim if c["tag_layers"] else tag_dim) + (2 * c["cle_dim"] if tag == "LEMMAS" else 0)
            self.tag_outputs[tag] = nn.Linear(output_dim, c["num_tags"][tag])
        self.register_buffer("consistent_feats", None)

        # Parser
        if c["parse"]:
            parser_dim = hidden_dim
            if c["rnn_layers"] == 0:
                self.parser_tag_embeddings = nn.ModuleDict(
                    (tag, nn.Embedding(c["num_tags"][tag], TAG_EMBEDDINGS_DIM)) for tag in ["UPOS", "XPOS", "FEATS"])
                parser_dim = input_dim + 3 * TAG_EMBEDDINGS_DIM
            self.parser_rnn = nn.ModuleList()
            for i in range(c["rnn_layers_parser"]):
                self.parser_rnn.append(BiRNN(c["rnn_cell"], parser_dim if i == 0 else dim, dim))
            if c["rnn_layers_parser"]:
                parser_dim = dim

            self.head_deps_layers = nn.ModuleList(nn.Linear(parser_dim, dim) for _ in range(c["parser_layers"]))
            self.head_roots_layers = nn.ModuleList(nn.Linear(parser_dim, dim) for _ in range(c["parser_layers"]))
            self.head_deps_bias = nn.Parameter(torch.zeros(dim))
            self.head_roots_bias = nn.Parameter(torch.zeros(dim))
            self.head_biaffine = nn.Parameter(torch.zeros(dim, dim))

            deprel_dim = c["parser_deprel_dim"]
            self.deprel_deps_layers = nn.ModuleList(
                nn.Linear(parser_dim if i == 0 else deprel_dim, deprel_dim) for i in range(max(c["parser_layers"], 1)))
            self.deprel_roots_layers = nn.ModuleList(
                nn.Linear(parser_dim if i == 0 else deprel_dim, deprel_dim) for i in range(max(c["parser_layers"], 1)))
            self.deprel_deps_bias = nn.Parameter(torch.zeros(deprel_dim))
            self.deprel_roots_bias = nn.Parameter(torch.zeros(deprel_dim))
            self.deprel_biaffine = nn.Parameter(torch.zeros(deprel_dim, c["num_deprels"] * deprel_dim))

    def forward(self, sentence_lens, word_ids, charseqs, charseq_lens, charseq_ids, variants=None, embeddings=None,
                parse=True, timings=None):
        """Run the tagger and the first half of the parser.

        Arguments follow `UDPipe2Dataset.next_batch`: `word_ids` and `charseq_ids`
        are [B, T] with T = max(sentence_lens) + 1 (position 0 is the root).
        All tags are always computed (as in the original); the caller decides which
        are written. Returns a dict with `logits[tag]`, `predictions[tag]`, and when
        parsing `heads_logs` [B, T - 1, T] and `deprel_hidden` [B, T, H].
        `timings`: optional `Timings` collecting the seconds per part.
        """
        c = self.config
        time = timer(timings)

        # Character-level embeddings of the unique words in the batch
        with time("network: character GRU"):
            characters = self.character_embeddings(charseqs)
            _, state_fw = self.cle_fw(characters, charseq_lens)
            _, state_bw = self.cle_bw(characters, charseq_lens, reverse=True)
            cle_inputs = torch.cat([state_fw, state_bw], dim=1)[charseq_ids]
        with time("network: shared BiLSTM"):
            hidden = self._shared(word_ids, cle_inputs, variants, embeddings, sentence_lens)

        # Tagger
        logits, predictions = {}, {}
        with time("network: tagger BiLSTM"):
            tag_hidden = hidden[:, 1:]
            for i, rnn in enumerate(self.tag_rnn):
                previous, tag_hidden = tag_hidden, rnn(tag_hidden, sentence_lens)
                if i:
                    tag_hidden = tag_hidden + previous
        for tag in self.tags:
            with time(f"network: tagger {tag}"):
                tag_layer = tag_hidden
                for dense in self.tag_layers[tag]:
                    tag_layer = tag_layer + torch.tanh(dense(tag_layer))
                if tag == "LEMMAS":
                    tag_layer = torch.cat([tag_layer, cle_inputs[:, 1:]], dim=2)
                logits[tag] = self.tag_outputs[tag](tag_layer)
                predictions[tag] = logits[tag].argmax(dim=2)
        with time("network: tagger FEATS"):
            if "FEATS" in predictions and self.consistent_feats is not None:
                predictions["FEATS"] = (F.softmax(logits["FEATS"], dim=2) * self.consistent_feats[predictions["UPOS"]]).argmax(dim=2)

        result = {"logits": logits, "predictions": predictions}
        if not (c["parse"] and parse):
            return result

        # Parser
        with time("network: parser BiLSTM"):
            if c["rnn_layers"] == 0:
                parser_inputs = [hidden]
                for tag in ["UPOS", "XPOS", "FEATS"]:
                    parser_inputs.append(self.parser_tag_embeddings[tag](F.pad(predictions[tag], (1, 0), value=2)))
                hidden = torch.cat(parser_inputs, dim=2)
            for i, rnn in enumerate(self.parser_rnn):
                previous, hidden = hidden, rnn(hidden, sentence_lens + 1)
                if i:
                    hidden = hidden + previous

        with time("network: head scores"):
            head_deps = hidden[:, 1:]
            for dense in self.head_deps_layers:
                head_deps = head_deps + torch.tanh(dense(head_deps))
            head_roots = hidden
            for dense in self.head_roots_layers:
                head_roots = head_roots + torch.tanh(dense(head_roots))
            heads = ((head_deps + self.head_deps_bias) @ self.head_biaffine) @ (head_roots + self.head_roots_bias).transpose(1, 2)
            result["heads_logs"] = F.log_softmax(heads, dim=2)
        result["deprel_hidden"] = hidden
        return result

    def _shared(self, word_ids, cle_inputs, variants, embeddings, sentence_lens):
        """The input layer and the shared RNN layers (with rnn_layers == 0: just the inputs)."""
        c = self.config
        inputs = []
        if c["we_dim"]:
            inputs.append(self.word_embeddings(word_ids))
        if self.cle_added:
            inputs[-1] = inputs[-1] + cle_inputs
        else:
            inputs.append(cle_inputs)
        if c["num_variants"] > 1:
            inputs.append(self.variant_embeddings(variants).unsqueeze(1).expand(-1, word_ids.shape[1], -1))
        if c["embeddings_size"]:
            inputs.append(embeddings)
        inputs = torch.cat(inputs, dim=2)

        hidden = inputs
        for i, rnn in enumerate(self.rnn):
            previous, hidden = hidden, rnn(hidden, sentence_lens + 1)
            if i:
                hidden = hidden + previous
        return hidden

    def deprels(self, deprel_hidden, heads):
        """Predict dependency relations given chosen `heads` [B, T - 1] (0 = root)."""
        return self.deprel_scores(deprel_hidden, heads).argmax(dim=2)

    def deprel_scores(self, deprel_hidden, heads):
        """Dependency relation logits [B, T - 1, deprels] given chosen `heads` [B, T - 1]."""
        deprel_deps = deprel_hidden[:, 1:]
        for i, dense in enumerate(self.deprel_deps_layers):
            deprel_deps = torch.tanh(dense(deprel_deps)) if i == 0 else deprel_deps + torch.tanh(dense(deprel_deps))
        deprel_roots = deprel_hidden.gather(1, heads.unsqueeze(2).expand(-1, -1, deprel_hidden.shape[2]))
        for i, dense in enumerate(self.deprel_roots_layers):
            deprel_roots = torch.tanh(dense(deprel_roots)) if i == 0 else deprel_roots + torch.tanh(dense(deprel_roots))

        batch, words, dim = deprel_deps.shape
        deprels = ((deprel_deps + self.deprel_deps_bias) @ self.deprel_biaffine).reshape(batch, words, -1, dim)
        return (deprels @ (deprel_roots + self.deprel_roots_bias).unsqueeze(3)).squeeze(3)
