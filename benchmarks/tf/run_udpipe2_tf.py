# This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
#
# Copyright 2026 Michaela Nogolová and Lennert De Smet.
# Based on the UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> server (udpipe2_server.py) and its wembedding_service,
# Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
# Mathematics and Physics, Charles University in Prague, Czech Republic.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""The original UDPipe 2 (TensorFlow, ../udpipe) run locally, with the time spent in every step.

Usage (WSL, from the repo root):
  bash benchmarks/tf/env.sh python benchmarks/tf/run_udpipe2_tf.py <input.txt|input.conllu> <variant> <name>
      <output.conllu> [--input conllu] [--threads N] [--embeddings original|split|check] [--repeat N]

Processes the input exactly as `udpipe2_server.py` handles a /process request
with output=conllu (tokenizer= for raw text, or input=conllu), using the
server's own classes (`Models`, `UDPipe2`, `UDPipe2Dataset`, `WEmbeddings`).
Nothing in ../udpipe is modified: `Model.predict`, `UDPipe2.predict` and
`WEmbeddings.compute_embeddings` are re-stated here step by step (same calls,
same order) with timers around the steps.

The embeddings function of the original is one TF graph (transformer, mean of
the last 4 layers, segment mean). `--embeddings split` runs it as two graphs
(transformer + layer mean; subword pooling) to time them separately;
`--embeddings check` runs both forms and counts batches whose embeddings are not
bitwise equal (the original's values are used). `--threads 0` = TF default
(the server's default). Model loading and a warm-up run (first ~20k characters)
are reported separately; the output written is that of the last timed run.
"""

import argparse
import contextlib
import io
import itertools
import os
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("UDPIPE2_SOURCE", ROOT.parent / "udpipe"))
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT / "tests/reference"))

from raw_text import raw_text  # noqa: E402

WARM_UP_CHARACTERS = 20_000
HEADER = ("# generator = UDPipe 2, https://lindat.mff.cuni.cz/services/udpipe\n"
          "# udpipe_model = {}\n"
          "# udpipe_model_licence = CC BY-NC-SA\n")


class Timings:
    def __init__(self):
        self.seconds = {}

    @contextlib.contextmanager
    def __call__(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("variant")
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", dest="input_format", choices=["text", "conllu"], default="text")
    parser.add_argument("--threads", type=int, default=8, help="TF inter/intra-op threads (0: TF default)")
    parser.add_argument("--embeddings", choices=["original", "split", "check"], default="split")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--model_path", type=Path,
                        default=ROOT / "models/udpipe2-ud-2.17-251125/cs_all-ud-2.17-251125.model")
    args = parser.parse_args()

    start = time.perf_counter()
    import numpy as np
    import tensorflow as tf
    import udpipe2_dataset
    import udpipe2_server
    import ufal.chu_liu_edmonds
    import wembedding_service.wembeddings.wembeddings as wembeddings_module

    server_args = argparse.Namespace(
        batch_size=32, threads=args.threads, default_model=args.name, preload_models=["all"], wembedding_preload_models=["robeczech-base-last4"],
        optional_semaphore=contextlib.nullcontext())
    server_args.wembedding_server = wembeddings_module.WEmbeddings(
        threads=server_args.threads, preload_models=server_args.wembedding_preload_models)
    wembedding_server = server_args.wembedding_server
    we_model = wembedding_server._models["robeczech-base-last4"]

    # The two halves of the original embeddings graph (see WEmbeddings._Model.load).
    def transformer(subwords):
        layers = we_model._transformers_model(
            (tf.maximum(subwords, 0), tf.cast(tf.not_equal(subwords, -1), tf.int32))).hidden_states
        return tf.math.reduce_mean(layers[we_model._layer_start:we_model._layer_end], axis=0)

    def pooling(subword_embeddings, segments):
        def average_subwords(embeddings_and_segments):
            subword_embeddings, segments = embeddings_and_segments
            return tf.math.segment_mean(subword_embeddings, segments)
        return tf.map_fn(average_subwords, (subword_embeddings[:, 1:], segments), dtype=tf.float32)[:, :-1]

    transformer = tf.function(transformer).get_concrete_function(tf.TensorSpec(shape=[None, None], dtype=tf.int32))
    pooling = tf.function(pooling).get_concrete_function(
        tf.TensorSpec(shape=[None, None, None], dtype=tf.float32), tf.TensorSpec(shape=[None, None], dtype=tf.int32))
    check = {"batches": 0, "unequal": 0, "max_abs_diff": 0.0}
    # The UDPipe 2 network is loaded only now: tracing new functions of the Keras
    # transformer after a tf.compat.v1 graph was built fails ("invalid state").
    server_args.models = [args.name, str(args.model_path), args.variant, "acknowledgements"]
    model = udpipe2_server.Models(server_args).models_list[0]
    network = model._network
    assert network.args.wembedding_model == "robeczech-base-last4"
    import_and_load_seconds = time.perf_counter() - start

    def compute_embeddings(sentences, T):
        """WEmbeddings.compute_embeddings, timed."""
        embeddings = []
        if not sentences:
            return embeddings
        self, model_ = wembedding_server, we_model
        with T("embeddings: subword tokenization"):
            sentences_subwords = model_.tokenizer(
                [(" " if i else "") + word[:self._max_form_len] for sentence in sentences for i, word in enumerate(sentence)],
                add_special_tokens=False
            ).input_ids

            subwords, segments, parts = [], [], []
            for sentence in sentences:
                segments.append([])
                subwords.append([])
                parts.append([0])
                sentence_subwords, sentences_subwords = sentences_subwords[:len(sentence)], sentences_subwords[len(sentence):]
                for word_subwords in sentence_subwords:
                    if len(subwords[-1]) + len(word_subwords) > self.MAX_SUBWORDS_PER_SENTENCE:
                        subwords[-1] = model_.tokenizer.build_inputs_with_special_tokens(subwords[-1])
                        segments.append([])
                        subwords.append([])
                        parts[-1].append(0)
                    segments[-1].extend([parts[-1][-1]] * len(word_subwords))
                    subwords[-1].extend(word_subwords)
                    parts[-1][-1] += 1
                subwords[-1] = model_.tokenizer.build_inputs_with_special_tokens(subwords[-1])

            max_sentence_len = max(len(sentence) for sentence in sentences)
            max_subwords = max(len(sentence) for sentence in subwords)

            np_subwords = np.full([len(subwords), max_subwords], -1, np.int32)
            for i, subword in enumerate(subwords):
                np_subwords[i, :len(subword)] = subword

            np_segments = np.full([len(segments), max_subwords - 1], max_sentence_len, np.int32)
            for i, segment in enumerate(segments):
                np_segments[i, :len(segment)] = segment

        if args.embeddings == "original":
            with T("embeddings: transformer + pooling (one TF graph)"):
                embeddings_with_parts = model_.compute_embeddings(np_subwords, np_segments).numpy()
        else:
            with T("embeddings: transformer"):
                subword_embeddings = transformer(tf.constant(np_subwords))
                subword_embeddings.numpy()  # wait for the result
            with T("embeddings: pooling"):
                embeddings_with_parts = pooling(subword_embeddings, tf.constant(np_segments)).numpy()
            if args.embeddings == "check":
                original = model_.compute_embeddings(np_subwords, np_segments).numpy()
                check["batches"] += 1
                if original.shape != embeddings_with_parts.shape or not np.array_equal(original, embeddings_with_parts):
                    check["unequal"] += 1
                    if original.shape == embeddings_with_parts.shape:
                        check["max_abs_diff"] = max(check["max_abs_diff"],
                                                    float(np.max(np.abs(original - embeddings_with_parts))))
                embeddings_with_parts = original

        with T("embeddings: pooling"):
            current_sentence_part = 0
            for sentence_parts in parts:
                embeddings.append(np.concatenate(
                    [embeddings_with_parts[current_sentence_part + i, :sentence_part] for i, sentence_part in enumerate(sentence_parts)],
                    axis=0))
                current_sentence_part += len(sentence_parts)
        return embeddings

    def network_predict(dataset, network_args, T):
        """UDPipe2.predict(dataset, evaluating=False, args), timed."""
        self = network.network
        conllu, sentences = io.StringIO(), 0
        while not dataset.epoch_finished():
            with T("UDPipe 2 dataset: next_batch (Python)"):
                sentence_lens, word_ids, charseq_ids, charseqs, charseq_lens = dataset.next_batch(network_args.batch_size)

            feeds = {self.is_training: False, self.sentence_lens: sentence_lens,
                     self.charseqs: charseqs[dataset.FORMS], self.charseq_lens: charseq_lens[dataset.FORMS],
                     self.word_ids: word_ids[dataset.FORMS], self.charseq_ids: charseq_ids[dataset.FORMS]}
            if dataset.variants > 1:
                feeds[self.variants] = word_ids[dataset.VARIANT]
            if dataset.embeddings_size:
                feeds[self.embeddings] = word_ids[dataset.EMBEDDINGS]

            targets = [self.predictions]
            assert not self.morphodita
            if network_args.parse: targets.extend([self.heads_logs, self.deprel_hidden_layer])
            with T("network: tagger + parser (TF)"):
                predictions, *other_values = self.session.run(targets, feeds)
            if network_args.parse: prior_heads, deprel_hidden_layer, *other_values = other_values

            if network_args.parse:
                with T("tree decoding (ufal.chu_liu_edmonds)"):
                    heads = np.zeros(prior_heads.shape[:2], dtype=np.int32)
                    for i in range(len(sentence_lens)):
                        padded_heads = np.pad(prior_heads[i][:sentence_lens[i], :sentence_lens[i] + 1].astype(np.float64),
                                              ((1, 0), (0, 0)), mode="constant")
                        if network_args.single_root:
                            padded_heads[:, 0] = np.nan
                            padded_heads[1 + np.argmax(prior_heads[i][:sentence_lens[i], 0]), 0] = 0
                        chosen_heads, _ = ufal.chu_liu_edmonds.chu_liu_edmonds(padded_heads)
                        heads[i, :sentence_lens[i]] = chosen_heads[1:]
                with T("network: deprels (TF)"):
                    deprels = self.session.run(self.predictions_deprel,
                                               {self.is_training: False, self.deprel_hidden_layer: deprel_hidden_layer, self.deprel_heads: heads})

            with T("UDPipe 2 dataset write (Python)"):
                for i in range(len(sentence_lens)):
                    overrides = [None] * dataset.FACTORS
                    for tag in network_args.tags: overrides[dataset.FACTORS_MAP[tag]] = predictions[tag][i]
                    if network_args.parse:
                        overrides[dataset.HEAD] = heads[i]
                        overrides[dataset.DEPREL] = deprels[i]
                    dataset.write_sentence(conllu, sentences, overrides)
                    sentences += 1
        return conllu.getvalue()

    def predict(sentences, tag, parse, writer, T):
        """udpipe2_server.Models.Model.predict, timed."""
        if tag or parse:
            network.load()
            with T("UDPipe 1 CoNLL-U write (ufal)"):
                wembedding_input, conllu_input = [], []
                for sentence in sentences:
                    wembedding_input.append([word.form for word in sentence.words[1:]])
                    conllu_input.append(model._conllu_output.writeSentence(sentence))
            if network.args.wembedding_model:
                wembeddings = compute_embeddings(wembedding_input, T)
            else:
                wembeddings = []
            with T("UDPipe 2 dataset: construction (Python)"):
                dataset = udpipe2_dataset.UDPipe2Dataset(text="".join(conllu_input), train=network.train, shuffle_batches=False,
                                                         embeddings=wembeddings, override_variant=model._variant)
            network_args = argparse.Namespace(**vars(network.args))
            if not tag: network_args.tags = []
            if not parse: network_args.parse = 0
            predicted = network_predict(dataset, network_args, T)
            with T("output: UDPipe 1 CoNLL-U read (ufal)"):
                sentences = list(model._read(predicted, model._conllu_input))
        with T("output: UDPipe 1 CoNLL-U write (ufal)"):
            output = []
            for sentence in sentences:
                output.append(writer.writeSentence(sentence))
            output.append(writer.finishDocument())
            return "".join(output)

    def process(data, tokenizer, T):
        """The /process handler for output=conllu, tagger and parser, timed."""
        with T("NFC normalization"):
            data = unicodedata.normalize("NFC", data)
        if tokenizer is not None:
            with T("tokenizer (UDPipe 1, ufal)"):
                sentences = model.tokenize(data, tokenizer)
        else:
            with T("UDPipe 1 CoNLL-U read (ufal)"):
                sentences = model.read(data, "conllu")
        writer = model.create_writer("conllu")
        output, batch = [HEADER.format(model.names[0])], []
        for sentence in itertools.chain(sentences, ["EOF"]):
            if sentence == "EOF" or len(batch) == server_args.batch_size:
                output.append(predict(batch, True, True, writer, T))
                batch = []
            batch.append(sentence)
        return "".join(output)

    data = args.input.read_text(encoding="utf-8")
    tokenizer = None
    if args.input_format == "text":
        tokenizer = ""
        if args.input.suffix == ".conllu":
            data = raw_text(data)
    warm_up = data[:data.find("\n\n", WARM_UP_CHARACTERS) + 2] if len(data) > WARM_UP_CHARACTERS else data

    start = time.perf_counter()
    process(warm_up, tokenizer, Timings())
    warm_up_seconds = time.perf_counter() - start

    print(f"{args.input.name} ({args.input_format}, {args.variant}): original UDPipe 2, TF {tf.__version__}, "
          f"threads {args.threads or 'default'}, embeddings {args.embeddings}")
    print(f"  {'imports + model loading (not in total)':<48} {import_and_load_seconds:9.2f} s")
    print(f"  {'warm-up (not in total)':<48} {warm_up_seconds:9.2f} s")
    for run in range(args.repeat):
        T = Timings()
        start = time.perf_counter()
        output = process(data, tokenizer, T)
        total = time.perf_counter() - start
        words = sum(1 for line in output.split("\n") if line[:1].isdigit() and line.split("\t", 1)[0].isdigit())
        sentences = output.count("\n\n")
        print(f"run {run + 1}: {sentences} sentences, {words} words")
        rows = sorted(T.seconds.items(), key=lambda item: -item[1])
        rows.append(("other (Python glue)", total - sum(T.seconds.values())))
        for name, seconds in rows:
            print(f"  {name:<48} {seconds:9.2f} s {100 * seconds / total:6.1f} %")
        print(f"  {'TOTAL (elapsed)':<48} {total:9.2f} s  {words / total:,.0f} words/s", flush=True)
    if args.embeddings == "check":
        print(f"embeddings check: {check['unequal']} of {check['batches']} batches not bitwise equal "
              f"(max abs diff {check['max_abs_diff']:.3g}; incl. warm-up)")
    args.output.write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
