"""Diagnose differences between our annotation and the reference for given sentences.

Usage: python diagnose.py <model_dir> <embeddings_root> <variant> <input.conllu> <reference.conllu> <sentence>...

`input.conllu` holds the sentences exactly as the network saw them, in server
batches of 32 (e.g. our own output); sentences are numbered from 0. For each
sentence prints its number of subwords, and for every differing UPOS, XPOS,
FEATS, HEAD or DEPREL our score and the reference choice's score
(for LEMMA: our two best lemma rules).
"""

import argparse

import torch

from rustypipe.core import Document, decode_heads, to_buffer, to_tensor
from rustypipe.model import SERVER_BATCH_SIZE, Model


def reference_sentences(text):
    """Columns of the syntactic words of every sentence."""
    sentences, words = [], []
    for line in text.split("\n"):
        if not line:
            if words:
                sentences.append(words)
                words = []
        elif not line.startswith("#"):
            columns = line.split("\t")
            if columns[0].isdigit():
                words.append(columns)
    if words:
        sentences.append(words)
    return sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("embeddings_root")
    parser.add_argument("variant")
    parser.add_argument("input")
    parser.add_argument("reference")
    parser.add_argument("sentences", type=int, nargs="+")
    args = parser.parse_args()

    model = Model(args.model_dir, args.embeddings_root)
    with open(args.input, encoding="utf-8") as input_file:
        document = Document.from_conllu(input_file.read())
    with open(args.reference, encoding="utf-8") as reference_file:
        reference = reference_sentences(reference_file.read())
    vocabulary = {column: model.vocabulary.words(name)
                  for column, name in [(3, "UPOS"), (4, "XPOS"), (5, "FEATS"), (7, "DEPREL")]}

    for index in args.sentences:
        start = index - index % SERVER_BATCH_SIZE
        end = min(start + SERVER_BATCH_SIZE, len(document))
        i = index - start
        forms = document.forms(start, end)
        subwords, _, parts = model.embeddings.tokenize(forms)
        part_index = sum(len(p) for p in parts[:i])
        print(f"sentence {index}: {len(forms[i])} words, parts {parts[i]}, "
              f"subwords {[len(s) for s in subwords[part_index:part_index + len(parts[i])]]}")

        with torch.inference_mode():
            inputs = model.batch_inputs(document, start, end, args.variant)
            result = model.network(**inputs)
            lens = inputs["sentence_lens"].tolist()
            all_heads = to_tensor(decode_heads(to_buffer(result["heads_logs"], torch.float64), lens,
                                               bool(model.config["single_root"])))
            length, logs, words = lens[i], result["heads_logs"][i], reference[index]
            ours = all_heads[i, :length].tolist()
            ref_heads = [int(columns[6]) for columns in words]

            # Tag margins (FEATS: softmax probability times the consistent-feats mask, as predicted).
            for tag, column in [("UPOS", 3), ("XPOS", 4), ("FEATS", 5)]:
                scores = result["logits"][tag][i]
                if tag == "FEATS" and model.network.consistent_feats is not None:
                    scores = torch.softmax(scores, dim=1) * model.network.consistent_feats[result["predictions"]["UPOS"][i]]
                for d, columns in enumerate(words):
                    ours_tag = vocabulary[column][int(scores[d].argmax())]
                    if ours_tag != columns[column] and columns[column] in vocabulary[column]:
                        ref_id = vocabulary[column].index(columns[column])
                        print(f"  word {d + 1} {tag}: ours {ours_tag} ({float(scores[d].max()):.6f}) "
                              f"reference {columns[column]} ({float(scores[d, ref_id]):.6f})")

            # LEMMA: the reference lemma has no single rule id, so print our two best lemma rules.
            ours_words = reference_sentences(document.write(model.vocabulary, index, index + 1))[0]
            lemma_rules = model.vocabulary.words("LEMMAS")
            for d, columns in enumerate(words):
                if ours_words[d][2] != columns[2]:
                    top = result["logits"]["LEMMAS"][i, d].topk(2)
                    print(f"  word {d + 1} LEMMA: ours {ours_words[d][2]} reference {columns[2]}; our best rules "
                          f"{lemma_rules[int(top.indices[0])]} ({float(top.values[0]):.5f}), "
                          f"{lemma_rules[int(top.indices[1])]} ({float(top.values[1]):.5f})")

            def tree_score(heads):
                return sum(float(logs[d, h]) for d, h in enumerate(heads))

            if ours != ref_heads:
                print(f"  tree log-prob: ours {tree_score(ours):.6f}, reference tree under our scores "
                      f"{tree_score(ref_heads):.6f}")
                for d, (a, b) in enumerate(zip(ours, ref_heads)):
                    if a != b:
                        print(f"  word {d + 1}: head ours {a} ({float(logs[d, a]):.5f}) "
                              f"reference {b} ({float(logs[d, b]):.5f})")

            # Deprel margins, given the reference heads.
            heads = all_heads.clone()
            heads[i, :length] = torch.tensor(ref_heads)
            scores = model.network.deprel_scores(result["deprel_hidden"], heads)[i]
            deprels = vocabulary[7]
            for d, columns in enumerate(words):
                ours_deprel = deprels[int(scores[d].argmax())]
                if ours_deprel != columns[7]:
                    ref_id = deprels.index(columns[7])
                    print(f"  word {d + 1} (given reference heads): deprel ours {ours_deprel} "
                          f"({float(scores[d].max()):.5f}) reference {columns[7]} ({float(scores[d, ref_id]):.5f})")


if __name__ == "__main__":
    main()
