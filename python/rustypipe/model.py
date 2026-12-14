"""Loading a converted model and annotating CoNLL-U input."""

import json
import os

import torch

from . import safetensors
from .core import Document, Vocabulary, decode_heads, to_buffer, to_tensor
from .embeddings import ContextualEmbeddings
from .models import encoder_name
from .network import UDPipe2Network
from .timing import timer

# The UDPipe 2 server processes the input in batches of this many sentences
# (its --batch_size default). Batch composition influences the parser's root
# selection, so it must match for identical output.
SERVER_BATCH_SIZE = 32


class Model:
    def __init__(self, path, embeddings_root, device="cpu", threads=None):
        if threads:
            torch.set_num_threads(threads)
        with open(os.path.join(path, "config.json"), encoding="utf-8") as config_file:
            self.config = json.load(config_file)
        self.vocabulary = Vocabulary.from_file(os.path.join(path, "mappings.json"))
        state = safetensors.load_file(os.path.join(path, "weights.safetensors"))
        self.network = UDPipe2Network(self.config)
        if "consistent_feats" in state:
            self.network.consistent_feats = torch.empty_like(state["consistent_feats"])
        self.network.load_state_dict(state, strict=True)
        self.network.to(device).eval()
        self.device = device
        encoder = encoder_name(self.config)
        self.embeddings = ContextualEmbeddings(encoder, embeddings_root, device) if encoder else None

    @torch.inference_mode()
    def annotate_conllu(self, conllu, variant=None, tag=True, parse=True, batch_size=SERVER_BATCH_SIZE, timings=None):
        """Tag and/or parse CoNLL-U text; returns CoNLL-U text."""
        with timer(timings)("UDPipe 2 dataset read (Rust)"):
            document = Document.from_conllu(conllu)
        output = []
        for start in range(0, len(document), batch_size):
            end = min(start + batch_size, len(document))
            output.append(self.annotate_batch(document, start, end, variant, tag, parse, timings))
        return "".join(output)

    def batch_inputs(self, document, start, end, variant, timings=None):
        """The network inputs of sentences `start..end`, as tensors on the model's device."""
        time = timer(timings)
        with time("network inputs (Rust)"):
            inputs = {key: to_tensor(value) for key, value in document.batch(self.vocabulary, start, end, variant).items()}
        if self.embeddings is not None:
            with time("embeddings: forms"):
                forms = document.forms(start, end)
            embeddings = self.embeddings.compute(forms, timings)
            with time("embeddings: pooling"):
                batch, width = inputs["word_ids"].shape
                # UDPipe 2 stores the embeddings of a batch as float16.
                batch_embeddings = torch.zeros(batch, width, embeddings[0].shape[1], dtype=torch.float16)
                for i, sentence_embeddings in enumerate(embeddings):
                    batch_embeddings[i, 1:1 + sentence_embeddings.shape[0]] = sentence_embeddings.to(torch.float16)
                inputs["embeddings"] = batch_embeddings.to(torch.float32)
        return {key: value.to(self.device) for key, value in inputs.items()}

    @torch.inference_mode()
    def annotate_batch(self, document, start, end, variant, tag, parse, timings=None):
        """CoNLL-U of sentences `start..end` of `document`, tagged and/or parsed as one network batch."""
        time = timer(timings)
        tags = self.config["tags"] if tag else []
        parse = bool(parse and self.config["parse"])
        if not tags and not parse:
            with time("UDPipe 2 dataset write (Rust)"):
                return document.write(self.vocabulary, start, end)

        inputs = self.batch_inputs(document, start, end, variant, timings)
        result = self.network(**inputs, parse=parse, timings=timings)
        with time("predictions to buffers"):
            overrides = {tag_name: to_buffer(result["predictions"][tag_name], torch.int64) for tag_name in tags}
        if parse:
            lens = inputs["sentence_lens"].tolist()
            with time("tree decoding (Rust)"):
                # The original decodes float64 copies of the log-probabilities.
                heads = to_tensor(decode_heads(to_buffer(result["heads_logs"], torch.float64), lens,
                                               bool(self.config["single_root"])))
            with time("network: deprels"):
                deprels = self.network.deprels(result["deprel_hidden"], heads.to(self.device))
                overrides["HEAD"] = to_buffer(heads, torch.int64)
                overrides["DEPREL"] = to_buffer(deprels, torch.int64)
        with time("UDPipe 2 dataset write (Rust)"):
            return document.write(self.vocabulary, start, end, overrides)
