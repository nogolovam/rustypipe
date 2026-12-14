"""Convert an original UDPipe 2 model directory to a rustypipe model directory.

The output directory contains:
- config.json: network hyperparameters and model metadata,
- mappings.json: vocabularies (forms, characters, tags, lemma rules, deprels, variants),
- weights.safetensors: the network weights in the layout of `UDPipe2Network`,
- the UDPipe 1 tokenizer models (`*.tokenizer`), copied verbatim.

Usage: rustypipe-convert <udpipe2_model_dir> <output_dir>
"""

import argparse
import ast
import gzip
import json
import os
import shutil
import struct

import torch

from .. import safetensors
from ..network import UDPipe2Network
from .mappings import load_mappings
from .tf_checkpoint import load_checkpoint

FORMAT_VERSION = 1

# Defaults of `UDPipe2.argument_parser` relevant for inference; used when a key
# is missing in a model's options.json (as `UDPipe2.postprocess_arguments` does).
_OPTION_DEFAULTS = {
    "cle_dim": 256, "parse": 1, "parser_layers": 1, "parser_deprel_dim": 128, "rnn_cell": "LSTM",
    "rnn_cell_dim": 512, "rnn_layers": 2, "rnn_layers_parser": 1, "rnn_layers_tagger": 0, "single_root": 1,
    "tags": "UPOS,XPOS,FEATS,LEMMAS", "tag_layers": 1, "variant_dim": 128, "we_dim": 512,
    "wembedding_model": "bert-base-multilingual-uncased-last4", "morphodita": None,
}


def _read_npy(data):
    """Parse a .npy file (numeric dtypes only) into a torch tensor."""
    if data[:6] != b"\x93NUMPY":
        raise ValueError("Not a .npy file")
    major = data[6]
    if major == 1:
        header_len, offset = struct.unpack_from("<H", data, 8)[0], 10
    else:
        header_len, offset = struct.unpack_from("<I", data, 8)[0], 12
    header = ast.literal_eval(data[offset:offset + header_len].decode("latin1"))
    offset += header_len
    dtypes = {"<f4": torch.float32, "<f8": torch.float64, "|b1": torch.bool, "<i4": torch.int32, "<i8": torch.int64,
              "|u1": torch.uint8}
    if header["descr"] not in dtypes or header["fortran_order"]:
        raise ValueError(f"Unsupported .npy layout {header}")
    dtype = dtypes[header["descr"]]
    shape = list(header["shape"])
    numel = 1
    for dim in shape:
        numel *= dim
    raw = bytearray(data[offset:offset + numel * (1 if dtype == torch.bool else dtype.itemsize)])
    if dtype == torch.bool:
        tensor = torch.frombuffer(raw, dtype=torch.uint8).to(torch.bool)
    else:
        tensor = torch.frombuffer(raw, dtype=dtype)
    return tensor.reshape(shape).clone()


def _dense(tensors, name):
    return {"weight": tensors[name + "/kernel"].t().contiguous(), "bias": tensors[name + "/bias"]}


def _lstm_direction(tensors, scope, input_dim, hidden_dim, suffix, forget_bias=1.0):
    """Convert a TF LSTMCell (gates i, j, f, o; kernel [in + h, 4h]) to torch.nn.LSTM parameters."""
    kernel, bias = tensors[scope + "/lstm_cell/kernel"], tensors[scope + "/lstm_cell/bias"]
    if kernel.shape != (input_dim + hidden_dim, 4 * hidden_dim):
        raise ValueError(f"{scope}: unexpected LSTM kernel shape {tuple(kernel.shape)}")
    i, j, f, o = kernel.t().split(hidden_dim, dim=0)
    weight = torch.cat([i, f, j, o], dim=0)
    b_i, b_j, b_f, b_o = bias.split(hidden_dim)
    return {
        "weight_ih_l0" + suffix: weight[:, :input_dim].contiguous(),
        "weight_hh_l0" + suffix: weight[:, input_dim:].contiguous(),
        "bias_ih_l0" + suffix: torch.cat([b_i, b_f + forget_bias, b_j, b_o]),
        "bias_hh_l0" + suffix: torch.zeros(4 * hidden_dim),
    }


def _gru_direction(tensors, scope):
    return {
        "gates_kernel": tensors[scope + "/gru_cell/gates/kernel"],
        "gates_bias": tensors[scope + "/gru_cell/gates/bias"],
        "candidate_kernel": tensors[scope + "/gru_cell/candidate/kernel"],
        "candidate_bias": tensors[scope + "/gru_cell/candidate/bias"],
    }


def _birnn(tensors, scope, cell, input_dim, hidden_dim, prefix, state):
    if cell == "LSTM":
        for direction, suffix in [("fw", ""), ("bw", "_reverse")]:
            for key, value in _lstm_direction(tensors, f"{scope}/{direction}", input_dim, hidden_dim, suffix).items():
                state[f"{prefix}.lstm.{key}"] = value
    else:
        for direction in ["fw", "bw"]:
            for key, value in _gru_direction(tensors, f"{scope}/{direction}").items():
                state[f"{prefix}.{direction}.{key}"] = value


def build_config(options, mappings):
    options = {**_OPTION_DEFAULTS, **options}
    if options.get("morphodita"):
        raise ValueError("Models using a MorphoDiTa dictionary (PDT-C) are not supported")
    tags = options["tags"].split(",") if isinstance(options["tags"], str) else list(options["tags"])
    factors = mappings["factors"]
    return {
        "format_version": FORMAT_VERSION,
        "tags": tags,
        "parse": int(options["parse"]),
        "single_root": int(options["single_root"]),
        "we_dim": options["we_dim"], "cle_dim": options["cle_dim"],
        "rnn_cell": options["rnn_cell"], "rnn_cell_dim": options["rnn_cell_dim"],
        "rnn_layers": options["rnn_layers"], "rnn_layers_tagger": options["rnn_layers_tagger"],
        "rnn_layers_parser": options["rnn_layers_parser"], "tag_layers": options["tag_layers"],
        "parser_layers": options["parser_layers"], "parser_deprel_dim": options["parser_deprel_dim"],
        "variant_dim": options["variant_dim"],
        "num_words": len(factors["FORMS"]["words"]), "num_chars": len(factors["FORMS"]["alphabet"]),
        "num_tags": {tag: len(factors[tag]["words"]) for tag in tags},
        "num_deprels": len(factors["DEPREL"]["words"]),
        "num_variants": len(mappings["variants"]),
        "embeddings_size": mappings["embeddings_size"],
        # The original's option `wembedding_model`: the encoder whose embeddings the network takes.
        "encoder": options["wembedding_model"] if mappings["embeddings_size"] else None,
        "lr_allow_copy": mappings["lr_allow_copy"],
    }


def convert_weights(tensors, config):
    c = config
    state = {}
    if c["we_dim"]:
        state["word_embeddings.weight"] = tensors["word_embeddings"]
    state["character_embeddings.weight"] = tensors["character_embeddings"]
    for direction in ["fw", "bw"]:
        for key, value in _gru_direction(tensors, f"bidirectional_rnn/{direction}").items():
            state[f"cle_{direction}.{key}"] = value
    if c["num_variants"] > 1:
        state["variant_embeddings.weight"] = tensors["variant_embeddings"]

    input_dim = c["we_dim"] + (0 if 2 * c["cle_dim"] == c["we_dim"] else 2 * c["cle_dim"])
    input_dim += (c["variant_dim"] if c["num_variants"] > 1 else 0) + c["embeddings_size"]
    dim = c["rnn_cell_dim"]
    for i in range(c["rnn_layers"]):
        _birnn(tensors, f"word-level-rnn-{i}", c["rnn_cell"], input_dim if i == 0 else dim, dim, f"rnn.{i}", state)
    hidden_dim = dim if c["rnn_layers"] else input_dim
    for i in range(c["rnn_layers_tagger"]):
        _birnn(tensors, f"word-level-rnn-tag-{i}", c["rnn_cell"], hidden_dim if i == 0 else dim, dim, f"tag_rnn.{i}", state)

    # Dense layers are named dense, dense_1, ... in the order the original graph creates them.
    used_dense = []

    def next_dense():
        used_dense.append("dense" if not used_dense else f"dense_{len(used_dense)}")
        return _dense(tensors, used_dense[-1])

    for tag in c["tags"]:
        for layer in range(c["tag_layers"]):
            for key, value in next_dense().items():
                state[f"tag_layers.{tag}.{layer}.{key}"] = value
        for key, value in next_dense().items():
            state[f"tag_outputs.{tag}.{key}"] = value

    if c["parse"]:
        parser_dim = hidden_dim
        if c["rnn_layers"] == 0:
            for tag in ["UPOS", "XPOS", "FEATS"]:
                state[f"parser_tag_embeddings.{tag}.weight"] = tensors[tag + "_embeddings"]
            parser_dim = input_dim + 3 * 128
        for i in range(c["rnn_layers_parser"]):
            _birnn(tensors, f"word-level-rnn-parser-{i}", c["rnn_cell"], parser_dim if i == 0 else dim, dim,
                   f"parser_rnn.{i}", state)
        for name in ["head_deps_layers", "head_roots_layers"]:
            for layer in range(c["parser_layers"]):
                for key, value in next_dense().items():
                    state[f"{name}.{layer}.{key}"] = value
        for name in ["deprel_deps_layers", "deprel_roots_layers"]:
            for layer in range(max(c["parser_layers"], 1)):
                for key, value in next_dense().items():
                    state[f"{name}.{layer}.{key}"] = value
        for name in ["head_deps_bias", "head_roots_bias", "head_biaffine",
                     "deprel_deps_bias", "deprel_roots_bias", "deprel_biaffine"]:
            state[name] = tensors[name]

    # Every dense layer of the checkpoint must have been used exactly once.
    all_dense = {name[:-len("/kernel")] for name in tensors if name.startswith("dense") and name.endswith("/kernel")}
    unused = sorted(all_dense - set(used_dense))
    if unused:
        raise ValueError(f"Unused dense layers in the checkpoint: {unused}")
    return state


def convert(model_dir, output_dir):
    with open(os.path.join(model_dir, "options.json"), encoding="utf-8") as options_file:
        options = json.load(options_file)
    mappings = load_mappings(os.path.join(model_dir, "mappings.pickle"))
    config = build_config(options, mappings)
    config["source_model"] = os.path.basename(os.path.normpath(model_dir))

    tensors = load_checkpoint(os.path.join(model_dir, "weights"))
    state = convert_weights(tensors, config)

    consistent_feats_path = os.path.join(model_dir, "consistent_feats.table")
    if os.path.exists(consistent_feats_path):
        with gzip.open(consistent_feats_path, "rb") as table_file:
            state["consistent_feats"] = _read_npy(table_file.read()).to(torch.float32)

    # Load into the network to verify that all names and shapes match exactly.
    network = UDPipe2Network(config)
    if "consistent_feats" in state:
        network.consistent_feats = torch.empty_like(state["consistent_feats"])
    network.load_state_dict(state, strict=True)

    os.makedirs(output_dir, exist_ok=True)
    safetensors.save_file(state, os.path.join(output_dir, "weights.safetensors"),
                          metadata={"format_version": FORMAT_VERSION})
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=1)
    with open(os.path.join(output_dir, "mappings.json"), "w", encoding="utf-8") as mappings_file:
        json.dump({"factors": mappings["factors"], "variants": mappings["variants"]}, mappings_file, ensure_ascii=False)
    for name in sorted(os.listdir(model_dir)):
        if name.endswith(".tokenizer"):
            shutil.copyfile(os.path.join(model_dir, name), os.path.join(output_dir, name))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", help="Original UDPipe 2 model directory")
    parser.add_argument("output_dir", help="Output directory")
    args = parser.parse_args()
    config = convert(args.model_dir, args.output_dir)
    print(json.dumps({key: config[key] for key in ["source_model", "num_tags", "num_deprels", "num_variants",
                                                   "encoder"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
