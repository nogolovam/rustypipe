"""Command line: `python -m rustypipe annotate|sud|models|download ...` (see `--help`)."""

import argparse
import sys


def _annotate(args):
    from . import annotate  # native, or the Docker image where the native core cannot run
    from .models import resolve

    resolve(args.model)  # fail on an unknown name before reading any input
    options = dict(model=args.model, input=args.input, tokenizer=args.tokenizer, tagger=not args.no_tagger,
                   parser=not args.no_parser, workers=args.workers, threads=args.threads, models_dir=args.models_dir,
                   model_path=args.model_path, embeddings_path=args.embeddings_path, device=args.device,
                   download=not args.no_download, sud=args.sud)
    if args.path == "-":
        result = annotate(text=sys.stdin.buffer.read().decode("utf-8-sig"), output=args.output, **options)
    else:
        result = annotate(args.path, output=args.output, **options)
    _deliver(result, args.output)


def _sud(args):
    from . import to_sud

    options = dict(threads=args.threads, models_dir=args.models_dir, rules_dir=args.rules_dir,
                   download=not args.no_download)
    if args.path == "-":
        result = to_sud(text=sys.stdin.buffer.read().decode("utf-8-sig"), output=args.output, **options)
    else:
        result = to_sud(args.path, output=args.output, **options)
    _deliver(result, args.output)


def _deliver(result, output):
    """Write the result to stdout, or list the written files on stderr."""
    if output is None:
        if isinstance(result, dict):
            result = "".join(result.values())
        sys.stdout.buffer.write(result.encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        for path in result if isinstance(result, list) else [result]:
            print(path, file=sys.stderr)


def _models(args):
    from .models import catalog

    models, by_name = catalog()
    for model in models:
        aliases = [name for name in model.names[1:] if by_name[name] is model]
        if args.query is None or any(args.query in name for name in model.names):
            print(f"{model.name}\t{model.file}\t{model.variant}\t{' '.join(aliases)}")


def _download(args):
    from .models import default_models_dir, encoder_name, ensure_embeddings, ensure_model, resolve
    import json
    import os

    models_dir = args.models_dir or default_models_dir()
    for name in args.model:
        info = resolve(name)
        path = ensure_model(info, models_dir)
        with open(os.path.join(path, "config.json"), encoding="utf-8") as config_file:
            embeddings = encoder_name(json.load(config_file))
        if embeddings:
            ensure_embeddings(embeddings, os.path.join(models_dir, "hf"))
        print(f"{info.name}: {path}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rustypipe", description="UDPipe 2 annotation.")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("annotate", help="annotate a file, a folder of files or stdin",
                                  description="Annotate raw text or CoNLL-U as the UDPipe 2 REST service; "
                                              "output CoNLL-U.")
    command.add_argument("path", help="input file, folder (all *.txt, or *.conllu with --input conllu) or - for stdin")
    command.add_argument("-m", "--model", required=True, help="model name or alias, e.g. czech, cs, czech-cac, "
                                                              "german-gsd-ud-2.17-251125 (see the models command)")
    command.add_argument("-o", "--output", default=None,
                         help="output file (folder for folder input); default: stdout")
    command.add_argument("--input", choices=["text", "conllu"], default="text", help="input format (default: text)")
    command.add_argument("--tokenizer", default="",
                         help="tokenizer options, e.g. presegmented, normalized_spaces, ranges (joined by ;)")
    command.add_argument("--no-tagger", action="store_true", help="do not tag and lemmatize")
    command.add_argument("--no-parser", action="store_true", help="do not parse")
    command.add_argument("--workers", type=int, default=None, help="worker processes (default: automatic)")
    command.add_argument("--threads", type=int, default=None, help="torch threads per process (default: automatic)")
    command.add_argument("--device", default="cpu", help="torch device for the networks, e.g. cuda (default: cpu)")
    command.add_argument("--models-dir", default=None,
                         help="model cache (default: $RUSTYPIPE_HOME or ~/.cache/rustypipe)")
    command.add_argument("--model-path", default=None, help="a converted model directory to use")
    command.add_argument("--embeddings-path", default=None, help="the HuggingFace encoders directory to use")
    command.add_argument("--no-download", action="store_true", help="fail instead of downloading a missing model")
    command.add_argument("--sud", action="store_true", help="convert the output from UD to SUD")
    command.set_defaults(function=_annotate)

    command = commands.add_parser("sud", help="convert CoNLL-U from UD to SUD",
                                  description="Convert UD CoNLL-U to SUD, as grew transform with the SUD rules.")
    command.add_argument("path", help="input file, folder (all *.conllu) or - for stdin")
    command.add_argument("-o", "--output", default=None,
                         help="output file (folder for folder input); default: stdout")
    command.add_argument("--threads", type=int, default=None, help="threads (default: all CPUs)")
    command.add_argument("--models-dir", default=None,
                         help="cache for the rules (default: $RUSTYPIPE_HOME or ~/.cache/rustypipe)")
    command.add_argument("--rules-dir", default=None, help="a folder with the conversion rules to use")
    command.add_argument("--no-download", action="store_true", help="fail instead of downloading the rules")
    command.set_defaults(function=_sud)

    command = commands.add_parser("models", help="list the model names (name, model file, treebank, aliases)")
    command.add_argument("query", nargs="?", default=None, help="show only names containing this text")
    command.set_defaults(function=_models)

    command = commands.add_parser("download", help="download and convert models into the model cache")
    command.add_argument("model", nargs="+", help="model names or aliases")
    command.add_argument("--models-dir", default=None,
                         help="model cache (default: $RUSTYPIPE_HOME or ~/.cache/rustypipe)")
    command.set_defaults(function=_download)

    args = parser.parse_args(argv)
    from .docker import DockerError  # no torch, no native code

    try:
        args.function(args)
    except (ValueError, FileNotFoundError, DockerError) as error:
        print(f"rustypipe: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
