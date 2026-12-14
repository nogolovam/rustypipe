"""`annotate()`: UDPipe 2 annotation of a text, a file or a folder of files."""

import os

# .pipeline (torch and the Rust core) is imported inside the functions: the Docker backend
# (docker.py) uses this module's path helpers on systems without either.

INPUT_SUFFIXES = {"text": ".txt", "conllu": ".conllu"}
OUTPUT_SUFFIX = ".conllu"


def annotate(path=None, *, model, output=None, text=None, input="text", tokenizer="", tagger=True, parser=True,
             workers=None, threads=None, models_dir=None, model_path=None, embeddings_path=None, device="cpu",
             download=True, sud=False):
    """Annotate with UDPipe 2 (tokenizer, tagger, lemmatizer, parser) as the UDPipe 2 REST service does.

    Input, one of:
    - `text`: a string,
    - `path`: a file, a folder with files to annotate (all `*.txt`, or all `*.conllu` with
      `input="conllu"`; not recursive), or a list of files (with distinct names). Files are read
      as the official client reads them (UTF-8 with an optional BOM, line ends kept).
    Output: without `output`, the CoNLL-U is returned (a string; for a folder or a list a dict
    mapping each input file path to its CoNLL-U). With `output`, the CoNLL-U is written there and
    the written path(s) returned: for a folder or a list, `output` is a folder receiving
    `<name>.conllu` per input file; for a file or text, `output` is a file path (or an existing
    folder to write `<name>.conllu` to).

    `model`: a model name or alias as on the UDPipe 2 server ("czech", "cs", "czech-cac",
    "german-hdt-ud-2.17-251125", ...; see `python -m rustypipe models`), or a loaded `Pipeline`
    (to annotate several inputs with one model without reloading it).
    `input`: "text" (raw text, tokenized) or "conllu" (tokenized CoNLL-U; annotated as the REST
    API's input=conllu). `tokenizer`: tokenizer options for raw text, e.g. "presegmented",
    "normalized_spaces", "ranges" (joined by ";"). `tagger`, `parser`: run the tagger+lemmatizer
    and/or the parser.
    `workers`, `threads`: worker processes (on a GPU: threads sharing one model) and torch threads
    per process (default: derived from the CPU count, available memory and the input size; ignored
    for a loaded `Pipeline`). `models_dir`, `model_path`, `embeddings_path`, `download`, `device`:
    see `Pipeline.load`. `sud`: convert the result from UD to SUD (see `rustypipe.sud`), on
    `workers` x `threads` threads.
    """
    from .pipeline import Pipeline, default_parallelism
    from .sud import convert, ensure_rules

    if (path is None) == (text is None):
        raise ValueError("Give exactly one of `path` (a file or folder) and `text`")
    if input not in INPUT_SUFFIXES:
        raise ValueError(f"Unknown input format {input!r}; use 'text' or 'conllu'")
    if input == "conllu" and tokenizer:
        raise ValueError("Tokenizer options apply only to input='text'")
    tokenizer = (tokenizer or "") if input == "text" else None
    if sud and not parser:
        raise ValueError("The SUD conversion needs the parser")
    rules_dir = ensure_rules(models_dir, download) if sud else None

    if text is not None:
        jobs, many = [(None, text)], False
    else:
        files, many = input_files(path, input)
        jobs = [(file, None) for file in files]
    targets = _output_paths(many, [file for file, _ in jobs], output)

    pipeline, own_pipeline = model, False
    if not isinstance(model, Pipeline):
        if workers is None:
            size = len(text) if text is not None else sum(os.path.getsize(file) for file, _ in jobs)
            workers, auto_threads = default_parallelism(size)
            threads = threads or auto_threads
        pipeline = Pipeline.load(model, models_dir=models_dir, model_path=model_path,
                                 embeddings_path=embeddings_path, workers=workers, threads=threads, device=device,
                                 download=download)
        own_pipeline = True
    try:
        results = {}
        for (file, data), conllu in _annotate_jobs(pipeline, jobs, tokenizer, tagger, parser):
            if sud:
                threads = pipeline.workers * pipeline.threads if pipeline.threads else None
                conllu = convert(conllu, threads, rules_dir=rules_dir)
            if targets is None:
                results[file] = conllu
            else:
                write_output(targets[file], conllu)
    finally:
        if own_pipeline:
            pipeline.close()

    if targets is None:
        return results if many else results[jobs[0][0]]
    return list(targets.values()) if many else targets[jobs[0][0]]


def write_output(target, conllu):
    """Write UTF-8 with LF line ends, atomically: an interrupted run never leaves a partial file under
    the final name (so "the output exists" can mean "done", e.g. when resuming a large job)."""
    if os.path.dirname(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
    partial = target + ".partial"
    with open(partial, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(conllu)
    os.replace(partial, target)


def input_files(path, input):
    """(files, many): the files to annotate for `path` (a file, a folder or a list of files), and
    whether the result is per file (folder or list) rather than one."""
    if isinstance(path, (list, tuple)):
        files = [os.fspath(file) for file in path]
        if not files:
            raise ValueError("The list of input files is empty")
        for file in files:
            if not os.path.isfile(file):
                raise FileNotFoundError(f"No such file: {file}")
        names = [_output_name(file) for file in files]
        if len(set(names)) != len(names):
            raise ValueError("Input files with the same name would get the same output file "
                             f"(e.g. {[n for n in names if names.count(n) > 1][0]})")
        return files, True
    if os.path.isdir(path):
        return _folder_inputs(path, input), True
    if os.path.isfile(path):
        return [os.fspath(path)], False
    raise FileNotFoundError(f"No such file or folder: {path}")


def _folder_inputs(folder, input):
    suffix = INPUT_SUFFIXES[input]
    files = sorted(os.path.join(folder, name) for name in os.listdir(folder)
                   if name.endswith(suffix) and os.path.isfile(os.path.join(folder, name)))
    if not files:
        raise FileNotFoundError(f"No *{suffix} files in {folder}")
    return files


def _output_paths(many, files, output):
    """Map each input file (None for `text`) to its output file; None when returning the results."""
    if output is None:
        return None
    output = os.fspath(output)
    if many:
        if os.path.isfile(output):
            raise ValueError(f"The output of a folder or list of files must be a folder, not the file {output}")
        targets = {file: os.path.join(output, _output_name(file)) for file in files}
    else:
        name = _output_name(files[0]) if files[0] is not None else "text" + OUTPUT_SUFFIX
        target = os.path.join(output, name) if os.path.isdir(output) or output.endswith(("/", os.sep)) else output
        targets = {files[0]: target}
    for file, target in targets.items():
        if file is not None and os.path.abspath(file) == os.path.abspath(target):
            raise ValueError(f"Refusing to overwrite the input file {file}; choose another output")
    return targets


def _output_name(file):
    return os.path.splitext(os.path.basename(file))[0] + OUTPUT_SUFFIX


def _read(file):
    # As the official client (udpipe2_client.py) reads its input files.
    with open(file, "r", encoding="utf-8-sig", newline="") as input_file:
        return input_file.read()


def _annotate_jobs(pipeline, jobs, tokenizer, tagger, parser):
    """Yield ((file, data), conllu) per job. With worker processes, the batches of several files are
    annotated together, so that many small files keep all workers busy; every file is still processed
    exactly as one request to the server."""
    from .pipeline import HEADER, TooLongError

    group, group_batches = [], 0
    target = 4 * pipeline.workers if pipeline.workers > 1 else 1
    for index, (file, data) in enumerate(jobs):
        if data is None:
            data = _read(file)
        try:
            batches = pipeline.prepare(data, tokenizer)
        except TooLongError as error:
            raise TooLongError(f"{file}: {error}" if file is not None else str(error)) from None
        group.append(((file, None), batches))
        group_batches += len(batches)
        if group_batches >= target or index == len(jobs) - 1:
            outputs = pipeline.annotate_batches([batch for _, batches in group for batch in batches], tagger, parser)
            start = 0
            header = HEADER.format(pipeline.name)
            for job, batches in group:
                yield job, header + "".join(outputs[start:start + len(batches)])
                start += len(batches)
            group, group_batches = [], 0
