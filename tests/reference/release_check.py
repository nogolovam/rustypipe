"""Check an installed rustypipe against known-good outputs, e.g. a release wheel on a new system.

Downloads the UD 2.17 test sets of Czech CAC, FicTree and CLTT and German GSD from GitHub,
annotates the Czech ones from CoNLL-U and from raw text (models czech-cac, czech-fictree and
czech-cltt, downloaded and converted on first use) and converts all four to SUD (rules downloaded
on first use). The SHA-256 digests of the outputs, without the generator/model header lines,
must equal those of the original UDPipe 2 (TensorFlow, on CPU) and of Grew 1.21.0.

    python tests/reference/release_check.py <work dir> [--models-dir DIR] [--device cuda] [--quick]

Runs `python -m rustypipe` with this interpreter, from the work directory, so the installed
package is checked, not a source checkout. `--quick`: Czech CAC only. On a GPU (`--device cuda`)
annotations may differ from the CPU in near-ties (see docs/verification.md): differences are
then counted and reported, not failed. Standard library only; exit status 0 iff all checks pass.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request

UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_{repo}/r2.17/{treebank}-ud-test.conllu"
HEADER = ("# generator = ", "# udpipe_model = ", "# udpipe_model_licence = ")

# treebank -> (UD repository, model, SHA-256 of the test set, of the annotation from CoNLL-U and
# from raw text by UDPipe 2 (header removed), of the SUD conversion by Grew)
EXPECTED = {
    "cs_cac": ("Czech-CAC", "czech-cac",
               "71c03ef1ab14451e294bbc0d7896ea4f8a3faf26790fc2f04cc473e62e43162c",
               "28565cca947f79095cfff7655935eba390f69854173a651256370e12337ec0b9",
               "590177e5065ad452bf4d57c6ba325351f56643051a199405874c45a511941d3a",
               "c5401c72a60bc50e655a94ba3a5beb10230716f7119a14e73f1b6a4aacecd4bc"),
    "cs_fictree": ("Czech-FicTree", "czech-fictree",
                   "94e0fd0011d91010b2967bf5230c596d4235e754bd8bae086d73e32832155f39",
                   "a3b2665142bf47a15e1e1ca1d6ac64773212957113903780f29d11f52c119715",
                   "afd3c24c10923f6fea1dbc86918d06a63e0a2fa370fe537d9dec20dc1ae898f1",
                   "92c9764f5a6cba9ca8cfc9c25a5e42bd96bac63f7dea4421191bcb5ee42b43ac"),
    "cs_cltt": ("Czech-CLTT", "czech-cltt",
                "22c4c7a972d685b9d2408b39ede626f23c39be6756c625462020dbf12223f258",
                "a66ab7c69bf31872cf5ffd6fb1890598a6eea908b787b54ff204568dac7d8709",
                "243181cb32aa5fc572a868eea53bc72f265b7c5694cd27902d614c9789130303",
                "89d759960b923ca9ff5443ae8ccbb017cb08d6b393d663e94129a9c9db56caac"),
    "de_gsd": ("German-GSD", None,
               "23dec3e3dfe773b1f90f1510a49169a6bd391e940de47606375a43a431fda3cf",
               None, None,
               "18db4fb1cabb0e3cc8f5d9336d7114bdd8bd208f378bad5fb9c74a5a167b4623"),
}


def raw_text(conllu):
    """As tests/reference/raw_text.py: `# text` comments, paragraphs separated by an empty line."""
    paragraphs, current = [], []
    for line in conllu.split("\n"):
        if line.startswith(("# newpar", "# newdoc")):
            if current:
                paragraphs.append(" ".join(current))
                current = []
        elif line.startswith("# text = "):
            current.append(line[len("# text = "):])
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs) + "\n"


def without_header(data):
    lines = data.decode("utf-8").split("\n")
    while lines and lines[0].startswith(HEADER):
        lines.pop(0)
    return "\n".join(lines).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def rustypipe(args, work):
    result = subprocess.run([sys.executable, "-m", "rustypipe", *args], cwd=work, capture_output=True, text=True)
    if result.returncode:
        print(result.stderr[-2000:], file=sys.stderr)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", help="folder for the test sets and outputs")
    parser.add_argument("--models-dir", help="model cache (default: rustypipe's)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--quick", action="store_true", help="Czech CAC only")
    args = parser.parse_args()
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    common = ["--models-dir", os.path.abspath(args.models_dir)] if args.models_dir else []

    info = subprocess.run([sys.executable, "-c", "import rustypipe; print(rustypipe.__version__, "
                           "rustypipe.backend(), rustypipe.__file__)"], cwd=work, capture_output=True, text=True)
    print("rustypipe", info.stdout.strip() or info.stderr.strip()[-500:])
    print("python", sys.version.split()[0], "on", sys.platform, "| device", args.device)

    failures = 0

    def report(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}", flush=True)

    treebanks = ["cs_cac"] if args.quick else list(EXPECTED)
    for treebank in treebanks:
        repo, model, input_sha, conllu_sha, raw_sha, sud_sha = EXPECTED[treebank]
        source = os.path.join(work, f"{treebank}-ud-test.conllu")
        if not os.path.exists(source):
            with urllib.request.urlopen(UD.format(repo=repo, treebank=treebank), timeout=120) as response:
                data = response.read()
            with open(source, "wb") as file:
                file.write(data)
        with open(source, "rb") as file:
            data = file.read()
        if sha256(data) != input_sha:
            report(f"{treebank} test set", False, "unexpected content of the downloaded test set")
            continue
        text = os.path.join(work, f"{treebank}-ud-test.txt")
        with open(text, "w", encoding="utf-8", newline="\n") as file:
            file.write(raw_text(data.decode("utf-8")))

        runs = []
        if model:
            device = ["--device", args.device]
            runs.append((f"{treebank} annotate from CoNLL-U", conllu_sha, f"{treebank}.conllu-in.conllu",
                         ["annotate", source, "-m", model, "--input", "conllu", *device, *common]))
            runs.append((f"{treebank} annotate from raw text", raw_sha, f"{treebank}.text-in.conllu",
                         ["annotate", text, "-m", model, *device, *common]))
        runs.append((f"{treebank} UD -> SUD", sud_sha, f"{treebank}.sud.conllu", ["sud", source, *common]))

        for name, expected, output, command in runs:
            output = os.path.join(work, output)
            if not rustypipe([*command, "-o", output], work):
                report(name, False, "rustypipe failed (its error output is above)")
                continue
            with open(output, "rb") as file:
                produced = file.read()
            body = produced if command[0] == "sud" else without_header(produced)
            if sha256(body) == expected:
                report(name, True)
            elif args.device != "cpu" and command[0] == "annotate":
                print(f"DIFF  {name}: differs from the CPU reference (GPU near-ties are expected; "
                      f"compare with tests/reference/compare_outputs.py)", flush=True)
            else:
                report(name, False, f"output {output} differs from the reference")

    print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
