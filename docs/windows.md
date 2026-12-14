# rustypipe on Windows

There are two ways to run rustypipe on Windows (route A works both from the command line and
from your own Python code, see A.4):

| | A. Docker Desktop (recommended) | B. Native Windows wheel |
|---|---|---|
| Smart App Control | can stay **on** | must be **off** (the wheel is not code-signed) |
| What you install | Docker Desktop | uv |
| NVIDIA GPU | not used | used with `--device cuda` |
| Output | identical to Linux (the reference platform) | identical when built from source; the prebuilt wheel is not yet verified (see the end) |

All commands below are for **PowerShell** (Start menu -> type `PowerShell` -> Enter).
Lines starting with `#` are comments; you do not type them.

The models (Universal Dependencies 2.17, by UFAL, Charles University) are licensed
CC BY-NC-SA 4.0: **non-commercial use only**, with attribution. On first use of a language
the model is downloaded from the LINDAT repository and converted once; this can take a while
(the models are distributed as one large archive) and needs several GB of free disk space.
Later runs reuse it.

---

## A. Docker Desktop

### 1. Install Docker Desktop (once)

1. Download Docker Desktop for Windows from https://www.docker.com/products/docker-desktop/
   and run the installer (keep the default "Use WSL 2" option). Restart Windows if asked.
2. Start Docker Desktop and wait until it says "Engine running".
3. Check in PowerShell:

   ```powershell
   docker --version
   ```

### 2. Build the rustypipe image (once, and after every update of rustypipe)

Go to the rustypipe folder (the one containing `Dockerfile`) and build. This compiles the
program inside Docker and downloads PyTorch; it takes about 5-15 minutes the first time.

```powershell
cd C:\path\to\rustypipe
docker build -t rustypipe .
```

### 3. Annotate

Go to the folder with your texts. Plain text files must be UTF-8.

```powershell
cd C:\Users\$env:USERNAME\Documents\my-texts
docker run --rm -v rustypipe-models:/models -v "${PWD}:/data" rustypipe annotate input.txt -m czech -o output.conllu
```

What the parts mean:
- `-v rustypipe-models:/models` keeps the downloaded models in a Docker volume named
  `rustypipe-models`, so they are downloaded only once.
- `-v "${PWD}:/data"` makes the current folder visible to the program; file names in the
  command (`input.txt`, `output.conllu`) are relative to this folder. Files must be in it
  (or in its subfolders); `C:\...` paths do not work inside the container.
- `-m czech` is the model; list all models with:

  ```powershell
  docker run --rm rustypipe models
  docker run --rm rustypipe models german
  ```

More examples:

```powershell
# All *.txt files in the folder "texts" -> CoNLL-U files in the folder "out"
docker run --rm -v rustypipe-models:/models -v "${PWD}:/data" rustypipe annotate texts -m czech -o out

# CoNLL-U input (already tokenized), only tag and lemmatize, no parsing
docker run --rm -v rustypipe-models:/models -v "${PWD}:/data" rustypipe annotate input.conllu --input conllu --no-parser -m czech -o output.conllu

# Download a model in advance
docker run --rm -v rustypipe-models:/models rustypipe download czech

# All options
docker run --rm rustypipe annotate --help
```

Always use `-o file` for the output. Redirecting with `>` in Windows PowerShell 5.1 would save
the output as UTF-16, which other tools do not read as CoNLL-U.

### Memory

Docker Desktop gives its Linux machine at most about half of your RAM by default. Each worker
process needs ~1.5-2 GB; rustypipe picks the number of workers from the available memory.
If it runs out of memory anyway (the container stops with "Killed" or exit code 137), use fewer
workers, e.g. `annotate ... --workers 1`.

To keep the models in a normal Windows folder instead of a Docker volume, replace
`-v rustypipe-models:/models` with e.g. `-v "C:\rustypipe-models:/models"` (slower: reading
the models from a Windows folder takes minutes, from the volume seconds).

### 4. From your own Python code (Docker in the background)

With Smart App Control on, you can still write `import rustypipe as rp` in normal Windows
Python. Install the small pure-Python package (no compiled code, no PyTorch; Smart App Control
allows it) into an environment (see B.2 for installing uv). It runs the image from step 2 for
you, so Docker Desktop must be running.

```powershell
# once: the file is on the GitHub release page (Assets), or from
# `python scripts\build_docker_wheel.py` in the rustypipe folder
uv venv --python 3.12 $HOME\rustypipe-env
uv pip install --python $HOME\rustypipe-env C:\path\to\rustypipe-<version>-py3-none-any.whl
```

```python
import rustypipe as rp

print(rp.backend())  # "docker"

# a file -> a file
rp.annotate(r"C:\texts\clanek.txt", model="czech", output=r"C:\annotated\clanek.conllu")
# all *.txt files of a folder -> <name>.conllu in another folder (returns the written paths)
rp.annotate(r"C:\texts", model="german", output=r"C:\annotated")
# a string -> a string
conllu = rp.annotate(text="Děti pily mléko.", model="czech")
```

The arguments and results are the same as with the native library, and so is the output
(it is computed by the image). Each call starts a container and loads the model (about
10-30 s), so annotate whole files or folders rather than one sentence per call. The models are
kept in the Docker volume `rustypipe-models`; `models_dir=r"D:\models"` uses a Windows folder
instead. `rp.Pipeline` (keeping a model loaded between calls) needs the native core and is not
available this way. Settings: `RUSTYPIPE_IMAGE` (image name, default `rustypipe`),
`RUSTYPIPE_BACKEND=docker|native` (force a backend), `RUSTYPIPE_DOCKER` (path of docker.exe).

---

## B. Native Windows wheel (Smart App Control off)

Windows' **Smart App Control** blocks programs that are not signed by a certificate Microsoft
trusts; rustypipe's compiled part (`_core.pyd`) is not signed, so with Smart App Control on,
Python fails to load it. Use route A in that case.

> Warning: on many Windows versions Smart App Control **cannot be switched back on** after it
> was turned off, except by resetting/reinstalling Windows. Decide before you do it.

### 1. Turn off Smart App Control (once)

Settings -> Privacy & security -> Windows Security -> App & browser control ->
Smart App Control settings -> **Off**.

### 2. Install uv (once)

uv installs Python and the packages (https://docs.astral.sh/uv/):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell, then check: `uv --version`.

### 3. Create an environment and install rustypipe (once)

You need the file `rustypipe-<version>-cp311-abi3-win_amd64.whl` from the GitHub release page
(Assets). Adjust the path to where you saved it.

```powershell
uv venv --python 3.12 $HOME\rustypipe-env
$py = "$HOME\rustypipe-env\Scripts\python.exe"
# PyTorch: without an NVIDIA GPU
uv pip install --python $py torch
# or, with an NVIDIA GPU (much larger)
uv pip install --python $py torch --index https://download.pytorch.org/whl/cu132
# rustypipe itself
uv pip install --python $py C:\Users\$env:USERNAME\Downloads\rustypipe-<version>-cp311-abi3-win_amd64.whl
# Check
& $py -c "import rustypipe._core; print('rustypipe works')"
```

To build rustypipe from source instead (Visual Studio Build Tools and Rust needed), see
[development.md](development.md).

### 4. Annotate

In every new PowerShell window, first set `$py` again, then run:

```powershell
$py = "$HOME\rustypipe-env\Scripts\python.exe"
cd C:\Users\$env:USERNAME\Documents\my-texts
& $py -m rustypipe annotate input.txt -m czech -o output.conllu
# on an NVIDIA GPU
& $py -m rustypipe annotate input.txt -m czech -o output.conllu --device cuda
& $py -m rustypipe models czech
& $py -m rustypipe annotate --help
```

Models are stored in `C:\Users\<you>\.cache\rustypipe`. To use another folder, set it
before running: `$env:RUSTYPIPE_HOME = "D:\rustypipe-models"`.

From your own Python scripts, put the work under `if __name__ == "__main__":` (rustypipe
starts worker processes, which on Windows re-import your script).

### Uninstall

Delete the folders `$HOME\rustypipe-env` and `$HOME\.cache\rustypipe`.

---

## Notes for the maintainer

- The release wheels are built natively on Windows (MSVC) from the release tag:
  `uv build --wheel` and `python scripts/build_docker_wheel.py`. The native wheel needs the
  MSVC runtime `vcruntime140.dll`, which Python on Windows ships.
- Alternatively, the wheel is cross-built in WSL, without admin rights or the Windows SDK:
  `wsl -d Ubuntu -- bash scripts/build_windows_wheel.sh` -> `dist\*.whl` (it also runs the
  static checks of `scripts/check_windows_wheel.py`).
- The cross-built wheel has not been run on Windows yet. Before giving it to users, test it
  once on a machine with SAC off, e.g. annotate a UD test set and compare with the Linux output
  (`tests/reference/compare_outputs.py`).
- A native build from source (MSVC) is verified on Windows: the test suite passes, and its
  tokenizer output is identical to the original UDPipe 1 (`ufal.udpipe`) on Windows.
- Possible numeric difference from Linux: the UDPipe 1 tokenizer's GRU uses `tanhf` from the
  Windows C runtime instead of glibc's. If the two differ in the last bit for some input, a
  tokenizer decision with practically tied scores could differ from Linux/LINDAT (the original
  UDPipe 1 Windows build has the same property). The Docker route does not have this issue.
- Build the Docker image: `docker build -t rustypipe .` (Dockerfile in the repository root).
