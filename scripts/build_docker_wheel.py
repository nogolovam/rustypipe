"""Build the pure-Python wheel `rustypipe-<version>-py3-none-any.whl` (Docker backend only).

For Windows with Smart App Control: the wheel contains no native code and depends on nothing, so
it installs and imports anywhere; `rustypipe.annotate` then runs the `rustypipe` Docker image
(see python/rustypipe/docker.py). Standard library only:

    python scripts/build_docker_wheel.py [--out dist]
"""

import argparse
import base64
import hashlib
import io
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "python", "rustypipe")
TAG = "py3-none-any"


def project_metadata():
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as file:
        text = file.read()
    version = re.search(r'^version = "([^"]+)"', text, re.M).group(1)
    requires = re.search(r'^requires-python = "([^"]+)"', text, re.M).group(1)
    return version, requires


def package_files():
    for folder, dirs, files in os.walk(PACKAGE):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            # Native extensions (the Rust core) and caches stay out: this wheel is pure Python.
            if name.startswith("_core") or name.endswith((".pyc", ".so", ".pyd", ".dll")):
                continue
            path = os.path.join(folder, name)
            yield path, "rustypipe/" + os.path.relpath(path, PACKAGE).replace(os.sep, "/")


def record_line(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def build(out_dir):
    version, requires = project_metadata()
    dist_info = f"rustypipe-{version}.dist-info"
    # No native code, hence no third-party crates: the project licence is the only one to ship.
    metadata = (f"Metadata-Version: 2.4\nName: rustypipe\nVersion: {version}\n"
                f"Summary: UDPipe 2 annotation; this build runs the rustypipe Docker image (no native code)\n"
                f"License-Expression: MPL-2.0\nLicense-File: LICENSE\nRequires-Python: {requires}\n")
    wheel = f"Wheel-Version: 1.0\nGenerator: rustypipe build_docker_wheel.py\nRoot-Is-Purelib: true\nTag: {TAG}\n"
    entry_points = "[console_scripts]\nrustypipe = rustypipe.__main__:main\n"

    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, f"rustypipe-{version}-{TAG}.whl")
    records = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        def add(name, data):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # reproducible
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
            records.append(record_line(name, data))

        for path, name in package_files():
            with open(path, "rb") as file:
                add(name, file.read())
        with open(os.path.join(ROOT, "LICENSE"), "rb") as file:
            add(f"{dist_info}/licenses/LICENSE", file.read())
        add(f"{dist_info}/METADATA", metadata.encode())
        add(f"{dist_info}/WHEEL", wheel.encode())
        add(f"{dist_info}/entry_points.txt", entry_points.encode())
        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        archive.writestr(zipfile.ZipInfo(record_name, date_time=(2026, 1, 1, 0, 0, 0)),
                         ("\n".join(records) + "\n").encode())
    with open(target, "wb") as file:
        file.write(buffer.getvalue())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "dist"), help="output folder (default: dist)")
    target = build(parser.parse_args().out)
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
