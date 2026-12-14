"""Static checks of the cross-built Windows wheel (it cannot be run on the build machine).

Usage: python3 scripts/check_windows_wheel.py dist/rustypipe-*-win_amd64.whl

Checks: wheel tag and metadata (abi3, Python >= 3.11, runtime dependencies: torch, plus
tokenizers until the Rust core does subword tokenization),
the file list (rustypipe/_core.pyd present, no Linux .so), and the PE image of _core.pyd:
x86-64 DLL, exports PyInit__core, imports only DLLs present on every Windows 10/11 system plus
python3.dll (stable ABI; never python3XY.dll), i.e. no MinGW runtime DLLs (libgcc, libwinpthread,
libstdc++) that would be missing on the user's machine. Exits non-zero on any failure.
Standard library only.
"""

import re
import struct
import sys
import zipfile

# DLLs that every supported Windows ships (case-insensitive), plus python3.dll.
SYSTEM_DLLS = {
    "kernel32.dll", "ntdll.dll", "advapi32.dll", "bcrypt.dll", "bcryptprimitives.dll",
    "ws2_32.dll", "userenv.dll", "msvcrt.dll", "ucrtbase.dll", "user32.dll", "shell32.dll",
    "ole32.dll", "oleaut32.dll", "secur32.dll", "crypt32.dll", "synchronization.dll",
    "api-ms-win-core-synch-l1-2-0.dll",
}
ALLOWED_RUNTIME = {"torch", "tokenizers"}
ALLOWED_PREFIXES = ("api-ms-win-crt-", "api-ms-win-core-")


def pe_info(data: bytes):
    """Returns (machine, characteristics, imported DLLs -> [names], exported names)."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("not a PE image")
    machine, nsections, _, _, _, opt_size, characteristics = struct.unpack_from("<HHIIIHH", data, pe + 4)
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic != 0x20B:
        raise ValueError("not PE32+")
    ndirs = struct.unpack_from("<I", data, opt + 108)[0]
    dirs = [struct.unpack_from("<II", data, opt + 112 + 8 * i) for i in range(ndirs)]
    sections = []
    for i in range(nsections):
        off = opt + opt_size + 40 * i
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva(r):
        for vaddr, size, rptr in sections:
            if vaddr <= r < vaddr + size:
                return r - vaddr + rptr
        raise ValueError(f"RVA {r:#x} outside sections")

    def cstr(r):
        o = rva(r)
        return data[o:data.index(b"\0", o)].decode("ascii")

    exports = []
    exp_rva, exp_size = dirs[0]
    if exp_size:
        o = rva(exp_rva)
        nnames, _, names_rva = struct.unpack_from("<III", data, o + 24)  # names, functions table, names table
        for i in range(nnames):
            exports.append(cstr(struct.unpack_from("<I", data, rva(names_rva) + 4 * i)[0]))

    imports = {}
    imp_rva, imp_size = dirs[1]
    o = rva(imp_rva)
    while True:
        ilt, _, _, name_rva, iat = struct.unpack_from("<IIIII", data, o)
        if name_rva == 0:
            break
        names = []
        t = rva(ilt or iat)
        while True:
            entry = struct.unpack_from("<Q", data, t)[0]
            if entry == 0:
                break
            names.append(f"#{entry & 0xFFFF}" if entry >> 63 else cstr((entry & 0x7FFFFFFF) + 2))
            t += 8
        imports[cstr(name_rva)] = names
        o += 20
    return machine, characteristics, imports, exports


def main(path: str) -> int:
    failures = []

    def check(ok, message):
        print(("ok    " if ok else "FAIL  ") + message)
        if not ok:
            failures.append(message)

    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        print(f"{path}: {len(names)} files")
        for info in wheel.infolist():
            print(f"      {info.file_size:>10}  {info.filename}")
        check("rustypipe/_core.pyd" in names, "rustypipe/_core.pyd present")
        check(not any(n.endswith(".so") for n in names), "no Linux .so files")
        check(not any("__pycache__" in n or n.endswith(".pyc") for n in names), "no bytecode caches")
        dist_info = next(n.split("/")[0] for n in names if n.endswith(".dist-info/METADATA"))
        metadata = wheel.read(f"{dist_info}/METADATA").decode()
        wheel_file = wheel.read(f"{dist_info}/WHEEL").decode()
        pyd = wheel.read("rustypipe/_core.pyd") if "rustypipe/_core.pyd" in names else None

    check("Tag: cp311-abi3-win_amd64" in wheel_file, "WHEEL tag cp311-abi3-win_amd64")
    check("Requires-Python: >=3.11" in metadata, "Requires-Python >=3.11")
    requires = re.findall(r"^Requires-Dist: (.*)$", metadata, re.M)
    runtime = [r for r in requires if "extra ==" not in r]
    print(f"      Requires-Dist (runtime): {runtime}")
    # tokenizers: temporary (see pyproject.toml); remove from ALLOWED_RUNTIME once the Rust core has it.
    names = {re.split(r"[ <>=!~;\[]", r, maxsplit=1)[0].lower() for r in runtime}
    check("torch" in names and names <= ALLOWED_RUNTIME, f"runtime dependencies only {sorted(ALLOWED_RUNTIME)}")

    if pyd is not None:
        machine, characteristics, imports, exports = pe_info(pyd)
        check(machine == 0x8664, "PE machine x86-64")
        check(bool(characteristics & 0x2000), "PE image is a DLL")
        check("PyInit__core" in exports, f"exports PyInit__core ({len(exports)} exports in all)")
        for dll, symbols in sorted(imports.items()):
            shown = ", ".join(symbols) if dll.lower() not in ("kernel32.dll", "python3.dll") else f"{len(symbols)} symbols"
            print(f"      imports {dll}: {shown}")
        dlls = {d.lower() for d in imports}
        python_dlls = {d for d in dlls if d.startswith("python")}
        check(python_dlls == {"python3.dll"}, f"links the stable ABI python3.dll only ({sorted(python_dlls)})")
        foreign = sorted(d for d in dlls - python_dlls
                         if d not in SYSTEM_DLLS and not d.startswith(ALLOWED_PREFIXES))
        check(not foreign, f"no non-system DLL dependencies ({foreign})")
        py_symbols = next(s for d, s in imports.items() if d.lower() == "python3.dll")
        private = [s for s in py_symbols if s.startswith("_Py") and s not in ("_Py_Dealloc", "_Py_IncRef", "_Py_DecRef", "_Py_NoneStruct", "_Py_NotImplementedStruct", "_Py_TrueStruct", "_Py_FalseStruct", "_Py_EllipsisObject")]
        check(not private, f"no private CPython symbols ({private})")

    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    # With several matching wheels (old versions in dist/), check the last one given.
    sys.exit(main(sys.argv[-1]))
