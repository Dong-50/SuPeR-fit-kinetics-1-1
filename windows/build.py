"""Build the single-file Windows x64 application."""

import argparse
import base64
from hashlib import sha256
from importlib.metadata import distribution
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile


WIN = Path(__file__).resolve().parent
ROOT = WIN.parent
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))["project"]["version"]
EXE = "SuPeR Fit.exe"
RUNTIME_HASH = "9b3ba42f57076c95730f0e38b19172156a875b5b8dd6cfce283cb079086634ae"
MODULES = (
    "__init__ __main__ adaptive app constants controller excel_reader kd_starts "
    "kernel manual pptx_reader quality report report_i18n search selection"
).split()
DLLS = (
    "_asyncio _bz2 _ctypes _decimal _elementtree _lzma _multiprocessing _overlapped "
    "_queue _socket _uuid _zoneinfo pyexpat select unicodedata winsound"
).split()


def stdlib(folder):
    skip = {
        "site-packages", "__pycache__", "test", "tests", "idlelib", "tkinter",
        "turtledemo", "lib2to3", "ensurepip", "distutils", "venv",
    }
    files = {}
    for root, folders, names in os.walk(folder):
        folders[:] = sorted(set(folders) - skip, key=str.upper)
        for name in sorted(names, key=str.upper):
            if name.endswith(".py") and not name.startswith("test_"):
                path = Path(root) / name
                files[path.relative_to(folder).as_posix()] = path
    return files


def add_wheel(files, name, version):
    dist = distribution(name)
    if dist.version != version:
        raise RuntimeError(f"Expected {name}=={version}, found {dist.version}")
    if name == "scikit-learn":
        files["msvcp140.dll"] = dist.locate_file("sklearn/.libs/msvcp140.dll").read_bytes()
        return
    excluded = {"tests", "test", "examples", "_examples", "benchmarks", "__pycache__"}
    for path in dist.files:
        if path.parts[0] not in {name, name + ".libs", f"{name}-{version}.dist-info"}:
            continue
        if path.name.lower().startswith(("license", "licence", "copying", "authors", "notice")):
            files["licenses/" + name + "--" + "-".join(path.parts[1:])] = path.locate().read_bytes()
            continue
        if path.suffix not in {".py", ".pyd", ".dll"} or excluded.intersection(path.parts):
            continue
        # NumPy imports these two support modules at startup.
        if "test" in str(path).lower() and not path.name.startswith(("_multiarray_tests.", "_pytesttester.")):
            continue
        if path.name.startswith(("tbbpool.", "omppool.")):
            continue
        if name == "numpy" and path.parts[1] in {"f2py", "distutils", "_pyinstaller"}:
            continue
        if name == "numba" and path.parts[1] in {"cuda", "pycc", "npufunc"}:
            continue
        files["packages/" + path.as_posix()] = path.locate().read_bytes()


def runtime():
    base = Path(sys.base_prefix)
    files = {}
    for name in ("python.exe", "python312.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        files[name] = (base / name).read_bytes()
    for name in [f"{stem}.pyd" for stem in DLLS] + ["libffi-8.dll", "zlib1.dll"]:
        files[name] = (base / "DLLs" / name).read_bytes()
    files["python312._pth"] = b".\r\npython312.zip\r\npackages\r\n"
    files["licenses/Python.txt"] = (base / "LICENSE.txt").read_bytes()
    files["licenses/Microsoft-runtime.txt"] = (
        "Microsoft Visual C++ runtime components. Copyright Microsoft Corporation.\r\n"
        "vcruntime140.dll and vcruntime140_1.dll distributed with CPython 3.12.1.\r\n"
        "msvcp140.dll 14.32.31326.0 from the scikit-learn 1.4.0 Windows x64 wheel.\r\n"
        "The Microsoft binaries are subject to their own license terms.\r\n"
    ).encode()
    versions = ["CPython 3.12.1 Windows x64"]
    for spec in (WIN / "requirements-build.txt").read_text("ascii").splitlines():
        name, version = spec.split("==")
        add_wheel(files, name, version)
        if name != "scikit-learn":
            versions.append(f"{name} {version}")
    files["licenses/VERSIONS.txt"] = ("\r\n".join(versions) + "\r\n").encode()

    # Check uncompressed files so timestamps do not affect the dependency lock.
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as lib:
        for name, path in stdlib(base / "Lib").items():
            data = path.read_bytes()
            hashes["python312.zip/" + name] = sha256(data).hexdigest()
            info = zipfile.ZipInfo.from_file(path, name)
            lib.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)
    manifest = "".join(f"{k}\0{hashes[k]}\n" for k in sorted(hashes))
    if sha256(manifest.encode()).hexdigest() != RUNTIME_HASH:
        raise RuntimeError("Runtime mismatch. Use stock CPython 3.12.1 x64 and the pinned Windows wheels.")
    files["python312.zip"] = buffer.getvalue()
    return files


def bundle(work):
    files = runtime()
    files["runner.py"] = (WIN / "runner.py").read_bytes()
    for name in [f"{m}.py" for m in MODULES] + ["LICENSE_AMD.txt"]:
        files["spr1/" + name] = (ROOT / "spr1" / name).read_bytes()
    archive = work / "runtime.zip"
    checks = []
    with zipfile.ZipFile(archive, "x") as z:
        for name in sorted(files, key=lambda s: PurePosixPath(s.lower()).parts):
            info = zipfile.ZipInfo("app/" + name, (2026, 12, 19, 12, 0, 0))
            z.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)
            checks.append('"' + base64.b64encode(sha256(files[name]).digest()).decode() + '"')
    key = "V" + VERSION + "-" + sha256(archive.read_bytes()).hexdigest()[:16]
    source = (
        "using System.Reflection;\n"
        f'[assembly: AssemblyVersion("{VERSION}.0.0")]\n'
        f'[assembly: AssemblyFileVersion("{VERSION}.0.0")]\n'
        f'[assembly: AssemblyInformationalVersion("V{VERSION}")]\n'
        '[assembly: AssemblyProduct("SuPeR fit kinetics 1:1")]\n'
        f'[assembly: AssemblyTitle("SuPeR fit kinetics 1:1 V{VERSION}")]\n'
        "internal static class Contents {\n"
        f'    internal const string Id="{key}";\n'
        "    internal static readonly string[] Files = {\n        "
        + ",\n        ".join(checks) + "\n    };\n}\n"
    )
    (work / "Contents.cs").write_text(source, encoding="ascii")


def build(output):
    if sys.platform != "win32" or sys.version_info[:3] != (3, 12, 1) or sys.maxsize < 2**32:
        raise RuntimeError("Use CPython 3.12.1 x64 on Windows")
    fx = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319"
    refs = [fx / "WPF" / (name + ".dll") for name in ("WindowsBase", "PresentationCore", "PresentationFramework")]
    output.mkdir(parents=True, exist_ok=True)
    dest = output / EXE
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        work = Path(folder)
        bundle(work)
        for name in ("Start.cs", "Manual.cs", "Theme.cs", "Bundle.cs", "Manual.xaml", "Window.xaml", "SuPeRFit.ico"):
            shutil.copyfile(WIN / name, work / name)
        subprocess.run([
            fx / "csc.exe", "/nologo", "/platform:x64", "/target:winexe", "/optimize+", "/debug-",
            "/win32icon:SuPeRFit.ico", "/resource:SuPeRFit.ico,Logo.ico",
            "/resource:Window.xaml,Window.xaml", "/resource:Manual.xaml,Manual.xaml", "/resource:runtime.zip,runtime.zip",
            "/r:System.IO.Compression.dll", "/r:System.Xaml.dll", "/r:System.Web.Extensions.dll",
            *["/r:" + str(path) for path in refs], "/out:" + EXE, "Start.cs", "Manual.cs", "Theme.cs", "Bundle.cs", "Contents.cs",
        ], cwd=work, check=True)
        (work / EXE).rename(dest)
    print(dest)
    print("SHA256", sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    build(parser.parse_args().out.resolve())
