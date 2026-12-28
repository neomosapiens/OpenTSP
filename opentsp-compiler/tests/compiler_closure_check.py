"""Compare an actual sdist with native sources independent of its manifest."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tspc._release import verify_sdist


def build_sdist(work):
    project = work / "backend"
    project.mkdir()
    for name in ("LICENSE-APACHE-2.0", "README.md", "pyproject.toml", "MANIFEST.in"):
        shutil.copyfile(ROOT / name, project / name)
    for name in ("compiler", "tools", "tests", "tspc", "opentsp_models", "opentsp_adapters"):
        shutil.copytree(ROOT / name, project / name,
                        ignore=shutil.ignore_patterns("__pycache__", "build", "*.egg-info", ".git"))
    subprocess.run([sys.executable, "-c",
                    "import setuptools.build_meta; setuptools.build_meta.build_sdist('../dist')"],
                   cwd=project, check=True, stdout=subprocess.DEVNULL)
    archive, = (work / "dist").glob("*.tar.gz")
    return archive


def main(args):
    expected = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                for section in ("include", "lib", "tools", "test")
                for p in (ROOT / "compiler" / section).rglob("*")
                if p.suffix in (".cpp", ".td", ".h", ".mlir") or p.name == "CMakeLists.txt"}
    for name in ("tools/torch_declarations.py", "tspc/ops.py", "tspc/source.py"):
        expected[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        archive = build_sdist(work)
        checked = verify_sdist(archive)
        with tarfile.open(archive) as stream:
            files = {m.name.split("/", 1)[1]: stream.extractfile(m).read()
                     for m in stream.getmembers() if m.isfile()}
        observed = {name: sha256(files[name]).hexdigest() for name in expected if name in files}
        missing = sorted(expected.keys() - observed.keys())
        changed = sorted(k for k, v in observed.items() if v != expected[k])
        controls = []
        for deleted in ("compiler/lib/Source/Functions.h", "compiler/lib/Source/ExportFields.h",
                        "compiler/lib/Source/Export.h", "compiler/lib/Source/Storage.h",
                        "compiler/include/tspc/Source/SourceOps.h", "compiler/include/tspc/Tile/TileDialect.td",
                        "tools/torch_declarations.py", "tspc/ops.py"):
            mutant = work / "missing.tar"
            with tarfile.open(mutant, "w") as out:
                for path, data in files.items():
                    if path == deleted:
                        continue
                    info = tarfile.TarInfo("source/" + path)
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
            try:
                verify_sdist(mutant)
            except ValueError as exc:
                if deleted not in str(exc):
                    raise
                controls.append({"removed": deleted, "diagnosed": True})
            else:
                controls.append({"removed": deleted, "diagnosed": False})
        report = {"expected": len(expected), "matched": len(observed) - len(changed),
                  "missing": missing, "changed": changed, "controls": controls,
                  "archive": checked["archive_sha256"]}
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        escaped = [r["removed"] for r in controls if not r["diagnosed"]]
        if missing or changed or escaped:
            raise AssertionError(f"missing {missing}, changed {changed}, undetected omissions {escaped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver")
    parser.add_argument("--opt")
    parser.add_argument("--report", type=Path, required=True)
    main(parser.parse_args())
