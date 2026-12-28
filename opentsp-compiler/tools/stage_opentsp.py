#!/usr/bin/env python3
"""Stage a source distribution into a new OpenTSP snapshot and emit an integration patch.

The upstream checkout is read-only. Nothing is pushed or applied to that checkout.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile

GENERATED_METADATA_FILES = frozenset({
    "PKG-INFO",
    "setup.cfg",
})


def _is_generated_metadata(relative: Path) -> bool:
    parts = relative.parts
    if not parts:
        return False
    if parts[0] in GENERATED_METADATA_FILES and len(parts) == 1:
        return True
    if parts[0].endswith(".egg-info"):
        return True
    return False


def extract(archive, destination, *, strip_root=False, exclude_generated_metadata=False):
    """Accept ordinary source files and directories only, validating before any write."""
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        names = []
        roots = set()
        for member in members:
            path = Path(member.name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or ".git" in path.parts
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError("source archive contains an unsafe member")
            if not path.parts:
                raise ValueError("empty archive member")
            roots.add(path.parts[0])
            relative = Path(*path.parts[1:]) if strip_root else path
            if member.isfile() and relative == Path("."):
                raise ValueError("archive root must be a directory")
            if exclude_generated_metadata and _is_generated_metadata(relative):
                continue
            names.append((member, relative))
        if not members or (strip_root and len(roots) != 1):
            raise ValueError("source archive requires one root directory")
        file_paths = [str(path) for member, path in names if member.isfile()]
        if len(set(file_paths)) != len(file_paths):
            raise ValueError("duplicate archive file")
        for member, relative in names:
            target = destination / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source:
                    target.write_bytes(source.read())
                target.chmod(0o755 if member.mode & 0o111 else 0o644)


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)


def stage(sdist, upstream, output):
    sdist, upstream, output = sdist.resolve(), upstream.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(upstream):
        raise ValueError("output must be new and outside the upstream checkout")
    commit = run(["git", "-C", str(upstream), "rev-parse", "HEAD"]).stdout.strip()
    output.mkdir()
    tree = output / "source"
    tree.mkdir()
    archive = output / "upstream.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git", "-C", str(upstream), "archive", commit], stdout=stream, check=True)
    extract(archive, tree)
    run(["git", "init", "-q", str(tree)])
    run(["git", "-C", str(tree), "add", "."])
    component = tree / "opentsp-compiler"
    if component.exists():
        raise ValueError("upstream snapshot already has opentsp-compiler")
    component.mkdir()
    extract(sdist, component, strip_root=True, exclude_generated_metadata=True)
    patch = component / "tspc/docs/opentsp-project-integration.patch"
    run(["git", "-C", str(tree), "apply", "--check", str(patch)])
    run(["git", "-C", str(tree), "apply", str(patch)])
    extension_report = output / "sdk-extensions.json"
    run([
        sys.executable,
        str(component / "tools/sdk_extensions.py"),
        "--tree",
        str(tree),
        "--docs",
        str(component / "tspc/docs"),
        "--out",
        str(extension_report),
    ])
    extensions = json.loads(extension_report.read_text())
    run(["git", "-C", str(tree), "add", "-N", "."])
    delta = run(["git", "-C", str(tree), "diff", "--binary"]).stdout
    (output / "integration.patch").write_text(delta)
    report = {
        "upstream_commit": commit,
        "sdist_sha256": sha256(sdist.read_bytes()).hexdigest(),
        "patch_sha256": sha256(delta.encode()).hexdigest(),
        "source": str(tree),
        "qualified": False,
        "sdk_extensions": extensions,
    }
    (output / "integration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.sdist, args.upstream, args.output), indent=2))


if __name__ == "__main__":
    main()
