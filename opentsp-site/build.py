#!/usr/bin/env python3
"""Build the OpenTSP website: the homepage, FPGA case study and browser playground.

  python3 opentsp-site/build.py [--out DIR]

fills DIR (default target/site) with static files that any web server can offer, at any path. The page needs no build step of its
own: the logo, the icon, the FPGA run record and one font come from their places in the repository, and opentsp-web/build.py makes the playground."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHARED = {
    "images/tang138k-placement.svg": "docs/images/tang138k-placement.svg",
    "images/tang138k-head.svg": "opentsp-compiler/tspc/docs/tang/tang138k-head.svg",
    "images/tang138k-lowering.svg": "opentsp-compiler/tspc/docs/tang/tang138k-lowering.svg",
    "images/tang138k-board.svg": "docs/images/tang138k-board.svg",
    "images/tang138k-bsram.svg": "docs/images/tang138k-bsram.svg",
    "images/tang138k-core.svg": "docs/images/tang138k-core.svg",
    "images/tang138k-critical.svg": "docs/images/tang138k-critical.svg",
    "images/tang138k-die.svg": "docs/images/tang138k-die.svg",
    "images/tang138k-package.svg": "docs/images/tang138k-package.svg",
    "images/tang-mega-138k-pro.jpg": "opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg",
    "images/LICENSE.sipeed.txt": "opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt",
    "ai-native/placement.csv": "docs/tang138k-placement.csv",
    "ai-native/run.json": "docs/tang138k-run.json",
    "images/opentsp-logo.svg": "docs/images/opentsp-logo.svg",
    "images/opentsp-icon.svg": "docs/images/opentsp-icon.svg",
    "fonts/geist-mono.woff2": "opentsp-web/site/fonts/geist-mono.woff2",
    "fonts/OFL-geist-mono.txt": "opentsp-web/site/fonts/OFL.txt",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "target/site", help="the directory of the website (default target/site)")
    parser.add_argument("--tinystories-online", type=Path, metavar="DIR", help="include the on-demand TinyStories demo")
    args = parser.parse_args()
    out = args.out
    if out.exists() and any(out.iterdir()) and not (out / "run.json").exists():
        sys.exit(f"build.py: {out} is not empty and holds no earlier build")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(HERE / "site", out)
    for name, source in SHARED.items():
        (out / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / source, out / name)
    command = [sys.executable, str(ROOT / "opentsp-web/build.py"), "--out", str(out / "playground")]
    if args.tinystories_online:
        command.extend(["--tinystories-online", str(args.tinystories_online)])
        index = out / "index.html"
        link = '<a class="button" href="playground/#example=tinystories" title="Try GPT-2 in the editor">TinyStories 3M</a>'
        index.write_text(index.read_text().replace("<!-- TinyStories -->", link))
    if subprocess.run(command).returncode:
        sys.exit("build.py: the playground was not built")
    tang = out / "playground/tang/index.html"
    tang.write_text(tang.read_text().replace(
        'href="https://github.com/neomosapiens/OpenTSP/blob/main/docs/fpga-prototype.md#measured-performance"',
        'href="../../ai-native/#results"').replace('<!-- FPGA -->', '<a href="../../ai-native/">FPGA</a>'))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {size / 1e6:.1f} MB with the playground")


if __name__ == "__main__":
    main()
