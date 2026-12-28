#!/usr/bin/env python3
"""Build the browser playground: a directory of static files that any web server can offer.

  python3 opentsp-web/build.py [--out DIR] [--single FILE] [--tinystories DIR]

compiles the simulator to WebAssembly (cargo, target wasm32-unknown-unknown) and puts it into DIR (default target/web) with the page,
the examples and the reference texts. `--single FILE` also writes everything into one HTML file.
`--tinystories DIR` adds the whole-model example that `tinystories.py` left in DIR.

The page has no other build step: no package manager, bundler or generated bindings."""
import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tang8m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGET = "wasm32-unknown-unknown"
MODULE = "tsp_iss_web.wasm"
IMAGES = ROOT / "docs/images"  # the logo and the icon, for a light and a dark page
# The machine's registers are arrays of vectors that are built on the stack: the linker's default of 1 MiB is too small.
FLAGS = "-C target-feature=+simd128 -C link-arg=-zstack-size=8388608"
LINTS = {
    "OTS-W-IQ-001": "the instruction queue ran dry: the parcel was not there in the cycle it would have dispatched in",
    "OTS-W-IQ-002": "a spare-bit report was evicted from the full RAS log",
}


def module():
    """Compile the simulator; the path of the module."""
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    env = {**os.environ, "RUSTFLAGS": FLAGS}
    command = ["cargo", "build", "--release", "--target", TARGET, "-p", "tsp-iss-web", "--lib"]
    if subprocess.run(command, cwd=ROOT, env=env).returncode:
        sys.exit(f"build.py: the simulator did not compile. When the target is missing: rustup target add {TARGET}")
    return target / TARGET / "release" / MODULE


def reference():
    """The texts of the diagnostics and the instructions, from the generated tables of the specification."""
    spec = ROOT / "opentsp-arch-spec"
    encoding = json.loads((spec / "isa-db/generated/encoding.json").read_text())
    # isa.md: | long name (`Name`) | `template` | queues | unit | operation |
    rows = {}
    for line in (spec / "docs/isa.md").read_text().splitlines():
        m = re.match(r"\| (.+?) \(`(\w+)`\) \| `(.+?)` \| .+? \| .+? \| (.+) \|$", line)
        if m:
            rows[m[2]] = (m[1], m[4])
    missing = [i["name"] for i in encoding["instructions"] if i["name"] not in rows]
    if missing:
        sys.exit(f"build.py: isa.md has no row for {', '.join(missing)}")
    instructions = [
        {
            "name": i["name"],
            "title": rows[i["name"]][0],
            "about": rows[i["name"]][1].replace("`", ""),
            "mnemonic": i["mnemonic"],
            "assembly": i["assembly"],
            "units": i["units"],
            "timing": i["timing"],
            # its operands on streams, and how many neighbouring ones each takes
            "streams": {v["name"]: str(v["streams"]) for v in i["variables"] if "streams" in v},
        }
        for i in encoding["instructions"]
    ]
    return {"diagnostics": encoding["diagnostics"], "lints": LINTS, "instructions": instructions}


STORY = {
    "id": "tinystories",
    "group": "Whole model",
    "title": "TinyStories 3M · GPT-2",
    "source": "tinystories.ots",
    "data": "tinystories.txt",
    "weights": "tinystories.safetensors.gz",
    "story": "tinystories.json.gz",
}


def examples(out, stories, online):
    """Copy the examples; a program case of tests/programs is copied as it is, and the page converts it."""
    listed = json.loads((HERE / "examples/index.json").read_text())
    for x in listed:
        if "case" in x:
            name = x["case"]
            flat = name.replace("/", ".")
            for end in (".ots", ".case.json"):
                shutil.copyfile(ROOT / "tests/programs" / (name + end), out / (flat + end))
            x["source"], x["case"] = flat + ".ots", flat + ".case.json"
        else:
            for key in ("source", "data"):
                shutil.copyfile(HERE / "examples" / x[key], out / x[key])
    first = 1 + max(k for k, x in enumerate(listed) if x["group"] == "Start here")
    lessons = HERE / "examples/lessons"
    for k, x in enumerate(json.loads((lessons / "index.json").read_text()), 1):
        name = f"lesson-{x.pop('name')}"
        entry = {"id": name, "group": "Guided lessons", "title": f"{k}. {x['title']}", "lesson": x}
        for key, end in (("source", ".ots"), ("data", ".txt"), ("solution", ".solution.ots"), ("check", ".check.txt")):
            entry[key] = name + end
            shutil.copyfile(lessons / (name.removeprefix("lesson-") + end), out / entry[key])
        listed.insert(first + k - 1, entry)
    if stories:
        for key in ("source", "data", "weights", "story"):
            shutil.copyfile(stories / STORY[key], out / STORY[key])
        listed.append(STORY)
    if online:
        demo = {k: STORY[k] for k in ("id", "group", "title", "source", "data")}
        demo["story"] = "tinystories.layout.gz"
        for key in ("source", "data", "story"):
            shutil.copyfile(online / demo[key], out / demo[key])
        listed.insert(first, demo)
    (out / "index.json").write_text(json.dumps(listed, ensure_ascii=False))


def site(out, stories=None, online=None):
    """Fill `out` with the site."""
    wasm = module()
    if out.exists() and any(out.iterdir()) and not (out / MODULE).exists():
        sys.exit(f"build.py: {out} is not empty and holds no earlier build")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(HERE / "site", out)
    tang8m.publish(out / "tang")
    if stories or online:
        page = out / "tang/index.html"
        page.write_text(page.read_text().replace("<!-- GPT2 -->", '<a href="../#example=tinystories">3M</a>'))
    (out / "examples").mkdir()
    for picture in IMAGES.glob("*.svg"):
        shutil.copyfile(picture, out / "images" / picture.name)
    shutil.copyfile(wasm, out / MODULE)
    (out / "reference.json").write_text(json.dumps(reference(), ensure_ascii=False))
    examples(out / "examples", stories, online)


def single(out, page):
    """The built site as one HTML file: the modules joined in dependency order, every other file as base64."""
    order = ["util", "values", "share", "tokens", "story", "checkpoint", "lessons", "sim", "editor", "recording", "explain", "stages", "chip", "weave", "theater", "panels", "usage", "memory", "compare", "timeline", "app"]
    names = {p.stem for p in (out / "js").glob("*.js")} - {"worker"}
    if names != set(order):
        sys.exit(f"build.py: the module order does not list {names ^ set(order)}")
    scripts = []
    for name in order:
        text = (out / "js" / f"{name}.js").read_text()
        text = re.sub(r"^import .*?;\n", "", text, flags=re.M)
        exported = ", ".join(re.findall(r"^export (?:async )?(?:const|function|class) ([\w$]+)", text, flags=re.M))
        text = re.sub(r"^export ", "", text, flags=re.M)
        # a module keeps its own names to itself, here as in a file of its own
        scripts.append(f"const {{ {exported} }} = (() => {{\n{text}return {{ {exported} }};\n}})();\n" if exported else text)
    files = {str(p.relative_to(out)): p for p in sorted(out.rglob("*")) if p.is_file() and p.parts[-2] not in ("js", "fonts", "images", "tang")}
    data = {n: base64.b64encode(p.read_bytes()).decode() for n, p in files.items() if n not in ("index.html", "style.css")}
    worker = json.dumps((out / "js/worker.js").read_text())
    loader = f"""globalThis.OPENTSP_FILES = (() => {{
  const data = {json.dumps(data)};
  const worker = {worker};
  return {{
    bytes: async path => Uint8Array.from(atob(data[path]), c => c.charCodeAt(0)),
    worker: () => URL.createObjectURL(new Blob([worker], {{ type: 'text/javascript' }})),
  }};
}})();
"""
    script = (loader + "\n".join(scripts)).replace("</script", "<\\/script").replace("import.meta.url", "location.href")
    html = (out / "index.html").read_text()
    font = lambda m: f"url(data:font/woff2;base64,{base64.b64encode((out / m[1]).read_bytes()).decode()})"
    style = re.sub(r"url\((fonts/[\w.-]+)\)", font, (out / "style.css").read_text())
    render = lambda m: f"'data:image/webp;base64,{base64.b64encode((out / m[1]).read_bytes()).decode()}'"
    script = re.sub(r"'(images/[\w.-]+\.webp)'", render, script)
    picture = lambda m: f'{m[1]}="data:image/svg+xml;base64,{base64.b64encode((out / m[2]).read_bytes()).decode()}"'
    html = re.sub(r'\b(href|src|srcset)="(images/[\w.-]+)"', picture, html)
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{style}</style>")
    html = html.replace('<script type="module" src="js/app.js"></script>', "<script type=\"module\">\n" + script + "</script>")
    page.write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "target/web", help="the directory of the site (default target/web)")
    parser.add_argument("--single", type=Path, metavar="FILE", help="also write the site as one HTML file")
    story = parser.add_mutually_exclusive_group()
    story.add_argument("--tinystories", type=Path, metavar="DIR", help="add the whole-model example made by tinystories.py")
    story.add_argument("--tinystories-online", type=Path, metavar="DIR", help="take the layout from tinystories_online.py and load weights on demand")
    args = parser.parse_args()
    if args.tinystories and not (args.tinystories / STORY["source"]).exists():
        sys.exit(f"build.py: {args.tinystories} holds no example: make it with opentsp-web/tinystories.py")
    if args.tinystories_online and args.single:
        parser.error("use --tinystories for a self-contained single file")
    site(args.out, args.tinystories, args.tinystories_online)
    if args.single:
        single(args.out, args.single)
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    print(f"{args.out}: {size / 1e6:.1f} MB, of which {(args.out / MODULE).stat().st_size / 1e6:.1f} MB simulator")


if __name__ == "__main__":
    main()
