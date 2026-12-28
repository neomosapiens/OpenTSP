#!/usr/bin/env bash
# Build an exclusive flat symlink overlay of an OpenTSP spec tree.
# Profiles outside ref/mini are loaded from $OTS_SPEC_DIR/config/<name>.json,
# so JSON profiles from config/ and config/test/ are linked flat into OUT_DIR.
# Existing destinations are rejected to avoid deleting caller data.
#
# Usage
#   spec_overlay.sh SPEC_DIR OUT_DIR
#   export OTS_SPEC_DIR=OUT_DIR
set -euo pipefail

usage() {
  echo "usage: $0 SPEC_DIR OUT_DIR" >&2
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if [ "$#" -ne 2 ]; then
  usage
  exit 2
fi

spec_in=$1
out_in=$2

if [ -z "$spec_in" ] || [ -z "$out_in" ]; then
  echo "error: SPEC_DIR and OUT_DIR must be non-empty" >&2
  exit 2
fi

if [ ! -d "$spec_in" ]; then
  echo "error: SPEC_DIR does not exist or is not a directory: $spec_in" >&2
  exit 2
fi

spec=$(cd "$spec_in" && pwd -P)

if [ ! -d "$spec/config" ]; then
  echo "error: missing config directory under SPEC_DIR: $spec/config" >&2
  exit 2
fi

if [ -e "$out_in" ] || [ -L "$out_in" ]; then
  echo "error: refusing to overwrite existing OUT_DIR: $out_in" >&2
  exit 2
fi

out_parent=$(dirname "$out_in")
if [ ! -d "$out_parent" ]; then
  echo "error: parent directory of OUT_DIR does not exist: $out_parent" >&2
  exit 2
fi

out_parent_abs=$(cd "$out_parent" && pwd -P)
out_base=$(basename "$out_in")
if [ -z "$out_base" ] || [ "$out_base" = "." ] || [ "$out_base" = ".." ] || [ "$out_base" = "/" ]; then
  echo "error: invalid OUT_DIR basename: $out_in" >&2
  exit 2
fi
out="$out_parent_abs/$out_base"

if [ -e "$out" ] || [ -L "$out" ]; then
  echo "error: refusing to overwrite existing OUT_DIR: $out" >&2
  exit 2
fi

case "$out/" in
  "$spec/"*)
    echo "error: OUT_DIR must not reside inside SPEC_DIR: $out" >&2
    exit 2
    ;;
esac

mkdir "$out"
mkdir "$out/config"

shopt -s nullglob
for entry in "$spec"/*; do
  base=$(basename "$entry")
  if [ "$base" != "config" ]; then
    ln -s "$entry" "$out/$base"
  fi
done

linked=0
for json in "$spec"/config/*.json "$spec"/config/test/*.json; do
  base=$(basename "$json")
  if [ -e "$out/config/$base" ] || [ -L "$out/config/$base" ]; then
    echo "error: duplicate flattened profile filename in config/: $base" >&2
    exit 1
  fi
  ln -s "$json" "$out/config/$base"
  linked=$((linked + 1))
done

if [ "$linked" -eq 0 ]; then
  echo "error: no JSON profiles found under $spec/config" >&2
  exit 1
fi

echo "$out"
