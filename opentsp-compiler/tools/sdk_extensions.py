"""Apply and record the compiler's SDK extension closure in an owned snapshot."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tspc._release import apply_sdk_extensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', type=Path, required=True)
    parser.add_argument('--docs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    args.out.write_text(json.dumps(apply_sdk_extensions(args.tree, args.docs), sort_keys=True, indent=2)+'\n')


if __name__ == '__main__': main()
