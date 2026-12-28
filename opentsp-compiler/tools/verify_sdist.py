"""Check that an sdist closes the literal native-build source dependencies."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tspc._release import verify_sdist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdist', required=True)
    args = parser.parse_args()
    print(json.dumps(verify_sdist(args.sdist), sort_keys=True, indent=2))


if __name__ == '__main__': main()
