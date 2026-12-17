"""python report.py results/<mode>: report.md and scaling.png from runs.csv."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from skb.report import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results/<mode> directory with runs.csv")
    parser.add_argument("--all-commits", action="store_true",
                        help="use rows of every commit, not only the latest one")
    args = parser.parse_args()
    print(f"wrote {write(args.results, all_commits=args.all_commits)}")


if __name__ == "__main__":
    main()
