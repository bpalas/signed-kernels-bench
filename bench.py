"""python bench.py --mode quick|full|ci: measures every implementation that
passes parity and appends rows to results/<mode>/runs.csv."""

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from skb.impls import available
from skb.runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["quick", "full", "ci"])
    parser.add_argument("--impls", nargs="*", help="subset of implementations")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "configs" / f"{args.mode}.yaml").read_text())
    requested = args.impls or config["impls"]
    ready = available()
    config["impls"] = [i for i in requested if i in ready]
    dropped = [i for i in requested if i not in ready]
    if dropped:
        print(f"skipping unknown or unavailable implementations: {', '.join(dropped)}",
              flush=True)
    paper = os.environ.get("SIGNED_DATA")
    out = run(config, root / "results" / args.mode, root / "data", Path(paper) if paper else None)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
