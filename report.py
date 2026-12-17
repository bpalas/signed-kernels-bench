"""python report.py results/<mode>: report.md and scaling.png from runs.csv."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from skb.report import write

if __name__ == "__main__":
    print(f"wrote {write(Path(sys.argv[1]))}")
