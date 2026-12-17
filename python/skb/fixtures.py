"""Small graphs on which every implementation must match the Julia reference."""

from pathlib import Path

from skb.graph import write_tsv
from skb.samples import permuted, planted

GRAPHS = {
    "planted-250": lambda: planted(250, seed=11),
    "planted-1000": lambda: planted(1000, seed=12),
    "planted-5000": lambda: planted(5000, seed=13),
    "planted-25000": lambda: planted(25000, seed=14),
    "perm-1000": lambda: permuted(planted(1000, seed=12), seed=21),
    "perm-5000": lambda: permuted(planted(5000, seed=13), seed=22),
}


def main(root: Path = Path("fixtures/graphs")) -> None:
    for name, build in GRAPHS.items():
        write_tsv(build(), root / f"{name}.tsv")
        print(f"wrote {root / name}.tsv")


if __name__ == "__main__":
    main()
