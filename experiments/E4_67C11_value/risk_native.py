"""D2: keep D0 probes in physical feature units and preserve all D1 comparisons."""
from pathlib import Path
import sys

from .risk_train import train


if __name__ == '__main__':
    out, root, prep, src, pin, part, *dirs = sys.argv[1:]
    train(Path(out), Path(root), Path(prep), Path(src), pin, int(part), list(map(Path, dirs)), native=True)
