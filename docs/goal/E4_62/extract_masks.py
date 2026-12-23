"""Post hoc extraction from completed s62phys artifacts. No new model queries."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main(root):
    pins = json.loads((root / "done.json").read_bytes())
    if hashlib.sha256((root / "physical.csv").read_bytes()).hexdigest() != pins["table"]:
        raise ValueError("physical receipt")
    with Path("docs/goal/E4_61C/data/environment.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "allowed", "witness"))
    for n, row in enumerate(rows):
        if row["truth"] != "PENETRATION" or row["decision"] != "PASS":
            continue
        i, j = divmod(n, 6)
        src = root / f"{i}.npz"
        if hashlib.sha256(src.read_bytes()).hexdigest() != pins["files"][str(i)]:
            raise ValueError("physics file")
        with np.load(src) as z:
            valid = z["mask"][j]
            hit = valid & (z["gaps"][j] < -.001)
            writer.writerow((n, np.packbits(valid).tobytes().hex(), np.packbits(hit).tobytes().hex()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
