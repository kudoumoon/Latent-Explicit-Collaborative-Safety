"""Optional audit with the original private replay archive as argument."""
from pathlib import Path
import json
import sys

import numpy as np

from experiments.E4_64_joint.panel import require, sha


def check(path):
    receipt = Path(__file__).parent/"data/b.json"
    require(sha(path) == json.loads(receipt.read_bytes())["bank.npz"], "bank")
    result = {}
    with np.load(path) as a:
        rows = {k: a[k] for k in a.files}
    bank = rows["bank"]
    require(bank.shape == (5880, 163) and bank.itemsize == 40, "records")
    require(np.array_equal(bank["valid"][:, -13:], bank["valid"][:, -26:-13]), "budget")
    for k in range(2):
        for j in range(2):
            ids = (rows["flip"] == k) & (rows["removed"] == j)
            result[f"{k}/{j}"] = dict(histories=int(ids.sum()), same=int(rows["same"][ids].sum()),
                depth_same=int(rows["same_depth"][ids].sum()),
                passes=int(np.sum(rows["decision"][ids] == "PASS")),
                rejected=int(np.sum(rows["decision"][ids] == "REJECT")),
                shots=int(bank["valid"][ids, -13:].sum()), max_conflict=int(rows["size"][ids].max()))
    result["depth_missing"] = {}
    for case in range(9284, 9321, 6):
        i, = np.flatnonzero((rows["history"] == case//6) & (rows["flip"] == 1)
                            & (rows["removed"] == 0))
        v = bank[i, -13:]
        gap = rows["distance"][i, -13:, case%6]-.2
        result["depth_missing"][case] = [
            dict(t=int(t), u=int(v[t]["address"]), gap=float(gap[t]))
            for t in np.flatnonzero((v["valid"] == 1) & (gap < -.001))]
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, sort_keys=True))
