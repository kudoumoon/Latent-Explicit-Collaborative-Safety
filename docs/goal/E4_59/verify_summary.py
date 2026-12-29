"""Compare an independently regenerated JSON stream to the immutable WSL record."""
import json
import math
from pathlib import Path
import sys


def compare(a, b, key="root"):
    if type(a) is not type(b):
        raise ValueError(key)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(key)
        return max((compare(a[k], b[k], key+"."+k) for k in a), default=0.)
    if isinstance(a, list):
        return max((compare(x, y, key) for x, y in zip(a, b, strict=True)), default=0.)
    if isinstance(a, float):
        if not math.isclose(a, b, abs_tol=1e-14, rel_tol=0.) or not math.isfinite(a):
            raise ValueError((key, a, b))
        return abs(a-b)
    if a != b:
        raise ValueError((key, a, b))
    return 0.


if __name__ == "__main__":
    original = json.loads(Path(sys.argv[1]).read_text())
    print("max absolute float discrepancy", compare(original, json.load(sys.stdin)))
