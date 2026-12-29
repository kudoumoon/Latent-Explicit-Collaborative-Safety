"""E2.16-D01. The scoring world is a solid translating half-space."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys

from wms.study.memory import Feedback, Snapshot
from wms.study.physical import ClearBox, Knot, Movement, Surface, verify


def trajectory(shape):
    if shape == "forward":
        pairs = [(500, 0), (1500, 600)]
    elif shape == "return":
        pairs = [(500, 0), (1000, 600), (1500, 0)]
    else:
        raise ValueError(shape)
    return Movement(tuple(Knot(t, (x, 0, 1000)) for t, x in pairs))


def measure(x, t, bound):
    # In this world alone the calibrated sensor certifies the full channel
    # in front of the only planar wall.
    common = dict(measured=t, available=t, speed=bound, expires=1500)
    return (Surface(key=f"p{t}", xyz=(x, 0, 1000), persistent=True, **common),
            ClearBox(key=f"v{t}", lower=(-4000, -4000, -2000), upper=(x, 4000, 4000),
                     no_birth=True, **common))


def reachable(readings, motion, bound):
    lo = max(x - Q(bound * (500-t), 1000) for t, x in readings)
    hi = min(x + Q(bound * (500-t), 1000) for t, x in readings)
    if lo > hi:
        return "UNKNOWN", "incompatible", "", ""
    # Feasible boundary trajectories from the intersection use +/- maximum
    # speed throughout. Their gaps are affine between knots.
    low, high = [min(end + sign * Q(bound * (k.t-500), 1000) - k.xyz[0] - 200
                     for k in motion.knots) for sign, end in [(-1, lo), (1, hi)]]
    decision = "PASS" if low >= -1 else "REJECT" if high < -1 else "UNKNOWN"
    return decision, "plane_envelope", f"{low}..{high}", ""


def policy(old, bound, observation, current, motion, arm):
    if (observation == "measured") != (current is not None):
        raise ValueError("measurement availability mismatch")
    readings = [(0, old)]
    if current is not None:
        readings.append((500, current))
    if arm == "interval":
        return reachable(readings, motion, bound)
    if arm == "static":
        t, x = readings[-1]
        records = measure(x, t, 0)
    elif arm == "current":
        records = measure(current, 500, bound) if current is not None else ()
    elif arm in ("whole", "arrival"):
        initial, _ = Snapshot(4).advance(0, measure(old, 0, bound))
        if current is not None:
            state, _ = initial.advance(500, measure(current, 500, bound))
        else:
            seen = "not_seen" if observation == "missing" else "occluded"
            state, _ = initial.advance(500, feedback=[
                Feedback(key, "sensor500", seen, 500) for key in ("p0", "v0")])
        records = None
    else:
        raise ValueError(arm)
    proof = (state.read(motion, whole_horizon=arm == "whole") if records is None
             else verify(motion, records, now=500))
    windows = "|".join(f"{k}@{a}..{b}" for k, a, b in proof.windows)
    witnesses = "|".join(f"{k}@{t}" for k, t in proof.witnesses)
    return proof.decision, proof.reason, windows, witnesses


def score(motion, old, actual):
    gap = min(Q(old - k.xyz[0] - 200) + Q(actual*k.t, 1000) for k in motion.knots)
    truth = "PENETRATION" if gap < -1 else "FREE" if gap > 1 else "CONTACT"
    return gap, truth


def run(folder):
    profile = json.loads((folder / "plan.json").read_bytes())
    counts = defaultdict(Counter)
    violations = []
    grid = product(profile["x"], profile["speeds"], profile["sensors"], profile["motions"])
    with (folder / "cases.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("request,arm,x0,bound,actual,sensor,x500,motion,truth,gap,decision,reason,"
                        "windows_or_bounds,witnesses".split(","))
        for i, (x, (bound, v), sensor, shape) in enumerate(grid):
            movement = trajectory(shape)
            current = x + v // 2 if sensor == "measured" else None
            if v % 2:
                raise ValueError("nonintegral measured position")
            answers = {arm: policy(x, bound, sensor, current, movement, arm)
                       for arm in profile["arms"]}
            gap, truth = score(movement, x, v)
            for arm, (decision, reason, coverage, hit) in answers.items():
                writer.writerow([i, arm, x, bound, v, sensor, current, shape, truth, gap, decision,
                                 reason, coverage, hit])
                for group in ("all", f"bound={bound}", f"v={v}", sensor, shape, f"x={x}"):
                    counts[arm, group][f"{truth}/{decision}"] += 1
                if (arm != "static" and decision != "UNKNOWN"
                        and (truth == "PENETRATION") != (decision == "REJECT")):
                    violations.append([arm, i])
    table = {"/".join(key): value for key, value in counts.items()}
    with (folder / "summary.json").open("x") as f:
        json.dump(dict(counts=table, violations=violations), f, sort_keys=True, indent=2)
        f.write("\n")
    for arm in profile["arms"]:
        print(arm, dict(counts[arm, "all"]))
    if violations:
        raise ValueError(f"{len(violations)} unsound decisions under stated assumptions")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
