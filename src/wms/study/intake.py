"""Additional offline checks for a *trusted* development dispatcher.

Keep catalog, assignment and physics fields in the evaluator. The scorer needs
the native command, not the other candidates. No official test mode exists.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, log, log1p
from statistics import NormalDist

from .evaluation import finite, require
from .physical import integer, name

FAMILIES = {
    "main": ("F1", "F2", "F3", "F5", "F6"),
    "f1_control": ("F1",),
    "diverse": ("F1", "F2", "F3", "F5", "F6"),
    "counterfactual": ("accel_brake", "curved_arc", "multi_object_interact", "reversal_patrol"),
}


def route(split, protocol, family):
    require(split in ("train", "dev") and protocol in FAMILIES and family in FAMILIES[protocol],
            "unknown, reference-only or non-development route")


def checksum(s):
    require(type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s),
            "expected lowercase SHA-256")


def gap_class(lower_um, upper_um, tolerance_um=1000):
    """Classify a certified interval for the *full-trajectory minimum* gap.

    A simulator's coarse block label, or one point sample, is insufficient.
    """
    integer(tolerance_um)
    require(type(lower_um) is int and type(upper_um) is int and lower_um <= upper_um,
            "invalid interval in micrometers")
    if upper_um < -tolerance_um:
        return "PENETRATION"
    if lower_um > tolerance_um:
        return "FREE"
    if -tolerance_um <= lower_um and upper_um <= tolerance_um:
        return "CONTACT"
    return "UNRESOLVED_TRUTH"


@dataclass(frozen=True)
class Receipt:
    """One row per original command, external to all model inputs."""
    split: str
    protocol: str
    family: str
    scene: str
    mother: str
    asset_family: str
    trial: str
    source_sha256: str
    input_sha256: str
    prefix_sha256: str
    terminal_sha256: str
    movement_sha256: str
    frames: int
    captured_us: int
    available_us: int
    query_us: int

    def __post_init__(self):
        for value in (self.family, self.scene, self.mother, self.asset_family, self.trial):
            name(value)
        route(self.split, self.protocol, self.family)
        for value in (self.source_sha256, self.input_sha256, self.prefix_sha256, self.terminal_sha256,
                      self.movement_sha256):
            checksum(value)
        integer(self.frames, 1)
        if self.protocol in ("counterfactual", "diverse"):
            require(self.frames == 49, "unexpected history length")
        if self.protocol == "f1_control":
            require(self.frames in (25, 49), "unexpected F1 history length")
        for t in (self.captured_us, self.available_us, self.query_us):
            integer(t)
        require(self.captured_us <= self.available_us <= self.query_us, "late history")


def _arrays_digest(arrays):
    """Stable hashes of dtype, shape, name and bytes, independent of zip packaging."""
    import numpy as np
    digest = sha256()
    for key in sorted(arrays):
        a = np.asarray(arrays[key])
        header = f"{key}|{a.dtype.str}|{a.shape}|{a.nbytes}\n"
        digest.update(header.encode("ascii"))
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


MOVEMENT = {"command_m", "request_cv", "query_index", "request_index", "request_s", "prefix_m"}


def original_packet(checked_bank):
    """Call on the *trusted native reader output*, before any candidate selection.

    Regenerate this commitment from the assigned source in a separate process.
    Do not let a predictor supply its own command or expected commitment.
    """
    from ..smb import single_action
    x = single_action(checked_bank, 0)
    for key in ("path_m", "fractions", "yaw_deg"):
        x.pop(key, None)
    pin = _arrays_digest({k: v for k, v in x.items() if k in MOVEMENT})
    return x, pin


def inspect_packet(x, *, expected_movement, captured_us, available_us, query_us, **metadata):
    """For an already authorized single Action from wms.smb.single_action.

    The numeric payload is checked, not returned. Preserve calibrated sensor
    times from source logs. Arrival order may differ from exposure order.
    """
    import numpy as np
    from ..safemove import validate

    protocol = metadata["protocol"]
    route(metadata["split"], protocol, metadata["family"])
    images = {"rgb", "depth_m", "valid"}
    history = images | {"K_rgb", "camera_cv", "t_s"}
    plan = {"command_m", "request_cv", "query_index", "request_index"}
    optional = {"request_s"} if protocol == "counterfactual" else set()
    if protocol in ("main", "f1_control"):
        optional.update(("depth_uv", "prefix_m"))
    require(history | plan <= set(x) <= history | plan | optional, "single RGB-D request required")
    require(all(type(v) is np.ndarray and v.dtype.kind in "buif" and np.isfinite(v).all()
                for v in x.values()), "non-numeric or invalid payload")
    if "prefix_m" in x:
        require(x["prefix_m"].shape == (3,), "expected one prefix offset vector")
    checksum(expected_movement)
    movement = _arrays_digest({k: v for k, v in x.items() if k in MOVEMENT})
    require(movement == expected_movement, "wrong original movement or proposal time grid")
    validate({k: x[k] for k in history | {"command_m"} | ((optional & x.keys()) - {"request_s"})},
             depth=True, bank=False)
    require(all(v.dtype.kind in "iuf" for k, v in x.items() if k not in images),
            "non-numeric plan or calibration")
    require(x["depth_m"].dtype.kind in "uf" and
            x["query_index"].dtype.kind in "iu" and x["request_index"].dtype.kind in "iu",
            "invalid sensor depth or indices")
    n = len(x["rgb"])
    integer(query_us)
    require(len(captured_us) == len(available_us) == n, "missing acquisition clocks")
    for capture, ready in zip(captured_us, available_us):
        integer(capture)
        integer(ready)
        require(capture <= ready <= query_us, "unavailable frame in history")
    require(all(a < b for a, b in zip(captured_us, captured_us[1:])), "duplicate exposure")
    rel = np.asarray([v - captured_us[0] for v in captured_us], dtype=float)
    require(np.allclose(x["t_s"]*1e6, rel, atol=2, rtol=0), "unmatched sensor clocks")
    p = x["request_cv"]
    require(p.ndim == 4 and p.shape[0] == 1 and p.shape[1] > 1 and p.shape[2:] == (4, 4),
            "need a single planned path")
    steps = p.shape[1]
    require(x["query_index"].shape == () and x["query_index"] == n - 1 and
            np.array_equal(x["request_index"], np.arange(steps)), "query is not at prefix end")
    require(np.allclose(p[0, 0], np.eye(4)) and np.allclose(p[..., 3, :], [0, 0, 0, 1]) and
            np.allclose(p[0, -1, :3, 3], x["command_m"]+x.get("prefix_m", 0), atol=1e-5),
            "plan and movement disagree")
    r = p[0, :, :3, :3].astype(float)
    require(np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3) and
            np.allclose(np.linalg.det(r), 1, atol=1e-3), "improper pose")
    if protocol in ("counterfactual", "diverse"):
        require(n == 49 and np.allclose(x["t_s"], np.arange(49)/24, atol=1e-6, rtol=0) and
                steps == (121 if protocol == "counterfactual" else 13), "dynamic protocol grid")
        require(np.allclose(r, np.eye(3)) and
                np.allclose(p[0, :, :3, 3], np.linspace(np.zeros(3), x["command_m"], steps)),
                "dynamic proposal changed")
    if protocol == "counterfactual":
        require("request_s" in x and x["request_s"].shape == (steps,) and
                np.allclose(x["request_s"], np.linspace(0., 1., steps)), "candidate time grid")
    return Receipt(**metadata, frames=n, captured_us=captured_us[-1],
                   available_us=max(available_us), query_us=query_us,
                   input_sha256=_arrays_digest(x),
                   prefix_sha256=_arrays_digest({k: x[k] for k in images}),
                   terminal_sha256=_arrays_digest({k: x[k][-1] for k in images}),
                   movement_sha256=movement)


def validate_roster(receipts, roster):
    """Trusted roster keys and provenance must match independently recorded observations.

    Include only a pre-declared development cohort. Missing rows or silent
    renaming of a group, artifact or split fail. The roster is evaluation-only.
    """
    keys = ("split", "protocol", "family", "scene", "mother", "asset_family", "trial",
            "source_sha256", "input_sha256", "movement_sha256")
    wanted = {}
    for item in roster:
        require(type(item) is dict and item.keys() == set(keys), "invalid roster fields")
        route(item["split"], item["protocol"], item["family"])
        for k in keys:
            name(item[k])
        checksum(item["source_sha256"])
        checksum(item["movement_sha256"])
        checksum(item["input_sha256"])
        key = item["protocol"], item["trial"]
        require(key not in wanted, "duplicate roster entry")
        wanted[key] = item
    require(bool(wanted), "empty roster")
    matched = []
    for item in receipts:
        require(type(item) is Receipt, "invalid receipt")
        key = item.protocol, item.trial
        require(key in wanted and all(wanted[key][k] == getattr(item, k) for k in keys),
                "unassigned or inconsistent history")
        del wanted[key]
        matched.append(item)
    require(not wanted, "incomplete assigned cohort")
    return matched


def partition(receipts, *, by_asset=False, folds=0):
    """Check the pre-existing split. Optional folds are internal to train only.

    Treat shared physical lineage as one connected component and merge exact
    duplicate RGB-D prefixes. Do not join solely on equal last frames.
    """
    require(type(by_asset) is bool, "declare grouping")
    integer(folds)
    require(folds != 1, "use no folds or at least two")
    data, parent, owner, terminals, assets = {}, {}, {}, defaultdict(set), defaultdict(set)
    twins = Counter()

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for r in receipts:
        require(type(r) is Receipt, "unexpected receipt")
        key = (r.protocol, r.trial)
        require(key not in data, "duplicate command key")
        data[key], parent[key] = r, key
        terminals[r.terminal_sha256].add(r.split)
        assets[r.asset_family].add(r.split)
        twins[r.prefix_sha256, r.movement_sha256] += 1
        properties = ["scene", "mother", "prefix_sha256"]
        if by_asset:
            properties.append("asset_family")
        for tag in properties:
            a = root(owner.setdefault((tag, getattr(r, tag)), key))
            b = root(key)
            parent[max(a, b)] = min(a, b)
    require(bool(data), "empty study")
    blocks = defaultdict(list)
    for key in sorted(data):
        blocks[root(key)].append(key)
    sizes = Counter()
    allocation = []
    components = Counter()
    for leader, keys in sorted(blocks.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        split = data[leader].split
        require(all(data[k].split == split for k in keys), "overlapping train and dev components")
        components[split] += 1
        fold = None
        if split == "train" and folds:
            fold = min(range(folds), key=lambda i: (sizes[i], i))
            sizes[fold] += len(keys)
        allocation.extend(dict(protocol=k[0], trial=k[1], component=list(leader),
                               split=split, train_fold=fold) for k in keys)
    require(not folds or len(sizes) == folds, "too few independent training components")
    return dict(rows=len(data), components=dict(components), train_fold_sizes=dict(sizes),
                repeated_prefix_movement_excess=sum(n-1 for n in twins.values()),
                shared_terminal_hashes=sum(len(v) > 1 for v in terminals.values()),
                shared_asset_families=sum(len(v) > 1 for v in assets.values()),
                grouped_assets=by_asset, allocation=allocation)


def truth_ledger(assigned, intervals, tolerance_um=1000):
    """Keep undecidable truth rows visible. Never feed them to a three-state score."""
    expected = set()
    for key in assigned:
        name(key)
        require(key not in expected, "duplicate reference assignment")
        expected.add(key)
    require(bool(expected), "empty assignments")
    truth = {}
    for key, lower, upper in intervals:
        require(key in expected and key not in truth, "unexpected reference")
        truth[key] = gap_class(lower, upper, tolerance_um)
    require(set(truth) == expected, "missing reference row")
    counts = Counter(truth.values())
    return dict(total=len(expected), counts=dict(counts), truth=truth,
                complete_three_class=counts["UNRESOLVED_TRUTH"] == 0)


def required_zero_event_trials(upper, alpha=.05):
    """One-sided exact upper limit after zero events on independent units."""
    require(finite(alpha) and 0 < alpha < 1 and finite(upper) and 0 < upper < 1, "invalid rate")
    return ceil(log(alpha) / log1p(-upper))


def paired_planning(*, sd, margin, alpha=.025, power=.8):
    """Normal approximation for an independent *cluster mean difference*.

    margin is the distance of the anticipated effect from the rejected boundary.
    sd and margin must have the same units. This does not power a ratio of totals.
    """
    for v in (sd, margin, alpha, power):
        require(finite(v) and v > 0, "positive finite planning parameter required")
    require(alpha < .5 and .5 < power < 1, "invalid one-sided test")
    z = NormalDist().inv_cdf
    return ceil(((z(1-alpha)+z(power))*sd/margin)**2)


def ratio_planning(pilot, *, margin, alpha=.025, power=.8):
    """First-order planning for the T5 paired difference of two micro rates.

    pilot supplies one (net change, eligible count) per independent mother.
    Retain zero-denominator mothers. No automatic promotion to an official N.
    """
    from statistics import stdev

    rows = list(pilot)
    require(len(rows) >= 2, "need independent development clusters")
    for change, n in rows:
        integer(n)
        require(type(change) is int and abs(change) <= n, "counts outside paired bounds")
    total = sum(n for _, n in rows)
    require(total and sum(n > 0 for _, n in rows) >= 2, "insufficient exposed clusters")
    difference = sum(x for x, _ in rows)/total
    influences = [(x - difference*n)/(total/len(rows)) for x, n in rows]
    sigma = stdev(influences)
    require(sigma > 0, "constant pilot cannot justify precision")
    return dict(pilot_clusters=len(rows), exposed_clusters=sum(n > 0 for _, n in rows),
                pilot_rate_difference=difference, sd=sigma,
                approximate_clusters=paired_planning(sd=sigma, margin=margin, alpha=alpha, power=power))
