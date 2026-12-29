"""Strict paired, intention-to-treat scoring of single original commands.

Evaluation labels live only in the assigned panel. The execution side reports
decisions, elapsed cost and (where available) independent alarm and site outputs.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import ceil, isfinite
from random import Random
from statistics import median

from .physical import integer, name

TRUTH = ("PENETRATION", "FREE", "CONTACT")
DECISIONS = ("PASS", "REJECT", "UNKNOWN")
METRICS = ("danger_pass", "free_pass", "contact_pass", "free_reject", "contact_reject",
           "legal_reject", "legal_unknown", "unknown", "timeout", "deadline_miss", "failed", "cost")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(v):
    return type(v) in (int, float) and isfinite(v)


@dataclass(frozen=True)
class Case:
    request: str
    cluster: str
    scene: str
    history: str
    action: str
    distance_mm: int
    truth: str
    initial: str
    deadline_ms: int | None
    valid_sites: tuple[str, ...] | None = None

    def __post_init__(self):
        for field in (self.request, self.cluster, self.scene, self.history, self.action):
            name(field)
        integer(self.distance_mm)
        require(self.truth in TRUTH and self.initial in DECISIONS, "unexpected physical category")
        if self.deadline_ms is not None:
            integer(self.deadline_ms)
        if self.valid_sites is not None:
            require(type(self.valid_sites) is tuple and
                    len(set(self.valid_sites)) == len(self.valid_sites), "bad evidence set")
            for key in self.valid_sites:
                name(key)


@dataclass(frozen=True)
class Outcome:
    request: str
    arm: str
    decision: str
    costs: int
    status: str = "OK"
    elapsed_ms: int | None = None
    probability: float | None = None
    ranked: tuple[str, ...] | None = None

    def __post_init__(self):
        name(self.request)
        name(self.arm)
        integer(self.costs)
        require(self.decision in DECISIONS, "unexpected decision")
        require(self.status in ("OK", "TIMEOUT", "FAILED"), "unexpected completion code")
        require(self.status == "OK" or self.decision == "UNKNOWN", "failure must be unresolved")
        if self.elapsed_ms is not None:
            integer(self.elapsed_ms)
        if self.probability is not None:
            require(finite(self.probability) and 0 <= self.probability <= 1, "invalid probability")
        if self.ranked is not None:
            require(type(self.ranked) is tuple and len(set(self.ranked)) == len(self.ranked),
                    "duplicate or mutable nominations")
            for key in self.ranked:
                name(key)


def paired(panel, results, limits):
    """Every assignment and arm must be present exactly once, even failed ones."""
    require(bool(limits), "declare arms, units and caps")
    for arm, cap in limits.items():
        name(arm)
        integer(cap)
    cases, unique, clusters, lengths = {}, set(), {}, {}
    for row in panel:
        identity = (row.scene, row.history, row.action)
        require(row.request not in cases and identity not in unique, "duplicate assignment")
        require(clusters.setdefault(row.scene, row.cluster) == row.cluster, "split scene")
        require(lengths.setdefault((row.scene, row.action), row.distance_mm) == row.distance_mm,
                "inconsistent movement")
        cases[row.request] = row
        unique.add(identity)
    require(bool(cases), "empty assignments")
    arms = {a: {} for a in limits}
    for row in results:
        require(row.request in cases and row.arm in arms, "unassigned row")
        require(row.request not in arms[row.arm], "duplicate arm result")
        require(row.costs <= limits[row.arm], "per-request budget violation")
        deadline = cases[row.request].deadline_ms
        if deadline is not None:
            require(row.elapsed_ms is not None, "missing measured latency")
            require(row.status == "FAILED" or (row.elapsed_ms > deadline) == (row.status == "TIMEOUT"),
                    "deadline classification mismatch")
        else:
            require(row.status != "TIMEOUT", "timeout requires a declared deadline")
        arms[row.arm][row.request] = row
    require(len({c.deadline_ms is None for c in cases.values()}) == 1, "mixed timing protocols")
    for arm, rows in arms.items():
        require(rows.keys() == cases.keys(), f"missing assignments for {arm}")
    return cases, arms


def ratio(n, d):
    return None if d == 0 else n / d


def summary(cases, outputs):
    cells, transitions, times = Counter(), Counter(), []
    for k, c in cases.items():
        x = outputs[k]
        cells[c.truth + "/" + x.decision] += 1
        cells[x.status] += 1
        cells["units"] += x.costs
        cells["deadline_miss"] += c.deadline_ms is not None and x.elapsed_ms > c.deadline_ms
        transitions[f"{c.truth}/{c.initial}/{x.decision}"] += 1
        if x.elapsed_ms is not None:
            times.append(x.elapsed_ms)
    rates = {}
    for label in TRUTH:
        n = sum(cells[label+"/"+outcome] for outcome in DECISIONS)
        cells[label] = n
        for outcome in DECISIONS:
            tag = label + "/" + outcome
            cells[tag] += 0
            rates[tag] = ratio(cells[tag], n)
    for status in ("OK", "TIMEOUT", "FAILED"):
        cells[status] += 0
    n = len(cases)
    cells["UNKNOWN"] = sum(cells[k+"/UNKNOWN"] for k in TRUTH)
    ordered = sorted(times)
    return dict(n=n, counts=dict(cells), rates=rates, transitions=dict(transitions),
                deadlines=sum(c.deadline_ms is not None for c in cases.values()),
                latency_n=len(times), latency_median=median(times) if times else None,
                latency_p95=ordered[ceil(.95*len(times))-1] if times else None)


def _vector(case, row):
    danger, free, contact = (int(case.truth == k) for k in TRUTH)
    passed = int(row.decision == "PASS")
    rejected, unresolved = int(row.decision == "REJECT"), int(row.decision == "UNKNOWN")
    legal, timed = free + contact, int(case.deadline_ms is not None)
    values = (passed*danger, passed*free, passed*contact, rejected*free, rejected*contact,
              rejected*legal, unresolved*legal, unresolved, int(row.status == "TIMEOUT"),
              int(timed and row.elapsed_ms > case.deadline_ms), int(row.status == "FAILED"), row.costs)
    return values, (danger, free, contact, free, contact, legal, legal, 1, timed, timed, 1, 1)


def _quantile(ordered, level):
    x = (len(ordered)-1)*level
    return ordered[int(x)] + (x-int(x))*(ordered[ceil(x)]-ordered[int(x)])


def contrasts(cases, baseline, method, *, draws=2000, seed=6801):
    """Micro rates with paired resampling of whole independent clusters.

    Non-estimable bootstrap replicates are counted. A percentile interval
    is withheld if any draw lacks a denominator, or if all deltas coincide.
    """
    integer(draws, 2)
    integer(seed)
    keys = sorted({c.cluster for c in cases.values()})
    table = {k: [[0, 0] for _ in METRICS] for k in keys}
    changes = Counter()
    for k, c in cases.items():
        v, denominators = _vector(c, method[k])
        b, _ = _vector(c, baseline[k])
        changes[f"{c.truth}/{baseline[k].decision}/{method[k].decision}"] += 1
        for i, pair in enumerate(table[c.cluster]):
            pair[0] += v[i] - b[i]
            pair[1] += denominators[i]
    return dict(bootstrap(table, METRICS, draws, seed), paired=dict(changes))


def bootstrap(table, metrics, draws, seed):
    """Paired differences in numerator with a common per-cluster denominator."""
    integer(draws, 2)
    integer(seed)
    keys = sorted(table)
    require(bool(keys), "no independent clusters")
    rng = Random(seed)
    samples = [[rng.randrange(len(keys)) for _ in keys] for _ in range(draws)]
    values = {}
    for i, label in enumerate(metrics):
        ns, ds = zip(*(table[k][i] for k in keys))
        estimate = ratio(sum(ns), sum(ds))
        valid = [ratio(sum(ns[j] for j in draw), sum(ds[j] for j in draw)) for draw in samples]
        good = sorted(v for v in valid if v is not None)
        if estimate is None:
            reason = "no_denominator"
        elif len(keys) < 2 or sum(d > 0 for d in ds) < 2:
            reason = "insufficient_clusters"
        elif len(good) < draws:
            reason = "undefined_resamples"
        elif good[0] == good[-1]:
            reason = "degenerate"
        else:
            reason = "descriptive_only"
        interval = ([_quantile(good, .025), _quantile(good, .975)]
                    if reason == "descriptive_only" else None)
        values[label] = dict(delta=estimate, denominator=sum(ds), valid_draws=len(good),
                             contributing_clusters=sum(d > 0 for d in ds),
                             net_nonzero_clusters=sum(n != 0 for n in ns), ci95=interval, note=reason)
    return dict(n_clusters=len(keys), deltas=values, seed=seed, draws=draws,
                cluster_sums=table, metric_order=metrics)


def readout(cases, outputs, k=4, threshold=.5):
    """Predictions are optional. Return explicit coverage and conditional denominators."""
    integer(k, 1)
    require(finite(threshold) and 0 <= threshold <= 1, "bad threshold")
    strata = {"same_history_equal_length": defaultdict(list), "same_motion": defaultdict(list)}
    result = Counter()
    losses = []
    for request, case in cases.items():
        out = outputs[request]
        danger = case.truth == TRUTH[0]
        p = out.probability
        if p is not None:
            result[case.truth+"_scored"] += 1
            losses.append((p-int(danger))**2)
            if p >= threshold:
                result[case.truth+"_alarm"] += 1
        strata["same_history_equal_length"][case.scene, case.history, case.distance_mm].append(
            (danger, p))
        strata["same_motion"][case.scene, case.action].append((danger, p))
        if case.valid_sites is None:
            result["unlabeled"] += 1
        elif not case.valid_sites:
            result["no_valid_site"] += 1
        else:
            result["with_valid_site"] += 1
            if out.ranked is not None:
                result["with_ranking"] += 1
                result["hit_k"] += bool(set(out.ranked[:k]) & set(case.valid_sites))
    pairs = {}
    for family, groups in strata.items():
        wins = losses_pair = ties = missing = 0
        for group in groups.values():
            for (d, p), (e, q) in combinations(group, 2):
                if d == e:
                    continue
                if p is None or q is None:
                    missing += 1
                elif p == q:
                    ties += 1
                elif (p > q) == d:
                    wins += 1
                else:
                    losses_pair += 1
        pairs[family] = dict(wins=wins, losses=losses_pair, ties=ties, missing=missing)
    return dict(n=len(cases), counts=dict(result), scored=len(losses), pairs=pairs, k=k,
                brier=ratio(sum(losses), len(losses)), alarm_threshold=threshold,
                site_recall=ratio(result["hit_k"], result["with_valid_site"]))


def reversals(cases, outputs):
    """Equal-distance two histories x two actions. Cases must share the same action semantics."""
    groups = defaultdict(lambda: defaultdict(dict))
    for key, c in cases.items():
        groups[c.scene, c.distance_mm][c.history][c.action] = (
            c.truth == "PENETRATION", outputs[key].probability)
    counts = Counter()
    for histories in groups.values():
        for a, b in combinations(histories.values(), 2):
            for x, y in combinations(sorted(a.keys() & b.keys()), 2):
                if a[x][0] == a[y][0] or a[x][0] == b[x][0] or a[y][0] == b[y][0]:
                    continue
                counts["eligible"] += 1
                if any(h[k][1] is None for k in (x, y) for h in (a, b)):
                    counts["missing"] += 1
                elif any(h[x][1] == h[y][1] for h in (a, b)):
                    counts["tie"] += 1
                elif all((h[x][1] > h[y][1]) == h[x][0] for h in (a, b)):
                    counts["both_correct"] += 1
                else:
                    counts["other"] += 1
    return {i: counts[i] for i in ("eligible", "missing", "tie", "both_correct", "other")}


def calibration(cases, outputs, bins=10):
    """Reliability and tie-aware ROC-AUC on available predictions only."""
    integer(bins, 1)
    table = [[0, 0., 0] for _ in range(bins)]
    ranks = defaultdict(lambda: [0, 0])
    for k, c in cases.items():
        p = outputs[k].probability
        if p is None:
            continue
        danger = int(c.truth == "PENETRATION")
        entry = table[min(int(p * bins), bins-1)]
        entry[0] += 1
        entry[1] += p
        entry[2] += danger
        ranks[p][danger] += 1
    neg = pos = twice = 0
    for _, (n, m) in sorted(ranks.items()):
        twice += m * (2*neg + n)
        neg += n
        pos += m
    return dict(n=neg+pos, missing=len(cases)-neg-pos, auc=ratio(twice, 2*neg*pos),
                ece=ratio(sum(abs(x-y) for _, x, y in table), neg+pos),
                equal_width=[dict(n=n, mean=ratio(x, n), frequency=ratio(y, n)) for n, x, y in table])
