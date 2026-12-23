"""Descriptive follow-up on both full panels. No fitting or policy changes."""
import csv
import gzip
import json
import numpy as np

from physical_recount import C, D, DATA, read
from compare import OLD


def terms(path, old):
    z = np.full((10584, 6, 5), np.nan)
    with gzip.open(path, "rt") as stream:
        for r in csv.DictReader(stream):
            if old and r["domain"] != "new":
                continue
            i, j = int(r["case"]), int(r["fold"])
            assert np.isnan(z[i, j]).all()
            z[i, j] = [float(r[k]) for k in ("AV", "direct", "via", "bias", "plain")]
    assert np.isfinite(z).all()
    assert np.abs(z[:, :, 0]-z[:, :, 1:4].sum(2)).max() < 1e-8
    return z.mean(1)


def analyze():
    env = read(C/"environment.csv")
    phys = read(DATA/"physical.csv")
    a, b = terms(OLD/"terms.csv.gz", True), terms(DATA/"terms.csv.gz", False)
    old = read(D/"addresses.csv")
    new = read(DATA/"addresses.csv")
    gaps = read(DATA/"gaps.csv")
    assert len(env) == len(phys) == len(old) == len(new) == len(gaps) == len(a)
    for i in range(len(env)):
        assert all(t[i]["case"] == str(i) for t in (phys, old, new, gaps))
    observed = np.array([r["view"] != "missing" for r in env])
    assert np.max(abs((b-a)[~observed])) < 1e-8
    side = np.array([int(r["side"]) for r in env])
    danger = np.array([r["truth"] == "PENETRATION" for r in env])
    old_err = np.array([r["decision"] == "PASS" for r in env]) & danger
    new_err = np.array([r["decision"] == "PASS" for r in phys]) & danger
    pa, pb = [np.array([float(r["p_AV"]) for r in t]) >= .5 for t in (old, new)]
    effects = {}
    for view in ("turn", "occlusion", "observed"):
        base = observed if view == "observed" else np.array([r["view"] == view for r in env])
        for event in ("FREE", "CONTACT", "NEAR"):
            if event == "NEAR":
                take = np.array([round(100*(float(r["length"])-float(r["first"]))) == 8 for r in env])
            else:
                take = np.array([r["truth"] == event for r in env])
            idx = base & take
            left, right = idx & (side == 0), idx & (side == 1)
            assert left.sum() == right.sum() > 0
            delta = b-a
            d = delta[left].mean(0)-delta[right].mean(0)
            effects[view+"/"+event] = dict(
                n=int(idx.sum()), gap_delta=d[0], direct=d[1], via=d[2], bias=d[3],
                plain=d[4], incr=d[0]-d[4], alarm_added=int((idx & ~pa & pb).sum()),
                alarm_removed=int((idx & pa & ~pb).sum()),
                up0=int((left & (delta[:, 0] > 0)).sum()),
                up1=int((right & (delta[:, 0] > 0)).sum()))
    lengths = {}
    for view in ("turn", "occlusion"):
        for event in ("CONTACT", "NEAR"):
            for length in (.4, .6, .8):
                mask = np.array([
                    r["view"] == view and float(r["length"]) == length
                    and round(100*(length-float(r["first"]))) == (0 if event == "CONTACT" else 8)
                    for r in env])
                left, right = mask & (side == 0), mask & (side == 1)
                assert left.sum() == right.sum() == 84
                lengths[f"{view}/{event}/{length}"] = [
                    float(x[left, 0].mean()-x[right, 0].mean()) for x in (a, b)]
    evidence = {}
    for key, ids in {"both": new_err & old_err, "new_only": new_err & ~old_err,
                     "old_only": old_err & ~new_err, "new": new_err}.items():
        def hit(table, k):
            return np.array([bool(r[k]) and float(r[k]) < -.001 for r in table]) & ids
        av = hit(gaps, "AV_gap")
        geo = hit(phys, "rep_gap")
        traj = hit(gaps, "trajectory_gap")
        plain = hit(gaps, "plain_gap")
        evidence[key] = {k: int(v.sum()) for k, v in {
            "n": ids, "AV": av, "rep": geo, "trajectory": traj, "plain": plain,
            "extra_rep": av & ~geo, "extra_traj": av & ~traj, "miss_traj": traj & ~av,
            "extra_plain": av & ~plain, "miss_plain": plain & ~av,
            "missed_alert": ids & ~pb, "evidence_without_alert": av & ~pb}.items()}
    return dict(effects=effects, evidence=evidence, lengths=lengths)


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, indent=2, allow_nan=False))
