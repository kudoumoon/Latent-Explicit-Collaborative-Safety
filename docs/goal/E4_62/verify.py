"""Verify the released tables and receipts and independently recount the summaries."""
import hashlib
import json
import math

import recount as rc


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1.e-12, rel_tol=0)
    else:
        assert a == b, (a, b)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions enabled")
    directory = rc.DATA
    manifest = (directory / "SHA256SUMS").read_text().splitlines()
    mapping = {line.split()[1]: line.split()[0] for line in manifest}
    assert len(mapping) == len(manifest)
    assert set(mapping) == {p.name for p in directory.iterdir() if p.name != "SHA256SUMS"}
    for name, expected in mapping.items():
        assert rc.sha(directory / name) == expected, name
    runs = rc.read(rc.ROOT / "runs.csv")
    tasks = {"s62prep", "s62hy", "s62phys", "s62norm", "s62score"}
    assert len(runs) == 5 and {r["task"] for r in runs} == tasks
    assert len({r["packages_sha256"] for r in runs}) == 1
    digests, receipts = {}, {}
    for run in runs:
        task = run["task"]
        name = task + "_receipt.json"
        assert run["exit"] == "0" and run["evidence"] == "done.json"
        assert mapping[name] == run["evidence_sha256"]
        digests[task] = mapping[name]
        receipts[task] = json.loads((directory / name).read_bytes())
    hy, score = receipts["s62hy"], receipts["s62score"]
    entries = receipts["s62prep"]["entries"]
    assert len(entries) == 1182 and entries.keys() == hy["records"].keys()
    assert hy["parent"] == digests["s62prep"] and hy["seed"] == 453
    assert score["model"] == receipts["s62norm"]["model"]
    assert max(receipts["s62norm"]["errors"].values()) < 1.e-8
    for item, task in zip(("preparation", "capture", "physics", "basis"),
                          ("s62prep", "s62hy", "s62phys", "s62norm"), strict=True):
        assert score[item] == digests[task]
    for name in ("addresses.csv", "gaps.csv"):
        assert score["files"][name] == mapping[name]
    ids = [i for group in entries.values() for i in group]
    assert sorted(ids) == list(range(1764))
    index = {i: source for source, group in entries.items() for i in group}
    for n, row in enumerate(rc.read(directory / "addresses.csv")):
        assert row["source"] == index[n // 6]
    hidden = {}
    with (directory / "hy_records.jsonl").open("rb") as stream:
        for raw in stream:
            record = json.loads(raw)
            uid = record["input"]
            assert hashlib.sha256(raw).hexdigest() == hy["records"][uid]
            assert uid not in hidden and record["selected"] == [0, 1, 2, 3]
            hidden[uid] = record["hidden"]
    assert set(hidden) == set(entries) and len(set(hidden.values())) == 1178
    static, removed = rc.load()
    unseen = {index[int(r["history"])] for r in static if r["view"] == "missing"}
    assert len(unseen) == 6 and len({hidden[k] for k in unseen}) == 2
    assert all(len(entries[k]) == 98 for k in unseen)
    report = dict(physical=rc.physics(static, removed), transfer=rc.joint(static))
    compare(report, json.loads((directory / "summary.json").read_bytes()))
    print("E4.62 verified: 5 receipts, 1182 inputs, 10584 static and 7056 removal rows")


if __name__ == "__main__":
    main()
