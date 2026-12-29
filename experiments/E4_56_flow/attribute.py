"""Signed segment scores of every measured update. Stage 1, no new model inputs."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_54_phase.project import save
from experiments.E4_55_evidence.inputs import LAYOUTS
from .gradients import labels
from .manifest import NAMES, PANELS, STREAMS, SUB, TAPS, histories
from .queries import pair_indices, cross_dots, verify_exchange

GRADIENTS = "9282fa5392e3dba7f52a75f1453e02641c61e29234f32335675e994670e07721"
FORMAL = "5873007edf87b3a6f5a3841e785056fe4c7804bf"
D = 2048
CORE = 137
GROUPS = [f"{i}.{b}" for i in TAPS for b in STREAMS[:2]]


def load_gradients(path):
    check(sha(path/"gradients.json") == GRADIENTS and
          (path/"exit").read_text().strip() == "0", "gradient receipt")
    meta = read(path/"gradients.json")
    for file, pin in meta["files"].items():
        check(sha(path/file) == pin, "gradient file "+file)
    with np.load(path/"points.npz", allow_pickle=False) as f:
        xy = dict(f)
    keys = {s: np.load(path/(s+".npy"), mmap_mode="r", allow_pickle=False) for s in
            ("base", "offset", "base_error", "offset_error")}
    return read(path/"pairs.json"), meta["ids"], xy, keys


def capture(path, pin, panel, jobs):
    check(sha(path/"flow.json") == pin and (path/"exit").read_text().strip() == "0"
          and (path/"commit").read_text().strip() == FORMAL, "run identity")
    meta = read(path/"flow.json")
    _, current, _, index, old, _, _ = histories(jobs, panel)
    check(meta["inputs"] == current and meta["mode"] == "full" and meta["panel"] == panel
          and meta["seed"] == 453 and meta["names"] == NAMES
          and set(meta["entries"]) == set(index["entries"])
          and sha(path/"maps.pt") == meta["maps"], "incomplete trace")
    for uid, record in meta["entries"].items():
        f = path/(uid+".json")
        check(sha(f) == record, "record changed")
        row = read(f)
        check(row["uid"] == uid and row["source"] == old["records"][uid]
              and max(row["delta"]) < 1e-8 and max(row["av"]+row["branch"]) < .05,
              "history or AV drift")
    return meta


def view(data, t):
    # Time axis exists on the input to the head. Phase zero has no direct C term.
    yield 0, data[..., t*3*D:(t+1)*3*D]
    if t:
        yield 1, data[..., 12*D+(t-1)*9:12*D+t*9]


def attribute(edges, bank, idx, gradients):
    """Return [contrast, part, receiver, readout] and mirrored-background gradient."""
    n = len(edges)
    check(n == 12 and len(bank) == 9 and len(idx) == 12, "incomplete layout")
    a, b = (np.array([r[k] for r in edges]) for k in ("i", "j"))
    matched = {(r["post"], r["move"], r["bg"]): k for k, r in enumerate(edges)}
    reverse = np.array([matched[r["post"], r["move"], {"X": "r", "r": "X", "q": "q"}[r["bg"]]]
                        for r in edges])
    result, crossed = [np.zeros((12, len(NAMES), 4, 2)) for _ in range(2)]
    accuracy = 0.
    for t in range(4):
        for h, x in view(bank, t):
            key = ("base", "offset")[h]
            s = slice(t*3*D, (t+1)*3*D) if not h else slice((t-1)*9, t*9)
            g = gradients[key][idx, s]
            error = gradients[key+"_error"][idx, s]
            both = np.ascontiguousarray(np.concatenate((g, error), axis=0).T)
            values = x @ both
            diff = (values[b]-values[a]).transpose(0, 2, 1)
            result[:, :, t, h] = diff[np.arange(n), np.arange(n)]
            crossed[:, :, t, h] = diff[np.arange(n), reverse]
            accuracy = max(accuracy, float(abs(diff[:, n:]).max()))
    check(accuracy < 1e-7, "integral order changes components")
    return result, crossed, accuracy


def load_part(path, uid, record, target):
    f = path/(uid+".npz")
    check(sha(f) == record["file"], "trace matrix changed")
    with np.load(f, allow_pickle=False) as z:
        parts = z["parts"]
        end = z["end"]
        check(parts.shape == (len(NAMES), 6, 24603) and np.isfinite(parts).all(), "bad trace")
        d = float(abs(end-target).max())
        close = float(abs(parts[:CORE].sum(0)-end).max())
        for group in GROUPS:
            ix = [NAMES.index(group+"."+key) for key in SUB]
            close = max(close, float(abs(parts[ix].sum(0)-parts[NAMES.index(group)]).max()))
        check(max(d, close) < 1e-8, "unclosed hidden decomposition")
        m = z["marginals"]
        err = z["split_error"]
        diag = dict(uid=uid, endpoint=d, closure=close, av=max(record["av"]),
                    projected=max(record["branch"]), head=float((m[:, :, 3]/m[:, :, 4]).max()**.5),
                    marginal=float(m[:, :, 1:3].max()), elapsed_from_start=record["seconds"],
                    branch_b=np.sqrt(err[:, 0].sum(1)/err[:, 2].sum(1)).tolist(),
                    branch_c=np.sqrt(err[:, 1].sum(1)/err[:, 3].sum(1)).tolist())
        check(np.isfinite(diag["branch_b"]+diag["branch_c"]).all(), "B or C not observable")
        return parts, diag, z["volumes"]


def run(out, panel, jobs, frozen, source, pin):
    receipt = capture(source, pin, panel, jobs)
    table, ids, xy, grad = load_gradients(frozen)
    labels_by_key = labels(jobs)
    loc = {u: j for j, u in enumerate(ids)}
    selected = [i for i, r in enumerate(table) if r["panel"] == panel]
    n = len(selected)
    check(n == 1728, "pair count")
    score, crossed = [np.zeros((n, len(NAMES), 4, 2)) for _ in range(2)]
    pairs = pair_indices(table)
    exchanged = np.empty((n, 2, len(NAMES), 4, 2))
    exchange_order = 0.
    remap = {i: j for j, i in enumerate(selected)}
    visited, diagnostics, volumes, order = set(), [], [], 0.
    for layout in LAYOUTS:
        keys = [uid for (p, l, _), uid in labels_by_key.items() if (p, l) == (panel, layout)]
        block = np.empty((9, len(NAMES), 6, 24603))
        indices = {loc[u]: j for j, u in enumerate(keys)}
        for j, uid in enumerate(keys):
            record = read(source/(uid+".json"))
            start = 6*loc[uid]
            block[j], audit, volume = load_part(source, uid, record, xy["features"][start:start+6])
            diagnostics.append(dict(layout=layout, **audit))
            volumes.append(volume)
        for slot in range(6):
            rows = [i for i in selected if table[i]["layout"] == layout and
                    table[i]["left"] % 6 == slot]
            edges = [dict(**table[i], i=indices[table[i]["left"]//6],
                          j=indices[table[i]["right"]//6]) for i in rows]
            check(all(r["right"] % 6 == slot for r in edges), "mixed path")
            idx = np.array([remap[i] for i in rows])
            score[idx], crossed[idx], diff = attribute(edges, block[:, :, slot], rows, grad)
            exchanged[idx], err = cross_dots(edges, block[:, :, slot], pairs[rows], grad, view)
            exchange_order = max(exchange_order, err)
            order = max(order, diff)
            visited.update(rows)
        del block
        print("contracted", layout, len(visited), flush=True)
    check(visited == set(selected) and len(diagnostics) == 216, "incomplete attribution")
    a, b = (np.array([table[i][k] for i in selected]) for k in ("left", "right"))
    delta = (xy["logit"][:, b]-xy["logit"][:, a]).T
    actual = score[:, :CORE].sum((1, 2))
    close = float(abs(np.cumsum(actual, axis=1)-delta).max())
    for group in GROUPS:
        children = [NAMES.index(group+"."+key) for key in SUB]
        for z in (score, crossed, exchanged[:, 0], exchanged[:, 1]):
            close = max(close, float(abs(z[:, children].sum(1)-z[:, NAMES.index(group)]).max()))
    check_exchange = verify_exchange(table, selected, pairs, xy["features"], grad, exchanged, CORE)
    identity = np.array([table[i]["segment"] == 0 for i in selected])
    check(abs(exchanged[identity, 0]-score[identity]).max() < 1e-7, "identity exchange")
    check(close < 1e-7 and not score[:, :, 0, 1].any(), "logit accounting")
    store(out/"audit.json", diagnostics)
    data = save(out/"contributions.npz", dict(rows=np.array(selected), score=score, other=crossed,
                                             exchanged=exchanged, volumes=np.stack(volumes)))
    store(out/"components.json", dict(panel=panel, flow=pin, gradients=GRADIENTS, terms=NAMES,
                                        coverage=n, closure=close, quadrature=order, data=data,
                                        exchange_closure=check_exchange, exchange_order=exchange_order,
                                        audit=sha(out/"audit.json")))
    print("logit check", close, order, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:6]), sys.argv[6])
