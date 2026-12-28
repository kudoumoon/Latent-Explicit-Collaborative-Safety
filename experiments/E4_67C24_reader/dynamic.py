"""C24-A. CF reader using raw B33 and registered C17 motion segments."""
from pathlib import Path
import sys

import numpy as np
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C22_segment import split as s
from wms.safemove import require
from . import score, train

b, e = s.b, s.e


def inputs(prior, field, bank, margin):
    stamp = s.check(prior, s.A1)
    tr = s.read(prior, "training", stamp["training"], ("ids", "events", "eligible", "fold"))
    old = s.read(prior, "predictions", stamp["predictions"], ("actions", "ids", "idx__direct"))
    ids = np.concatenate((tr["ids"], old["ids"]))
    records = s.check(field, b.tokens.FIELD)["records"]
    acts = []
    for i, key in enumerate(b.KEYS):
        row = s.read(field, key, records[key], ("id", "actions"))
        require(np.array_equal(ids[i], row["id"]), "source alignment")
        b.tokens.layout(row["id"])
        b._canonical(row["actions"])
        acts.append(row["actions"])
    actions = np.stack(acts)
    fold, groups = b.select(margin/"audit.npz", s.check(margin, b.MARGIN)["audit"], ("fold", "groups"))
    y = b.train_only(margin, actions)
    proof = tr["events"][..., 0].swapaxes(1, 2)
    require(y.shape == (231, 34) and (y >= 0).sum() == 7517 and np.isin(y, [-1, 0, 1]).all()
            and np.array_equal(y >= 0, tr["eligible"]) and np.array_equal(fold, tr["fold"])
            and np.array_equal(old["actions"], actions[b.N:]) and proof[y >= 0].sum() == 6232
            and not proof[y == 0].any() and groups.shape == (77, 3) and np.array_equal(np.sort(groups.ravel()), np.arange(b.N))
            and (fold[groups] == fold[groups[:, :1]]).all()
            and (actions[groups] == actions[groups[:, :1]]).all(), "CF train split")
    saved = s.check(bank, b.TOKENS)
    require(saved["bank"] == b.tokens.FIELD and tuple(saved["records"]) == b.KEYS, "feature parent")
    rays = b.role.column(bank, saved["records"], ids, "address")[..., b.RAY_COLS]
    hidden = b.role.column(bank, saved["records"], ids, "H")
    near, context, _ = e.panel(field, ids, actions, rays)
    segment = near.reshape(*near.shape[:-1], 3, 4).mean(-2)
    geo = np.concatenate((near, np.broadcast_to(context[:, None], (*near.shape[:-1], context.shape[-1]))), -1)
    index = np.broadcast_to(np.arange(144), segment.shape[:-1]).copy()
    data = dict(h=hidden[:, :, None], index=index, geo=geo, segment=segment,
                moves=actions[..., [0, 2]], mask=np.ones_like(index, bool))
    train.validate(data)
    return data, y, proof, groups, old


def main(out, device, prior, field, bank, margin, scored, c23):
    train.settings(device)
    data, y, proof, groups, x = inputs(prior, field, bank, margin)
    dev = np.arange(b.N, len(data["h"]))
    params, sites = {}, {}
    for mode in ("H", "geo", "local"):
        model, params[mode] = train.fit(out/(mode+".pt"), data, y, proof, groups, mode, device, 4)
        for key in (("H", "roll") if mode == "H" else (mode,)):
            r, z, idx, static = train.infer(model, data, dev, 4, device, roll=key == "roll")
            x["risk__"+key], x["idx__"+key], sites[key] = r, idx, z
            if key == "H":
                x.update(risk__static=r, idx__static=static)
    score.validate(x)
    pin = b.save(out, "predictions", x)
    details = b.save(out, "scores", sites)
    print("sealed", pin, details, flush=True)
    x = b._npz(out/"predictions.npz", pin, x.keys())
    report = score.evaluate(out, scored, c23, x)
    with np.load(out/"private.npz", allow_pickle=False) as f:
        unprovable = (f["label"] == "BLOCK") & ~f["proof"].any(-1)
        d, a = f["row__within"].T
        missing = ~f["proof"].any(-1).ravel()[d]
        report["unwitnessed"] = dict(cases=int(unprovable.sum()), pairs=int(missing.sum()))
        for key in ("H", "C17", "C23", "geo", "roll", "local"):
            r = f["risk__"+key]
            ok = r.ravel()[d]-r.ravel()[a] > score.relation.TOL
            report["unwitnessed"][key] = dict(alarm=int((r[unprovable] >= 0).sum()),
                                                ordered=int((ok & missing).sum()))
    dump(out/"done.json", dict(script=digest(__file__), training=dump(out/"training.json", params),
                               inputs=dict(A=s.A1, bank=b.TOKENS, field=b.tokens.FIELD, margin=b.MARGIN),
                               predictions=pin, scores=details, memory=train.memory(device),
                               summary=dump(out/"summary.json", report)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:]))
