"""Predict without opening test labels. Reuse E4.54 coefficients and row bindings."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.kernel import fit
from experiments.E4_54_phase.project import save
from experiments.E4_54_phase.reader import batch, features
from .algebra import (algebra, combine, equivalence, fit_increment, increment, join_logits,
                      linear, logits, phase, radial, relative, variance)
from .inputs import PANELS, archive

MAIN = ("old",) + PANELS
PRIMARY = ("action", "b33", "thin", "thin_a", "thin_g", "thin_r", "thin_c", "full_a",
           "full_g", "full_c", "offset_c", "offset_g", "offset_a", "offset_reverse",
           "offset_shift", "frozen_reverse", "frozen_shift")
CONTROLS = ("vae", "vae_align", "current", "rgb", "rgb_exact", "prediction",
            "offset_rgb", "offset_vae")
METHODS = PRIMARY + CONTROLS
REUSE = {"thin_a": "b33_align", "thin_g": "b33_mean", "thin_r": "b33_reverse"}
PARENT = ("action", "b33", "thin_a", "thin_g", "thin_r") + CONTROLS[:6]


def checked(root, fold, part, binding):
    path = root/(fold+"."+part+".npz")
    check(sha(path) == binding["files"][path.name], "changed ancestor " + part)
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def selected(entries, control):
    """Verify complete files, materialize only the permitted arrays for each pass."""
    first = {"action", "support", "b33", "b33_bank"}
    second = {"vae", "vae_bank"}
    result = []
    for root, uid, pins in entries:
        path = root/(uid+".npz")
        check(sha(path) == pins[0], "feature seal")
        with np.load(path, allow_pickle=False) as f:
            check(set(f.files) == first | second, "unregistered array")
            result.append({k: f[k] for k in (second if control else first)})
    return result


def order(old, entries, counts, fitted, ue):
    s = 2 if ue else 3
    ids = [v[1] for v in entries]
    n0 = 64 if ue else 432
    keys = [v.tobytes().decode() for v in old["uid"]]
    owners = np.repeat(np.arange(len(counts)), counts)
    obs = np.repeat(owners, s)
    tr, te, y = old["train"], old["test"], old["y"]
    train_h, test_h = old["train_h"], old["test_h"]
    census = (len(train_h), len(test_h), len(tr), y.sum(), len(te))
    check(census == ((24, 16, 96, 24, 56) if ue else (216, 216, 1152, 240, 1296))
          and not np.intersect1d(train_h, test_h).size, "risk row census")
    check(len(ids) == len(set(ids)) == (64 if ue else 864) and ids[:n0] == keys
          and fitted["training"] == sorted(ids[i] for i in train_h)
          and fitted["token_rows"] == 3*30*52*len(train_h), "decoder row binding")
    check(np.array_equal(owners[owners < n0], old["owners"])
          and np.array_equal(te, np.flatnonzero(np.isin(obs, test_h)))
          and np.isin(obs[tr], train_h).all() and len(np.unique(tr)) == len(tr), "path binding")
    if ue:
        check(len(owners) == 112, "UE coverage")
        test = te
        windows = {"ue": slice(len(tr), len(tr)+len(te))}
    else:
        check(set(counts) == {2} and np.array_equal(train_h, np.arange(216))
              and np.array_equal(test_h, np.arange(216, 432)), "synthetic coverage")
        test = np.arange(1296, 5184)
        windows = {p: slice(len(tr)+i*1296, len(tr)+(i+1)*1296) for i, p in enumerate(MAIN)}
    state = dict(train=tr, y=y, test=test, train_h=train_h, test_h=np.unique(obs[test]),
                 owners=owners, uid=np.array(ids, dtype="S24").view(np.uint8).reshape(-1, 24))
    return state, np.r_[tr, test], windows


def arrays(blobs, key, decoder, take):
    out = []
    for v in blobs:
        out.append(phase(v[key+"_bank"], decoder))
    aux = {k: np.concatenate([x[k] for x in out])[take] for k in out[0]}
    s = blobs[0]["action"].shape[1]
    mat = np.concatenate([v[key] for v in blobs]).reshape(sum(len(v[key])*s for v in blobs), -1)
    check(mat.shape[1] == (24576 if key == "b33" else 384), "native dimension")
    return mat[take], aux


class Readout:
    """One risk-row split. Measurements of old scores are deferred to evaluation."""

    def __init__(self, y, windows, act):
        self.n = len(y)
        self.y = y
        self.windows = windows
        self.act = linear(act, self.n)
        self.stats = {}
        self.kernels = {}
        self.files = {}
        self.values = {}
        self.raw = {}
        self.checks = {}
        self.identity = {}

    def standard(self, name, terms, old=None):
        n = self.n
        k = 1+radial(*combine(*terms))
        if old is None:
            alpha, result = fit(k[:n], self.y)
            self.stats[name] = result
        else:
            tag = REUSE.get(name, name)
            ancestor = old["gram_"+tag]
            alpha = old["alpha_"+tag]
            diff = relative(k[:n], ancestor)
            mx = float(np.abs(k[:n]-ancestor).max())
            check(mx < 2e-7 and diff < 2e-7, "old training kernel " + name)
            self.checks[name] = dict(relative=diff, maximum=mx)
        # Reuse each train-row kernel for all held templates, in one order.
        v = logits(k, alpha) if name in ("action", "current") else k @ alpha
        self.values[name] = expit(v[n:])
        self.raw[name] = v
        self.kernels[name] = (k, alpha)
        self.files["alpha_"+name] = alpha
        self.files["gram_"+name] = k[:n].copy()

    def offset(self, tag, features, base, substitutions=None):
        n = self.n
        name = "offset_"+tag
        k, d, params = increment(features, n)
        b = self.raw[base]
        alpha, self.stats[name] = fit_increment(k[:n], self.y, b[:n])
        self.files["alpha_"+name] = alpha
        self.files["gram_"+name] = k[:n].copy()
        for key, v in params.items():
            self.files[key+"_"+name] = v
        v = join_logits(b, k @ alpha)
        self.raw[name] = v
        self.values[name] = expit(v[n:])
        if tag == "c":
            self.ref = (k, d)
            check(np.array_equal(expit(join_logits(b, np.zeros_like(b))[n:]),
                                 self.values[base]), "zero correction did not restore original")
            for other, z in substitutions.items():
                changed = np.vstack((features[:n], z[n:]))
                switched, diag, new = increment(changed, n)
                check(all(np.array_equal(params[p], new[p]) for p in params)
                      and np.array_equal(k[:n], switched[:n]), "frozen columns changed")
                self.values["frozen_"+other] = expit(b[n:]+switched[n:] @ alpha)
                self.identity["frozen_"+other] = {
                    p: equivalence(switched, diag, k, d, sel) for p, sel in self.windows.items()}
        elif tag in ("reverse", "shift"):
            self.identity[tag] = {p: equivalence(k, d, *self.ref, sel)
                                  for p, sel in self.windows.items()}

    def primary(self, native, z, old):
        n, act = self.n, self.act
        b = linear(native, n)
        self.standard("action", [(1., act)], old)
        self.standard("b33", [(.5, act), (.5, b)], old)
        self.standard("thin", [(.5, act), (.25, b)])
        for tag in ("a", "g", "r", "c"):
            add = linear(z[tag], n)
            self.standard("thin_"+tag, [(.5, act), (.25, b), (.25, add)],
                          None if tag == "c" else old)
            if tag != "r":
                self.standard("full_"+tag, [(.5, act), (.5, b), (.25, add)])
        self.offset("c", z["c"], "b33", {k: z[k] for k in ("reverse", "shift")})
        for tag in ("g", "a", "reverse", "shift"):
            self.offset(tag, z[tag], "b33")
        effects = algebra(*self.kernels["b33"], *self.kernels["thin_a"])
        v = self.raw
        effects.update(total=v["thin_a"]-v["b33"], down=v["thin"]-v["b33"],
                       add_low=v["thin_a"]-v["thin"], add_full=v["full_a"]-v["b33"],
                       offset=v["offset_c"]-v["b33"], base=v["b33"])
        effects["interaction"] = effects["add_low"]-effects["add_full"]
        check(np.allclose(effects["kernel"]+effects["coefficient"], effects["total"],
                          rtol=1e-10, atol=1e-10), "symmetric logit check")
        self.kernels.clear()
        return {k: a[n:] for k, a in effects.items()}

    def controls(self, native, z, ctrl, old):
        n, act = self.n, self.act
        vae = linear(native, n)
        self.standard("vae", [(.5, act), (.5, vae)], old)
        self.standard("vae_align", [(.5, act), (.25, vae), (.25, linear(z["a"], n))], old)
        for key in ("current", "rgb", "rgb_exact"):
            self.standard(key, [(.5, act), (.5, linear(ctrl[key], n))], old)
        self.offset("vae", z["c"], "vae")
        target = ctrl["rgb_exact"][:, 9:]-ctrl["rgb"][:, 9:]
        self.offset("rgb", target, "b33")
        self.values["prediction"] = ctrl["p"][n:]
        return target[n:]
def fold_read(out, fold, parent, report, entries, blobs, fitted, decoder, ue):
    state, take, windows = order(checked(parent, fold, "rows", report), entries,
                                 [len(x["action"]) for x in blobs], fitted, ue)
    n = len(state["train"])
    s = 2 if ue else 3
    obs = np.repeat(state["owners"], s)
    check(sha(decoder) == fitted["sha"], "decoder identity")
    action = np.concatenate([v["action"] for v in blobs]).reshape(len(obs), -1)
    model = Readout(state["y"], windows, action[take])
    files = {}

    def seal(tag, values):
        path = out/(fold+"."+tag+".npz")
        files[path.name] = save(path, values)

    def predict(tag, methods):
        check(set(model.values) == set(methods) and
              all(v.shape == state["test"].shape and ((v >= 0) & (v <= 1)).all()
                  for v in model.values.values()), "incomplete predictions")
        seal(tag, model.values)
        seal(tag+"_models", model.files)
        model.files.clear()
        model.values.clear()
        print("sealed", fold, tag, len(methods), len(state["test"]), flush=True)

    seal("rows", state)
    with np.load(decoder, allow_pickle=False) as coef:
        b, z = arrays(blobs, "b33", coef["b33"], take)
    effects = model.primary(b, z, checked(parent, fold, "primary_models", report))
    del b
    seal("effects", effects)
    predict("primary", PRIMARY)
    support = np.concatenate([v["support"] for v in blobs], 1).reshape(13, len(obs), 3)
    del blobs
    # The caller advances every fold to this point before opening any control arrays.
    control_blobs = yield dict(files=files.copy())
    check(sha(decoder) == fitted["sha"], "control decoder identity")
    with np.load(decoder, allow_pickle=False) as coef:
        other = coef["vae"]
    ctrl = batch(entries, control=True)
    matrices = {k: np.concatenate([v[k] for v in ctrl]).reshape(len(obs), -1)[take]
                for k in ("rgb", "rgb_exact")}
    matrices["current"] = np.stack([v["current"] for v in ctrl])[obs[take]]
    matrices["p"] = np.concatenate([v["p"] for v in ctrl]).ravel()[take]
    check(matrices["rgb"].shape == matrices["rgb_exact"].shape == (len(take), 36),
          "colour query dimensions")
    vae, aux = arrays(control_blobs, "vae", other, take)
    target = model.controls(vae, aux, matrices, checked(parent, fold, "controls_models", report))
    predict("controls", CONTROLS)
    saved = {name+"_"+k: v[n:] for name, x in (("b33", z), ("vae", aux)) for k, v in x.items()}
    seal("phase", dict(**saved, target=target, support=support[:, state["test"]]))
    scales = {name: variance(*[x[k][:n] for k in ("a", "g", "c")])
              for name, x in (("b33", z), ("vae", aux))}
    yield dict(files=files, fit=model.stats, train=n, positive=int(state["y"].sum()),
               tests=len(state["test"]), variance=scales, kernels=model.checks,
               equivalence=model.identity, decoder=fitted["sha"])


def run(out, jobs, panel, extra):
    ue = panel == "ue"
    check(panel in ("main", "ue") and len(extra) == (0 if ue else 6), "required projections")
    train, train_pin = archive(jobs, "s54p"+panel)
    parent, parent_pin = archive(jobs, "s54rue" if ue else "s54rnew")
    prior = read(parent/"models.json")
    meta, entries = features(train, train_pin, panel)
    check(prior["train_project"] == train_pin and prior["panel"] == panel
          and meta["fits"].keys() == prior["reports"].keys(), "E4.54 provenance")
    pins, inputs = {}, {}
    if ue:
        pins["ue"], inputs["ue"] = train_pin, meta["inputs"]
    else:
        fresh, pin = archive(jobs, "s54pfresh")
        previously, old = features(fresh, pin, "fresh")
        check(pin == prior["test_project"], "old test binding")
        entries.extend(old)
        pins["old"], inputs["old"] = pin, previously["inputs"]
    check(prior["entries"] == [r[1] for r in entries] and
          prior["inputs"] == next(iter(inputs.values())), "E4.54 order")
    if not ue:
        source = Path(extra[0])
        check((source/"exit").read_text().strip() == "0" and
              sha(source/"seal.json") == extra[1], "missing two-panel seal")
        receipt = read(source/"seal.json")["panels"]
        for p, path, pin in zip(PANELS, extra[2::2], extra[3::2], strict=True):
            data, docs = features(Path(path), pin, "fresh")
            check(data["inputs"] == receipt[p]["inputs"] == sha(source/p/"pack/index.json"),
                  "crossed projection bindings")
            entries.extend(docs)
            pins[p], inputs[p] = pin, data["inputs"]
    blobs = selected(entries, False)
    folds, primary = {}, {}
    for fold, fitted in sorted(meta["fits"].items()):
        folds[fold] = fold_read(out, fold, parent, prior["reports"][fold], entries, blobs,
                                fitted, train/(fold+".decoder.npz"), ue)
        primary[fold] = next(folds[fold])
    del blobs
    store(out/"primary.json", primary)
    control = selected(entries, True)
    results = {}
    for fold, stream in folds.items():
        results[fold] = stream.send(control)
        stream.close()
    store(out/"models.json", dict(panel=panel, train_project=train_pin, prior=parent_pin,
                                  primary=sha(out/"primary.json"),
                                  projects=pins, inputs=inputs, entries=[r[1] for r in entries],
                                  reports=results))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
