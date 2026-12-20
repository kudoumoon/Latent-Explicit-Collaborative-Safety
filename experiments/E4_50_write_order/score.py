"""Score formal sealed captures only. No inference code or model weights."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments.E4_29_increment.run import check, digest, ledgers, table, write
from experiments.E4_30_decode.score import load_capture, load_video, references, template
from experiments.E4_44_codec_null.common import CAPTURE
from experiments.E4_47_switch_bound.run import compare
from scripts import write_jobs as jobs
from scripts.series_check import lines
from .integrity import binding, endpoint_record, exact_endpoint
from .metrics import difference, measure, replay, symmetric
from .protocol import ARMS, DESIGN, DOC, SEEDS, WORLDS, keys, pinned
from .stats import CONDITIONS, RT, summarize

SENSOR = "601f8bd9967e54f0bf41cbda3a89e4d82cefa25217b6d27b2c4f2220cbf43052"
EXTERNAL = ("native", "mean", "flip", "column", "project")


def read_data():
    """All 384 natural and 48 calibration records are mandatory."""
    generations = jobs.upstream(False, verify_files=True)
    inputs = json.loads(os.environ["E450_INPUTS"])
    folders = json.loads(os.environ["E450_DISPLAY"])
    check(len(folders) == 4 and len(generations) == 384, "required sealed captures")
    base = Path(os.environ["W"])/"E4 v2/outputs"
    videos = {}
    for i, (name, pin) in enumerate(folders):
        run = base/jobs.STAGE["display"]/name
        data = run/"data"
        check(Path(name).name == name and name.startswith("run_") and not run.is_symlink() and
              not data.is_symlink() and (run/"exit").read_text().strip() == "0" and
              json.loads((run/"verified.json").read_bytes())["manifest"] == pin, "display source")
        seal = json.loads(pinned(data/"seal.json", pin))
        events = lines(data/"events.jsonl")
        check(events[-1] == dict(stage="end", **seal), "missing display completion")
        files = jobs.display(data, i, seal, events, False)
        check({p.name for p in data.glob("*.npy")} == set(files), "array census")
        first = json.loads(pinned(data/"natural.json", seal["natural"]))
        binding(first, inputs, generations)
        for row in jobs.values(data, "videos.jsonl", seal["videos"]):
            k = jobs.key(row)
            check(k not in videos, "duplicate video")
            videos[k] = (data, row)
    check(len(videos) == 432 and all("probe" not in str(path.parent.parent.name)
          for path, _ in (*videos.values(), *generations.values())), "formal only")
    return generations, videos, inputs, folders


def calc_sensor():
    """First excursion only. E4.49 had an extra pixel-level sensor and pose path."""
    history = list(map(json.loads, pinned(DOC/"E4_49/score/segments.jsonl", SENSOR).splitlines()))
    records = {tuple(r["key"]): r["arms"] for r in history}
    check(len(history) == len(records) == 192, "sensor panel")
    report = {}
    for arm in EXTERNAL:
        rows = [records[k][arm] for k in keys()]
        check(len(rows) == 96, "restricted sensor panel")
        seam = [r["seam_mse"] for r in rows if r["seam_mse"] is not None]
        check(len(seam) > 0, "missing sensor seams")
        report[arm] = dict(rows=len(rows), seams=len(seam), seam_mse=float(np.mean(seam)),
                           **{name: float(np.mean([r[name] for r in rows])) for name in
                              ("accuracy", "local_mse", "temporal_mse", "protected_mse")})
    return report


def one_request(k, sources, videos, decoded, prior):
    """Carry forward the generated seam even for an output-only baseline."""
    frames, terminal = {}, {}
    for arm in ARMS:
        name = (*k, arm)
        frames[arm] = load_video(*videos[name])
        terminal[arm] = exact_endpoint(*endpoint_record(sources, name))
    first = load_video(decoded, prior[k])
    frames["replay"] = replay(first)
    frames["symmetric_replay"] = symmetric(frames["replay"])
    frames["symmetric_joint"] = symmetric(frames["joint"])
    check(all(np.array_equal(v[0], first[-1]) for v in frames.values()), "second excursion seam")
    return frames, terminal


def noise_pair(seed, w, side, pair):
    for arm in CONDITIONS:
        a, b = (frames[arm] for frames, _ in pair)
        z = difference(pair[0][1][arm], pair[1][1][arm]) if arm in ARMS else None
        yield dict(seed=seed, world=w, side=side, arm=arm,
                   rgb_mse=difference(a, b), future_rgb_mse=difference(a[1:], b[1:]),
                   z_mse=z, identical=bool(np.array_equal(a, b)))


def collect(sources, videos, decoded, prior):
    records = table(ledgers()[0], "target", "seed side bit")
    rows, effects = [], []
    for seed in SEEDS:
        side = "left" if seed % 2 else "right"
        refs = references(Path(os.environ["PANEL"]), records, seed, side)
        check(all(np.array_equal(ref, ref[::-1]) for ref in refs), "asymmetric reference")
        spec = template(refs)
        for w in WORLDS:
            pair = []
            for n in (0, 1):
                k = (seed, w, side, n)
                frames, terminal = one_request(k, sources, videos, decoded, prior)
                pair.append((frames, terminal))
                for arm in CONDITIONS:
                    rows.append(measure((*k, arm), frames[arm], refs, spec))
            effects.extend(noise_pair(seed, w, side, pair))
            del frames, terminal, pair
            c = (seed, w, side, None, RT)
            x = load_video(*videos[c])
            check(np.array_equal(x[0], load_video(decoded, prior[c[:4]])[-1]),
                  "calibration seam")
            rows.append(measure(c, x, refs, spec))
        print(seed, len(rows), len(effects), flush=True)
    return rows, effects


FILES = ("scores", "noise", "pairs", "layouts")


def products(rows, effects):
    summary, pairs, layouts = summarize(rows, effects)
    return dict(summary, design=DESIGN, reference=CAPTURE, sensor_source=SENSOR,
                first_excursion_extra_sensor=calc_sensor()), (rows, effects, pairs, layouts)


def replay_score(folder, private=False):
    """Replay publicly visible arithmetic and its binding to per-item records."""
    from scripts.check_e450 import replay as chain
    trace = chain(False, True, private)
    saved = json.loads((folder/"summary.json").read_bytes())
    check(saved["writes"] == trace["writes"] and saved["videos"] == trace["videos"] and
          set(saved["files"]) == set(FILES), "capture signatures")
    scores, noise, pairs, layouts = [
        list(map(json.loads, pinned(folder/(k+".jsonl"), saved["files"][k]).splitlines()))
        for k in FILES]
    result, (_, _, computed, table_rows) = products(scores, noise)
    compare((computed, table_rows), (pairs, layouts))
    compare(result, {k: saved[k] for k in result})
    expected = {}
    for i in range(4):
        for item in lines(DOC/"E4_50/formal/display"/str(i)/"videos.jsonl"):
            key = jobs.key(item)
            check(key not in expected, "duplicate capture")
            expected[key] = item["rgb"]
    linked = {jobs.key(r): r["rgb"] for r in scores if r["arm"] in (*ARMS, RT)}
    check(expected == linked and len(expected) == 432, "capture to score binding")
    return result


def main():
    from .formal import accepted
    accepted()
    start = time.monotonic()
    root = Path(os.environ["E4_OUT"])
    check(not any(root.iterdir()) and os.environ["CUDA_VISIBLE_DEVICES"] == "" and
          len(list(Path("/proc/self/task").iterdir())) == 1 and
          0 < int((root.parent/"timeout").read_text()) <= 1800 and
          os.environ["CAPTURE_PIN"] == CAPTURE, "worker limits or capture")
    pinned(Path(__file__).with_name("design.md"), DESIGN)
    sources, videos, inputs, folders = read_data()
    decoded = Path(os.environ["DECODED"])
    prior, _ = load_capture(decoded)
    rows, effects = collect(sources, videos, decoded, prior)
    result, records = products(rows, effects)
    files = {}
    for key, series in zip(FILES, records, strict=True):
        write(root, key+".jsonl", series)
        files[key] = digest((root/(key+".jsonl")).read_bytes())
    result.update(files=files, writes=inputs, videos=folders, numpy=np.__version__,
                  seconds=time.monotonic()-start)
    write(root, "summary.json", result)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(replay_score(Path(sys.argv[1]))["gates"])
    else:
        check(len(sys.argv) == 1, "unexpected arguments")
        main()
