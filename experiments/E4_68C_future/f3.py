"""CPU scorer for the sealed training F3 joint sample. No model or future images.

Run with python -B -m experiments.E4_68C_future.f3 OUT F3_ROOT.
The release reader, original catalogue, parquet and OS sandbox are checked
separately by the native verifier. Never provide this scorer to a model worker.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PIN = "56e799dca6b838e46fd41623f6bfdc012be650016f4dd4e2885f2775f6bafbf5"
SAMPLE = "Sample_000001"
G = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
BANK_FIELDS = {
    "rgb", "valid", "depth_m", "camera_cv", "K_rgb", "query_index",
    "t_s", "request_index", "request_cv", "actions_m",
}
HZ = 1920
N = 34
BAND = .001


def require(ok, what):
    if not ok:
        raise ValueError(what)


def near(a, b, what, tol=1e-8):
    require(np.allclose(a, b, rtol=0, atol=tol), what)


def index(rows, key):
    table = {row[key]: row for row in rows}
    require(len(table) == len(rows), "duplicate " + key)
    return table


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Package:
    """Authenticate only the files used here. Do not open CF or reference data."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = self.root / "SHA256SUMS"
        require(sha256(manifest) == PIN, "unrecognised joint export")
        self.expected = {}
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            self.expected[str(Path(name))] = digest
        self.checked = set()
        self.schema = json.loads(self.path("schema.json").read_text())
        require((self.schema["version"], self.schema["split"], self.schema["protocol"])
                == ("F3-joint-1.0", "train", "diverse"), "scope")

    def path(self, name):
        path = self.root / name
        require(name in self.expected and path.resolve() == path, "unlisted or redirected file")
        if name not in self.checked:
            require(sha256(path) == self.expected[name], "file digest mismatch")
            self.checked.add(name)
        return path

    def read(self, name):
        return json.loads(self.path(f"{SAMPLE}/{name}.json").read_text())

    def array(self, name):
        return np.load(self.path(f"{SAMPLE}/{name}.npy"), allow_pickle=False)

    def scoring(self, name):
        with np.load(self.path(f"{SAMPLE}/scoring/{name}.npz"), allow_pickle=False) as data:
            return dict(data)


def bank(pkg, directory, nodes):
    """Numeric allowlist, one request at a time. Scoring is a separate operation."""
    require(Path(directory).parent == Path("observations"), "history route")
    cal = pkg.read(directory + "/calibration")
    require(set(cal) == {"K_rgb", "camera_cv", "t_s", "query_index"}, "calibration fields")
    view = {key: np.asarray(value) for key, value in cal.items()}
    for key, folder in [("rgb", "rgb"), ("depth_m", "depth"), ("valid", "valid_mask")]:
        view[key] = pkg.array(f"{directory}/{folder}/frames")
    view.update(actions_m=pkg.array("actions/candidates"),
                request_cv=pkg.array("actions/trajectories"), request_index=np.asarray(nodes))
    spec = pkg.schema["model_arrays"]
    require(set(view) == set(spec) == BANK_FIELDS, "forbidden field")
    for key, arr in view.items():
        dtype, shape = spec[key]
        require(arr.dtype == dtype and list(arr.shape) == shape, "numeric format " + key)
        require(np.isfinite(arr).all(), "nonfinite input " + key)
        arr.setflags(write=False)
    require(np.array_equal(view["valid"], view["depth_m"] > 0), "depth mask")
    require(view["query_index"] == 48 and nodes == list(range(13)), "decision or node axis")
    near(view["t_s"], np.arange(49) / 24, "history clock")
    near(view["request_cv"][:, :, :3, 3],
         view["actions_m"][:, None, :] * (np.arange(13) / 12)[None, :, None], "plan", 1e-6)
    near(view["actions_m"][1], 0, "STOP")
    return view


def candidates(history, request, route):
    for key in ("version", "protocol", "family", "split", "parent_key", "cluster_key", "group_key",
                "history_key", "branch_key", "decision_key", "request_key", "trial_key"):
        require(history[key] == request[key] == route[key], "lineage " + key)
    require((history["version"], history["protocol"], history["family"], history["split"],
             history["query_frame"], request["duration_s"])
            == ("F3-joint-1.0", "diverse", "F3", "train", 48, 1), "training F3 only")
    near(request["node_times_s"], np.arange(13) / 12, "node clock")
    order = request["order_dispatch_to_native"]
    require(order == route["order_dispatch_to_native"] and sorted(order) == list(range(N)), "native order")
    rows = index(request["candidates"], "dispatch_idx")
    require(set(rows) == set(range(N)), "incomplete dispatch")
    for i, row in rows.items():
        role = ("ORIGINAL", "STOP")[i] if i < 2 else "ALT"
        require((row["bank_row"], row["native_idx"], row["role"]) == (i, order[i], role), "dispatch")
    return [rows[i]["candidate_key"] for i in range(N)], order


def status(bounds):
    lo, hi = bounds
    require(np.isfinite([lo, hi]).all() and lo <= hi, "invalid gap")
    if hi < -BAND:
        return "BLOCK"
    if lo > BAND:
        return "FREE"
    if lo >= -BAND and hi <= BAND:
        return "CONTACT"
    return "REVIEW"


def joint(active, fixed):
    # A censored fixed minimum only supplies a lower bound.
    lo, hi = fixed
    return [min(active[0], lo), active[1] if hi is None else min(active[1], hi)]


def motion(t, sign, top):
    s = np.clip((t + 1) / 2, 0., 1.)
    return top * (.5 + sign * (s ** 2 * (3 - 2 * s) - .5))


def dynamic_gaps(geometry, model, vectors, sign):
    """Whole vertical capsule against one upright translating proxy, in metres."""
    t = np.arange(HZ + 1) / HZ
    rotation = geometry["origin"][:3, :3]
    near(rotation[2], [0, 0, 1], "upright prismatic proxy", 1e-6)
    offset = motion(t, sign, model["top_m"])[:, None] * (rotation @ geometry["axis"])
    origin = geometry["origin"][:3, 3] + offset
    center, half = geometry["active_center_half"][0]
    axis = np.r_[model["start_xy_m"], 1.] - origin
    local_center = (axis[None] + t[None, :, None] * np.c_[vectors, np.zeros(len(vectors))][:, None]) @ rotation
    outside = np.maximum(np.abs(local_center - center) - half - [0., 0., .3], 0.)
    return np.linalg.norm(outside, axis=-1) - .2


def point_hits(points, start, vectors):
    """Distance to the closest point along each complete *frozen* swept capsule."""
    delta = points[:, :2] - start
    speed2 = (vectors ** 2).sum(axis=1)
    t = np.clip((delta @ vectors.T) / np.where(speed2 > 0, speed2, 1.), 0., 1.)
    residual = delta[:, None] - t[:, :, None] * vectors
    dz = np.maximum(np.abs(points[:, 2] - 1.) - .3, 0.)
    return (residual ** 2).sum(axis=-1) + dz[:, None] ** 2 <= .2 ** 2


def compare_sites(old_short, old_long, now_short, now_long, refuted):
    require(not np.any((old_short & ~old_long) | (now_short & ~now_long)), "lost frozen site")
    return {
        "new_old_site_intersections": old_long & ~old_short,
        "newly_refuted_old_sites": old_long & ~old_short & refuted,
        "new_current_point_intersections": now_long & ~now_short,
        "lost_due_to_observed_motion": old_long & ~now_long,
        "gained_due_to_observed_motion": now_long & ~old_long,
    }


def clock_audit(row, events, original, clock, start, vector, samples, margin):
    """Only A0 has a prefix certificate. A time cell never supplies a future frame."""
    require(row["decision_frame"] == 48 and row["duration_s"] == 1 and row["hypothetical_only"]
            and row["verified_future_recheck"] is None and row["remaining_control_latency_s"] is None
            and row["future_visibility"] == "NOT_RECORDED", "future visibility or latency claim")
    for name in ("touch", "penetration"):
        interval = events[name]["interval"]
        if interval is None:
            require(row[name] is None, "invented event")
        else:
            require(0 <= interval[0] <= interval[1] <= 1 and row[name]["t_s"] == interval, "event clock")
            near(row[name]["node_coordinate"], np.array(interval) * 12, "node time")
    touch, pen = [events[name]["interval"] for name in ("touch", "penetration")]
    require(row["seconds_to_first_penetration_at_decision"] == pen, "danger interval")
    before = [k for k in range(1, 24) if touch is None or k / 24 < touch[0]]
    require(before == row["pre_touch_grid_k"], "pre-touch slots")
    if not original:
        require(row["a0_grid"] is None and clock is None, "A0 reused on different plan")
        return None
    grid, propagated = [index(cells, "k") for cells in (row["a0_grid"], clock["grid"])]
    require(set(grid) == set(propagated) == set(range(1, 25)), "A0 grid")
    clear, examples = [], []
    for k in range(1, 25):
        cell, pose = grid[k], propagated[k]
        t = k / 24
        near([cell["t_s"], pose["sim_s"], cell["seconds_to_end"]], [t, t, 1 - t], "A0 time")
        for field, values in [("prefix", samples[:80*k+1]), ("remaining_if_forced", samples[80*k:])]:
            part = cell[field]
            m = values.min()
            near(part["active_gap_m"], [m - margin, m], "A0 original phase", 2e-6)
            near(part["gap_m"], np.minimum(part["active_gap_m"], part["fixed_m"]), "A0 gap")
            require(status(part["gap_m"]) == part["status"], "A0 status")
        allowed = k in before and cell["prefix"]["status"] == "FREE"
        require(allowed == cell["physical_prefix_only"] == pose["continuous_prior_to_touch"]
                and cell["usable_observation"] is None and pose["observation"] is None, "prefix mask")
        slack = [x - t for x in pen] if pen else None
        require(cell["slack_to_penetration_s"] == slack and
                pose["slack_to_penetration_s"] == (slack if allowed else None), "slack")
        if allowed:
            near(pose["planned_body_xy_m"], start + vector * t, "body position")
            require(pose["part_translation_since_48_m"] is not None, "missing propagation")
            clear.append(k)
        else:
            require(pose["planned_body_xy_m"] is None and pose["part_translation_since_48_m"] is None,
                    "post-touch or terminal propagation")
        if k in (20, 21):
            examples.append(dict(k=k, clear_nonterminal=allowed, prefix=cell["prefix"]["status"],
                                 slack_to_penetration_s=slack if allowed else None))
    return dict(cells=24, clear_nonterminal=len(clear), last_k=max(clear, default=None),
                touch_s=touch, penetration_s=pen, examples=examples, visual_recheck=None,
                actionable_seconds=None)


def inspect_sites(pkg, h, keys, records, view, obj, part, start, vectors, instance):
    z = pkg.scoring("relations/" + h)
    ids = z["evidence_keys"].tolist()
    columns = z["candidate_keys"].tolist()
    require(len(columns) == len(set(columns)) and set(columns) == set(keys), "action axis")
    order = [columns.index(key) for key in keys]
    subset = {k for k, v in records["atoms"].items() if v["history_key"] == h}
    require(set(ids) == subset and len(ids) == len(subset), "evidence axis")
    atoms = [records["atoms"][k] for k in ids]
    frames = np.array([a["frame"] for a in atoms])
    x, y, right, bottom = np.array([a["xyxy"] for a in atoms]).T
    require(((frames >= 0) & (frames <= 48) & (x >= 0) & (y >= 0) & (x < 624) & (y < 360)
             & (right == x + 1) & (bottom == y + 1)).all(), "source pixel")
    depth = view["depth_m"][frames, y, x]
    require(view["valid"][frames, y, x].all() and np.all(depth > 0) and
            np.all(instance[frames, y, x] == obj["active_id"]), "invalid observed surface")
    require(all(a["valid"] and a["instance"] == obj["active_id"] for a in atoms), "surface instance")
    near(depth, [a["depth_m"] for a in atoms], "axial depth")
    near((frames - 48) / 24, [a["sim_s"] for a in atoms], "source time")
    rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(view["K_rgb"]).T
    camera, link = obj["sensor_world"], part["link_world"]
    world = np.einsum("nij,nj->ni", camera[frames], np.c_[rays * depth[:, None], np.ones(len(x))])
    local = np.einsum("nij,nj->ni", np.linalg.inv(link)[frames], world)
    old = world[:, :3] @ G.T
    near(local[:, :3], [a["part_local_m"] for a in atoms], "part coordinates")
    near(old, [a["source_world_m"] for a in atoms], "historical world position")
    moved = np.einsum("fij,nj->nfi", link[:, :3], local) @ G.T
    near(moved, z["moving_world_m"], "part propagation")

    # Verify the discrete repeat observation and the old-site free ray at decision.
    later = {}
    for i, key in enumerate(ids):
        row = records["revisit"][key]
        frame = int(frames[i])
        support = np.flatnonzero(z["site_state"][i, :, 1] == 5)
        after = support[support > frame]
        later[key] = int(after[0]) if after.size else None
        require((row["history_key"], row["source_frame"], row["first_later_support"])
                == (h, frame, later[key]), "later support")
    current = (world[:, :3] - camera[48, :3, 3]) @ camera[48, :3, :3]
    uv = current @ view["K_rgb"].T
    u, v = np.rint(uv[:, :2] / np.where(uv[:, 2:] > 0, uv[:, 2:], 1)).astype(int).T
    passed = (current[:, 2] > 0) & (u >= 1) & (v >= 1) & (u < 623) & (v < 359)
    inside = np.flatnonzero(passed)
    patches = np.lib.stride_tricks.sliding_window_view(view["depth_m"][48], (3, 3))
    patch = patches[v[inside] - 1, u[inside] - 1]
    passed[inside] &= np.isfinite(patch).all(axis=(1, 2)) & (patch.min(axis=(1, 2)) > current[inside, 2] + .02)
    require(np.array_equal(passed, z["site_state"][:, 48, 0] == 6), "free ray")
    old_hits = point_hits(old, start, vectors)
    now_hits = point_hits(moved[:, 48], start, vectors)
    for name, hits in [("old_hit_s", old_hits), ("now_hit_s", now_hits)]:
        require(np.array_equal(np.isfinite(z[name][:, order, 0]), hits), "swept point " + name)
    refuted = old_hits & passed[:, None] & (frames[:, None] < 48)
    codes = z["old_relation"][:, order]
    require(np.array_equal(codes == 0, ~old_hits) and np.array_equal(codes == 1, refuted), "local relation")
    for i, key in enumerate(keys):
        require(set(records["evidence_state"][key]["local_refutation_keys"]) == set(np.array(ids)[refuted[:, i]]),
                "refuted point set")
    examples = {}
    totals = Counter()
    lengths = np.linalg.norm(vectors, axis=1)
    pairs = {(s, l) for s, a in enumerate(lengths) for l, b in enumerate(lengths)
             if 1e-8 < a < b - 1e-7 and np.linalg.norm(vectors[s] - vectors[l] * a / b) < 1e-6}
    for row in records["length"]:
        if row["history_key"] != h or row["comparison"] != "NATIVE_PAIR":
            continue
        s, l = keys.index(row["shorter_key"]), keys.index(row["candidate_key"])
        require((s, l) in pairs and not row["lost_by_extending_frozen_sweep"], "native nesting")
        pairs.remove((s, l))
        near([lengths[s], lengths[l]], [row["from_m"], row["to_m"]], "native lengths")
        change = compare_sites(old_hits[:, s], old_hits[:, l], now_hits[:, s], now_hits[:, l], refuted[:, l])
        for name, mask in change.items():
            require(set(row[name]) == set(np.array(ids)[mask]), "length or motion " + name)
            totals[name] += int(mask.sum())
        totals["native_pairs"] += 1
        totals["pairs_with_new_refutation"] += int(change["newly_refuted_old_sites"].any())
        if (s, l) == (18, 0):
            examples = dict(short_m=lengths[s], long_m=lengths[l],
                            **{name: int(mask.sum()) for name, mask in change.items()})
    require(not pairs, "missing native pair")
    return dict(observations=len(ids), with_later_support=sum(v is not None for v in later.values()),
                native_pair_site_counts=totals, native_extension=examples,
                motion_lost_action_sites=int((old_hits & ~now_hits).sum()),
                motion_gained_action_sites=int((now_hits & ~old_hits).sum()),
                actions_with_local_refutation=int(refuted.any(axis=0).sum())), later


def fixed_probe(row, point, normal, camera, intrinsic, depth, instance, active_id):
    """An outside projection has no pixel on which to evaluate the strict gate."""
    facing = bool((camera[:3, 3] - point) @ normal > 0)
    require(row["front_facing"] is facing, "fixed normal")
    local = camera[:3, :3].T @ (point - camera[:3, 3])
    projected = intrinsic @ local
    x, y = np.rint(projected[:2] / projected[2]).astype(int) if projected[2] > 0 else (-1, -1)
    if not (1 <= x < depth.shape[1] - 1 and 1 <= y < depth.shape[0] - 1):
        require(row["state"] == "outside" and set(row) == {"frame", "state", "front_facing"},
                "outside fixed projection")
        return None
    require(row["state"] != "outside" and row["xy"] == [x, y], "inside fixed projection")
    observed = float(depth[y, x])
    require(row["center_instance"] == instance[y, x] and "passes_strict_gate" in row,
            "missing pixel gate or instance mismatch")
    require(observed > 0 and observed == row["center_depth_m"], "invalid fixed depth")
    dz = abs(observed - local[2]) * 1000
    distance = np.linalg.norm(observed * np.linalg.solve(intrinsic, [x, y, 1]) - local) * 1000
    near([dz, distance], [row["center_abs_dz_mm"], row["center_distance_mm"]], "fixed depth residual")
    matched = bool(facing and instance[y, x] != active_id and dz <= 5 and distance <= 10)
    require(row["passes_strict_gate"] is matched, "fixed gate mismatch")
    return matched


def score_history(pkg, h, keys, order, view, records, geometry, model):
    obj = pkg.scoring("object_poses/" + h)
    part = pkg.scoring("part_poses/" + h)
    camera = obj["sensor_world"]
    start = np.asarray(model["start_xy_m"])
    for timeline in (obj, part):
        near(timeline["sim_time"], (np.arange(49) - 48) / 24, "physical clock")
    near(camera[48] @ view["camera_cv"], camera, "camera axes", 1e-6)
    near(obj["body_world_xy_m"][36:], start, "waiting position", 1e-6)
    near(camera[36:], camera[48], "waiting camera", 1e-6)
    wait = records["wait"][h]
    require(not wait["wait_collision"] and wait["stationary_36_to_48"] and
            all(status(p["combined_m"]) == p["status"] == "FREE" for p in wait["periods"]), "waiting")
    vectors = geometry["dirs_world_plane"][order]
    near(np.c_[vectors, np.zeros(N)] @ G @ camera[48, :3, :3], view["actions_m"], "native motion", 2e-6)
    # Identify the trajectory from observations. No assumptions about folder or row order.
    signs = [s for s in (-1, 0, 1) if np.allclose(part["q_m"], motion(part["sim_time"], s, model["top_m"]),
                                                  atol=1e-6, rtol=0)]
    require(len(signs) == 1, "prismatic motion")
    sign = signs[0]
    name = {-1: "retract", 0: "hold", 1: "extend"}[sign]
    instance = pkg.scoring("instance_masks/" + h)["instance"]
    sites, later = inspect_sites(pkg, h, keys, records, view, obj, part, start, vectors, instance)
    fixed_counts = Counter()
    fixed_stats = {}
    samples = dynamic_gaps(geometry, model, vectors, sign)
    frozen = dynamic_gaps(geometry, model, vectors, 0)
    statuses, states, changes, missing = Counter(), Counter(), Counter(), Counter()
    touching, repeated, disagreements, outcomes = [], set(), [], []
    for i, key in enumerate(keys):
        phys, event, row, state = [records[k][key] for k in ("physical_truth", "collision", "timing", "evidence_state")]
        require((state["history_key"], state["dispatch_idx"]) == (h, i), "evidence assignment")
        near(phys["delta_world_xy_m"], vectors[i], "command displacement")
        require(phys["floor_supported"] and not phys["wait_collision"] and phys["duration_s"] == 1,
                "action start")
        speed = np.linalg.norm(vectors[i])
        allowance = (speed + .75 * model["top_m"]) / (2 * HZ) + 6e-6
        near(samples[i].min(), phys["active_gap_m"][1], "active sampled minimum", 2e-6)
        near(joint(phys["active_gap_m"], phys["fixed_gap_m"]), phys["gap_m"], "joint bounds")
        result = status(phys["gap_m"])
        if set(phys["labels"].values()) != {result}:
            disagreements.append(i)
        require((event["events"]["penetration"]["interval"] is not None) == (result == "BLOCK"),
                "penetration consistency")
        minimum = frozen[i].min()
        snapshot = status(joint([minimum - speed / (2 * HZ) - 6e-6, minimum], phys["fixed_gap_m"]))
        changes[snapshot + "_to_" + result] += 1
        statuses[result] += 1
        outcomes.append(result)
        a0 = records["a0"].get(key)
        time = clock_audit(row, event["events"], i == 0, a0, start, vectors[i], samples[i], allowance)
        if i == 0:
            require(a0["history_key"] == h and a0["dispatch_idx"] == 0, "A0 request")
            original = time

        links = records["edges"].get(key, {})
        require(len(links) == state["event_count"] == len(state["event_evidence_keys"]) and
                set(links) == set(state["event_evidence_keys"]), "event linkage")
        require(state["state"] in pkg.schema["evidence_states"] and
                bool(links) == (state["state"] == "LOCATABLE_PROXY") and
                not state["identity_of_material_point_proved"], "proxy scope")
        states[state["state"]] += 1
        if not links:
            require(state["reason"] and state["first_matched_frame"] is None, "missing evidence reason")
            missing[result + "/" + state["reason"]] += 1
        for eid, edge in links.items():
            atom = records["atoms"][eid]
            require(atom["history_key"] == h and edge["source_sim_s"] == atom["sim_s"] <= 0
                    and abs(edge["ray_proxy_error_mm"]) <= 5 and edge["source_to_contact_line_mm"] <= 10,
                    "local event witness")
            require(edge["contact_t_s"] == edge["path_fraction"] == row["touch"]["t_s"] and
                    edge["penetration_t_s"] == event["events"]["penetration"]["interval"], "event interval")
            near(edge["node_coordinate"], np.array(edge["contact_t_s"]) * 12, "event nodes")
        if links:
            touching.extend(links)
            repeated.update(e for e in links if later[e] is not None)
            require(min(records["atoms"][e]["frame"] for e in links) == state["first_matched_frame"],
                    "first matched frame")
        if key in records["fixed"]:
            fixed = records["fixed"][key]
            require(fixed["history_key"] == h and fixed["representative_only"] and not fixed["material_proved"]
                    and not links and state["state"] == "UNDETERMINED", "fixed witness")
            witness = event["fixed_witness"]
            point = np.asarray(witness["point_physics_m"]) @ G
            normal = np.asarray(witness["normal_to_body_hab"])
            probes = index(fixed["observations"], "frame")
            require(set(probes) == set(range(49)), "fixed observation frames")
            results = [fixed_probe(probes[t], point, normal, camera[t], view["K_rgb"],
                                   view["depth_m"][t], instance[t], obj["active_id"]) for t in range(49)]
            require(True not in results, "unexpected fixed match")
            values = [probes[t]["center_abs_dz_mm"] for t, hit in enumerate(results) if hit is not None]
            counts = dict(frames=len(results), outside=results.count(None),
                          evaluated=len(values), strict_hits=results.count(True))
            fixed_counts.update(counts)
            fixed_stats[key] = dict(counts, min_center_abs_dz_mm=min(values, default=None))

    def example(i):
        state = records["evidence_state"][keys[i]]
        return dict(state=state["state"], event_count=state["event_count"], reason=state["reason"],
                    first_source=state["first_matched_frame"],
                    touch_s=records["collision"][keys[i]]["events"]["touch"]["interval"])
    shared = set(records["edges"].get(keys[17], {})) & set(records["edges"].get(keys[26], {}))
    # Pre-specified source frames in the release instructions. No identity or coordinates in reports.
    def sources(i, frame):
        chosen = [e for e in records["edges"].get(keys[i], {}) if records["atoms"][e]["frame"] == frame]
        return dict(frame=frame, sites=len(chosen), supported_next_frame=sum(later[e] == frame + 1 for e in chosen))

    no_match = example(2)
    if keys[2] in fixed_stats:
        no_match.update(fixed_stats[keys[2]])
    result = dict(actions=N, fixed_probes=fixed_counts, statuses=statuses, event_states=states, missing_by_status_and_reason=missing,
                  frozen_to_scheduled=changes, event_links=len(touching), event_sites=len(set(touching)),
                  event_sites_reobserved=len(repeated), shared_event_sites=sum(v > 1 for v in Counter(touching).values()),
                  label_disagreements=disagreements, sites=sites, a0=original,
                  examples=dict(same_plan=example(12), historical_pixel=sources(12, 24),
                                original_revisit=sources(0, 33), absence_probe=no_match, shared_sites=len(shared),
                                joint_pair=[example(17), example(26)]))
    return name, result, outcomes


def load_records(pkg, candidate_set, histories):
    records = {}
    for name in ("physical_truth", "collision", "evidence_state", "timing"):
        table = pkg.read("scoring/" + name)
        records[name] = index(table["rows"], "candidate_key")
        require(set(records[name]) == candidate_set, "incomplete " + name)
        if name == "physical_truth":
            records["wait"] = index(table["waiting"], "history_key")
        if name == "timing":
            require(table["diverse_only"] and table["future_frames"] == 0, "timing scope")
    evidence = pkg.read("scoring/evidence")
    records["atoms"] = index(evidence["observations"], "evidence_key")
    require({a["history_key"] for a in records["atoms"].values()} == histories, "observation histories")
    edges = defaultdict(dict)
    for row in evidence["contact_links"]:
        key, eid = row["candidate_key"], row["evidence_key"]
        require(key in candidate_set and eid in records["atoms"] and eid not in edges[key], "edge join")
        edges[key][eid] = row
    records["edges"] = edges
    records["revisit"] = index(pkg.read("scoring/revisit")["rows"], "evidence_key")
    require(records["revisit"].keys() == records["atoms"].keys(), "revisit join")
    records["length"] = pkg.read("scoring/length_changes")["rows"]
    records["a0"] = index(pkg.read("scoring/a0_clock")["rows"], "candidate_key")
    require(len(records["a0"]) == 3 and set(records["a0"]) <= candidate_set, "A0 only")
    records["fixed"] = index(pkg.read("scoring/fixed_visibility")["rows"], "candidate_key")
    require(set(records["fixed"]) == {k for k, v in records["collision"].items() if v["fixed_witness"]},
            "fixed visibility join")
    return records


def audit(root):
    pkg = Package(root)
    histories = index(pkg.read("metadata/lineage")["histories"], "history_key")
    require(len(histories) == 3, "one three-history group")
    for key in ("group_key", "parent_key", "cluster_key"):
        require(len({h[key] for h in histories.values()}) == 1, "mixed parents")
    requests = index(pkg.read("actions/request")["requests"], "request_key")
    routes = index(pkg.read("scoring/routes")["requests"], "trial_key")
    require(len(requests) == len(routes) == 3, "request count")
    bindings = {h: candidates(x, requests[x["request_key"]], routes[x["trial_key"]]) for h, x in histories.items()}
    candidate_set = {key for keys, _ in bindings.values() for key in keys}
    require(len(candidate_set) == N * 3, "duplicate candidate")
    pairs = index(pkg.read("scoring/counterfactual")["pairs"], "dispatch_idx")
    require(set(pairs) == set(range(N)), "cross-history coverage")
    for i, pair in pairs.items():
        require(pair["by_history"] == {h: keys[i] for h, (keys, _) in bindings.items()}
                and {pair["native_idx"]} == {order[i] for _, order in bindings.values()}, "matched command")
    records = load_records(pkg, candidate_set, set(histories))
    geometry = pkg.scoring("geometry/native")
    model = pkg.read("scoring/geometry/model")
    require(model["body"] == {"axis_z_m": [.7, 1.3], "radius_m": .2} and
            model["kind"] == "prismatic" and geometry["active_center_half"].shape == (1, 2, 3), "proxy setup")
    summaries, labels, final = {}, [], None
    for h, (keys, order) in bindings.items():
        item = histories[h]
        request = requests[item["request_key"]]
        view = bank(pkg, item["observation_path"], request["node_index"])
        near(view["actions_m"][0], request["original_cv_m"], "original command")
        current = tuple(hashlib.sha256(view[key][48].tobytes()).digest() for key in ("rgb", "depth_m", "valid"))
        require(final is None or final == current, "different final views")
        final = current
        name, result, outcomes = score_history(pkg, h, keys, order, view, records, geometry, model)
        require(name not in summaries, "duplicate motion history")
        summaries[name] = result
        labels.append(outcomes)
        del view
    return dict(scope="Diverse F3 train interface only", manifest_sha256=PIN, checked_files=len(pkg.checked),
                parent_scenes=1, assets=1, groups=1, histories=3, candidates=N * 3, plans=N,
                plans_with_label_change=sum(len(set(t)) > 1 for t in zip(*labels)), motions=summaries,
                candidate_label_disagreements=sum(len(r["label_disagreements"]) for r in summaries.values()),
                observed_future_frames=0, visual_rechecks=None, actionable_latency_s=None,
                limitations=["One matched training group. No independent validation or execution.",
                             "Scoring only. No model worker. Native verifier checks process isolation and catalogue.",
                             "Fixed mesh bounds from export. Moving box checked on its original time grid.",
                             "Extension counts are pair-site incidences. Motion counts are action-site incidences.",
                             "Event localisation is a proxy. Local free rays cannot certify the whole path."])


def write_once(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")


def main(out, root):
    out = Path(out)
    require(not out.resolve().is_relative_to(Path(root).resolve()), "read-only export")
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    done = out / "done.json"
    require(not summary.exists() and not done.exists(), "existing result")
    report = audit(root)
    write_once(summary, report)
    require(report["candidate_label_disagreements"] == 0, "label discrepancies, see summary")
    write_once(done, dict(status="PASS", summary=sha256(summary), script=sha256(Path(__file__)),
                          candidates=report["candidates"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
