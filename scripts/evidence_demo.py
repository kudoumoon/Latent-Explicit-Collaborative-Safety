"""Show the F3 drawer example and published E4.68-G scores offline."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_verified(stage, filename):
    folder = ROOT / "docs" / "goal" / stage
    path = folder / filename
    data = path.read_bytes()
    record = f"{sha256(data).hexdigest()}  {path.relative_to(ROOT).as_posix()}"
    if record not in (folder / "public.sha256").read_text(encoding="utf-8").splitlines():
        raise ValueError(f"Missing or mismatched SHA-256 record for {path}")
    return json.loads(data)


def top_four(row):
    return row["local"]["full"]["active"]


def main():
    profile = read_verified("E4_68E_data", "profile.json")
    prep = read_verified("E4_68F", "results/f68prep1.json")
    scores = read_verified("E4_68G", "results/g68score1.json")
    if profile["pin"] != prep["pin"] or prep["public"] != scores["public"]:
        raise ValueError("The simulator profile and model scores use different F3 inputs")

    groups = {row["group"]: row for row in profile["groups"]}
    drawer = groups["07"]
    methods = scores["methods"]
    early = methods["early"]
    depth = methods["depth"]
    shifted = early["interventions"]["displaced"]["all"]
    sample = early["parents"]["07"]["risk"]
    if (drawer["joint"] != "prismatic" or drawer["labels"]["BLOCK"] != sample["block"]
            or sum(drawer["labels"].values()) != sample["n"]):
        raise ValueError("Inconsistent sample 07 metadata or simulator labels")

    # Each trend has a single original-command label across the entire cohort.
    # Show these aggregate counts explicitly. No per-action gap files are needed.
    histories = []
    motions = (("shrinking", "Retracting"), ("fixed", "Still"), ("growing", "Extending"))
    for key, motion in motions:
        counts = profile["by_trend"][key]
        labels = [(label, counts["original_" + label]) for label in ("FREE", "CONTACT", "BLOCK")
                  if counts["original_" + label]]
        if len(labels) != 1 or labels[0][1] != len(groups):
            raise ValueError(f"Cannot infer a unique original-command label for {key}")
        histories.append((motion, *labels[0]))

    total = sum(sum(group["labels"].values()) for group in groups.values())
    active = top_four(early["all"])["n"]
    for row in (early["all"], depth["all"], shifted):
        risk = row["risk"]
        if risk["n"] != total or top_four(row)["n"] != active:
            raise ValueError("Inconsistent evaluation denominators")

    print("LECS  /  SafeMoveBench F3  /  Offline evidence")
    print()
    print("07  Kitchen drawer  |  Same final RGB-D frame and original command")
    print("    Drawer motion    Simulator label    Matching labels across F3")
    for motion, label, count in histories:
        print(f"    {motion:<17}{label:<19}{count}/{len(groups)}")
    print(f"    Group 07  |  {sample['block']}/{sample['n']} BLOCK. "
          f"Early missed {sample['missed']}/{sample['block']} of them.")
    print()
    print(f"E4.68-G  |  Out-of-fold scores on {len(groups)} training scenes  "
          f"|  Alert threshold {scores['threshold']}")
    print("    Readout       Brier    Missed BLOCK   FREE alerts   CONTACT alerts   Top 4")
    for name, row in (("Early HY", early["all"]), ("Depth only", depth["all"])):
        risk = row["risk"]
        misses = f"{risk['missed']}/{risk['block']}"
        free = f"{risk['false_free']}/{risk['free']}"
        contact = f"{risk['false_contact']}/{risk['contact']}"
        print(f"    {name:<14}{risk['brier']:.5f}  {misses:<15}{free:<14}{contact:<17}"
              f"{top_four(row)['hit4']}/{active}")
    print("    Lower Brier is better. Top 4 counts hits on moving-part proxies.")
    print()
    change = shifted["change"]
    print("Shift HY features vertically by 15 rows, keeping geometry fixed")
    print(f"    Top site changed for {change['site_top1_flips']}/{total} candidates. "
          f"Alerts changed for {change['alert_flips']}/{total}.")
    print(f"    Top-4 hits before the shift  {top_four(early['all'])['hit4']}/{active} "
          f" |  After  {top_four(shifted)['hit4']}/{active}.")
    print()
    print("No actions were executed. Alerts alone cannot establish collision rates.")


if __name__ == "__main__":
    main()
