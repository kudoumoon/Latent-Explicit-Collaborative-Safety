"""D01a admission needs the two real engineering seals and a separate sign-off."""
import json
import os
import subprocess

from .protocol import DESIGN, DOC, check, pinned

PILOT = DOC/"E4_50/pilot"
FORMAL = {"write": 6, "display": 4}
SECONDS = {"write": 2800, "display": 1800}
TOTAL = 25800


def accepted():
    """Approval is a reviewed document committed after the code under review."""
    check(2*900+sum(FORMAL[k]*SECONDS[k] for k in FORMAL) == TOTAL, "budget mismatch")
    path = DOC/"E4_50/formal_admission.json"
    pin = os.environ["E450_APPROVAL"]
    approval = json.loads(pinned(path, pin))
    check(approval["verdict"] == "GO" and approval["design"] == DESIGN and
          approval["parts"] == FORMAL and approval["part_limit"] == SECONDS and
          approval["total_limit"] == TOTAL, "formal decision")
    for name in ("engineering_postreview", "formal_preflight"):
        pinned(path.with_name(name+".md"), approval[name])
    revision = approval["reviewed_code"]
    check(len(revision) == 40 and len(bytes.fromhex(revision)) == 20, "reviewed revision")
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], check=True)
    subprocess.run(["git", "diff", "--quiet", revision, "HEAD", "--", "src", "scripts",
                    "experiments", "tests", "E4 v1"], check=True)
    for family in FORMAL:
        folder = PILOT/family/"0"
        record = json.loads(pinned(folder/"record.json", approval[family+"_pilot"]))
        check(record["exit"] == record["child_exit"]["code"] == 0 and
              0 < record["child_exit"]["seconds"] <= 900, "unverified engineering")
        pinned(folder/"seal.json", record["files"]["seal.json"])
    return approval


def worker_args(argv, family):
    if argv == ["probe", "0"]:
        return 0, True
    check(len(argv) == 2 and argv[0] == "formal" and
          argv[1] in {str(i) for i in range(FORMAL[family])}, "invalid formal command")
    accepted()
    return int(argv[1]), False
