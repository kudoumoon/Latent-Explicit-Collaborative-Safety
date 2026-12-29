"""Inspect an archived replay, certify one horizontal movement or score a development panel."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

from .evaluation import require
from .physical import Body, ClearBox, Knot, Movement, Surface, verify
from .replay import format_example, load_example, replay
from .reporting import external, strict_json


def _vector(value):
    require(type(value) is list and len(value) == 3, "expected a 3-D vector")
    return tuple(value)


def _evidence(item):
    require(type(item) is dict and "type" in item, "missing measurement type")
    row = dict(item)
    kind = row.pop("type")
    if kind == "surface":
        return Surface(**dict(row, xyz=_vector(row["xyz"])))
    require(kind == "clear_box", "unknown physical source")
    return ClearBox(**dict(row, lower=_vector(row["lower"]), upper=_vector(row["upper"])))


def certificate(item):
    require(type(item) is dict and set(item) == {"body", "now", "knots", "observations"},
            "expected body, now, knots and observations only")
    require(type(item["knots"]) is list and type(item["observations"]) is list and
            type(item["body"]) is dict, "invalid certificate input")
    points = []
    for knot in item["knots"]:
        require(type(knot) is dict and set(knot) == {"t", "xyz"}, "invalid knot")
        points.append(Knot(knot["t"], _vector(knot["xyz"])))
    body = Body(**item["body"])
    result = verify(Movement(tuple(points)), tuple(_evidence(v) for v in item["observations"]),
                    now=item["now"], body=body)
    return dict(units="mm, ms, mm/s", body=asdict(body), proof=asdict(result))


def _encode(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError("unexpected output type")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    demo = commands.add_parser("example", help="replay archive, no weights or sensor files")
    demo.add_argument("--model", default="delta_old6801")
    demo.add_argument("--json", action="store_true")
    demo.add_argument("--list", action="store_true")
    physical = commands.add_parser("certify", help="check supplied geometric facts only")
    physical.add_argument("input", type=Path)
    development = commands.add_parser("score", help="pair development assignments and results")
    for flag in ("config", "assignments", "outcomes", "out"):
        development.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.operation == "example":
        data = load_example()
        if args.list:
            print("\n".join(data["models"]))
            return
        if args.model not in data["models"]:
            parser.error("unknown reader, use example --list")
        report = replay(data, args.model)
        print(json.dumps(report, allow_nan=False, indent=2) if args.json else format_example(report))
    if args.operation == "certify":
        report = certificate(strict_json(args.input.read_bytes()))
        print(json.dumps(report, default=_encode, allow_nan=False, indent=2))
    if args.operation == "score":
        external(args.config, args.assignments, args.outcomes, args.out)


if __name__ == "__main__":
    main()
