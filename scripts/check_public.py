"""Check published evidence and entry pages offline with Python 3.10+."""

from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
# Keep the published sizes explicit so truncated manifests fail the check.
RECEIPTS = {"docs/goal/E4_68F": 79, "docs/goal/E4_68G": 60}
PAGES = (
    "README.md", "README.en.md", "docs/START_HERE.md", "docs/PAPER.md", "docs/BRANCHES.md",
    "docs/HISTORY.md", "docs/figures/overview/README.md",
)


def check_manifest(filename, size, base=ROOT):
    seen = set()
    lines = (ROOT / filename).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError(f"{filename}:{number}: malformed SHA-256 record")
        expected, name = match.groups()
        path = base / name
        if Path(name).is_absolute() or path.resolve() != path or not path.is_file():
            raise ValueError(f"{filename}:{number}: missing or invalid file {name}")
        if path in seen:
            raise ValueError(f"{filename}:{number}: duplicate file {name}")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{filename}:{number}: SHA-256 mismatch for {name}")
        seen.add(path)
    if len(seen) != size:
        raise ValueError(f"{filename}: expected {size} files, found {len(seen)}")
    print(f"{filename}: {size} files verified", flush=True)


# Inline links and images, reference definitions, and quoted HTML href/src.
# Check local paths only. URL fragments and external sites are out of scope.
LINK = re.compile(
    r"(!\[[^\]]*\]\(|\]\(|^ {0,3}\[[^\]]+\]:)\s*(?:<([^>]+)>|([^\s)]+))"
    r"""|\b(href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE
)


def check_links(filename):
    page = ROOT / filename
    count = 0
    contents = page.read_text(encoding="utf-8")
    references = set(re.findall(r"^ {0,3}\[([^\]]+)\]:", contents.casefold(), re.MULTILINE))
    for number, line in enumerate(contents.splitlines(), 1):
        for label in re.findall(r"\]\[([^\]]+)\]", line):
            if label.casefold() not in references:
                raise ValueError(f"{filename}:{number}: undefined reference [{label}]")
        for marker, angled, plain, attr, html in LINK.findall(line):
            target = angled or plain or html
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            path = (page.parent / unquote(url.path)).resolve()
            image = marker.startswith("!") or attr.lower() == "src"
            if not path.is_relative_to(ROOT) or not path.exists() or (image and not path.is_file()):
                raise ValueError(f"{filename}:{number}: invalid local target {target}")
            count += 1
    print(f"{filename}: {count} local paths checked", flush=True)


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required")
    check_manifest("docs/results.sha256", 162)
    check_manifest("E4 v1/archive.sha256", 722, base=ROOT / "E4 v1")
    for folder, size in RECEIPTS.items():
        check_manifest(f"{folder}/public.sha256", size)
    for folder in RECEIPTS:
        # Both verifiers use assert. Ignore inherited PYTHONOPTIMIZE and site packages.
        print(f"Running {folder}/verify.py", flush=True)
        command = [sys.executable, "-I", "-B", "-S", f"{folder}/verify.py"]
        subprocess.run(command, cwd=ROOT, check=True)
    for filename in PAGES:
        check_links(filename)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Public evidence check failed: {error}")
