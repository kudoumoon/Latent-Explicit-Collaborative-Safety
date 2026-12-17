"""Run the frozen E4 suite in its original relative directory layout."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import unittest


ARCHIVE = Path(__file__).resolve().parents[1] / "E4 v1"


@contextmanager
def archive_layout():
    original = Path.cwd()
    previous = sys.path.copy()
    try:
        sys.path.extend([str(ARCHIVE), str(ARCHIVE.parent)])
        os.chdir(ARCHIVE)
        yield
    finally:
        os.chdir(original)
        sys.path[:] = previous


class ArchiveSuite(unittest.TestSuite):
    def run(self, result, debug=False):
        with archive_layout():
            return super().run(result, debug)


def load_tests(loader, tests, pattern):
    with archive_layout():
        suite = unittest.TestLoader().discover(str(ARCHIVE / "tests"), pattern or "test*.py")
    return ArchiveSuite([tests, suite])
