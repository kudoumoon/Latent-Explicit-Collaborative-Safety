"""Separate first response from second acquisition by at least 125 ms."""
from pathlib import Path
import sys

from . import renew


if __name__ == '__main__':
    renew.main(*map(Path, sys.argv[1:]), limit=.5)
