from pathlib import Path
import sys

if __name__ == "__main__":
    if sys.argv[2] == "normalize":
        from .transfer import normalize
        normalize(Path(sys.argv[1]), *map(Path, sys.argv[3:]))
    elif sys.argv[2] == "score":
        from .score import score
        score(Path(sys.argv[1]), Path(sys.argv[3]), sys.argv[4])
    else:
        raise ValueError("unknown scope")
