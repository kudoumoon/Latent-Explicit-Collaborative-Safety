"""M12. Paired-action supervision. Same invocation and assets as M11b."""
from pathlib import Path
import sys

from .signature_fit import main

if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]), joint=True)
