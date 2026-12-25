"""`ax-ty`: ty, but `ax-ty server` also knows shapes.

The VS Code extension of ty runs `ty.path` with `--version` and `server`.
"""

import subprocess
import sys

from ty import find_ty_bin

from axon.tools.server import serve


def main() -> int:
    if sys.argv[1:] == ["server"]:
        serve()
    return subprocess.call([find_ty_bin(), *sys.argv[1:]])
