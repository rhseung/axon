"""server: sits between the editor and `ty server`."""

import os
import subprocess
import sys
import threading
from typing import Never

from ty import find_ty_bin

from axon.tools.proxy import Proxy
from axon.tools.rpc import read, write


def serve() -> Never:
    ty = subprocess.Popen([find_ty_bin(), "server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert ty.stdin and ty.stdout
    proxy, to_ty = Proxy(), ty.stdin

    def from_editor() -> None:
        while message := read(sys.stdin.buffer):
            write(to_ty, proxy.to_ty(message))
        to_ty.close()

    threading.Thread(target=from_editor, daemon=True).start()
    while message := read(ty.stdout):
        write(sys.stdout.buffer, proxy.to_editor(message))
    os._exit(ty.wait())  # a normal exit waits for the thread blocked on stdin
