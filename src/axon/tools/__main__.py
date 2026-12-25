"""`ax`: shape tools."""

import argparse

from axon.tools.check import check
from axon.tools.server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ax", description="axon shape tools")
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="ty check + shape check")
    checking.add_argument("paths", nargs="*", help="files or folders (default: the project)")
    commands.add_parser("server", help="language server: ty server + shapes")
    args = parser.parse_args(argv)
    if args.command == "server":
        serve()
    return check(args.paths)


if __name__ == "__main__":
    raise SystemExit(main())
