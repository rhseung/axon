"""ax 명령의 입구. [project.scripts] 의 ax 가 main 을 불러요."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ax", description="axon shape 도구")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="pyproject.toml 에 ty 설정 넣기")
    sub.add_parser("check", help="shape 검사 (file:line:col: SHP...)")
    sub.add_parser("server", help="에디터용 LSP 켜기")
    args = parser.parse_args(argv)
    print(f"ax {args.command}: 아직 구현 전이에요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
