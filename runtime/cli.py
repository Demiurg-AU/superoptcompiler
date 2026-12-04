import argparse
import json
import pathlib
import subprocess
import sys

from runtime.compiler import compile_program

from runtime.dispatch import select_backend

ROOT = pathlib.Path(
    __file__
).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        prog="superoptc",
        description=(
            "Verified standalone CPU superoptimizer"
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version="SuperOptCompiler 0.14",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("status")

    commands.add_parser("test")

    compile_cmd = commands.add_parser(
        "compile"
    )

    compile_cmd.add_argument(
        "expression"
    )

    compile_cmd.add_argument(
        "--params",
        default="x",
    )

    compile_cmd.add_argument(
        "--kind",
        choices=[
            "scalar",
            "array",
            "vector",
        ],
        default="scalar",
    )

    compile_cmd.add_argument(
        "--selection",
        choices=[
            "baseline",
            "verified",
        ],
        default="baseline",
    )

    compile_cmd.add_argument(
        "--output",
        required=True,
    )

    dispatch = commands.add_parser(
        "dispatch"
    )

    dispatch.add_argument(
        "--size",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    try:

        if args.command == "status":

            head = subprocess.check_output(
                [
                    "git",
                    "-C",str(ROOT),
                    "rev-parse","HEAD",
                ],
                text=True,
            ).strip()

            result = {
                "project":"SuperOptCompiler",
                "version":"0.14",
                "architecture":"standalone",
                "commit":head,
                "research_2_0":"HOLD",
                "alisa_integration":"HOLD",
                "production_release":"HOLD",
                "global_target_110":"NOT_PROVEN",
            }

        elif args.command == "test":

            return subprocess.call(
                [
                    "bash",
                    str(
                        ROOT/"scripts/test.sh"
                    ),
                ]
            )

        elif args.command == "dispatch":

            result = select_backend(
                args.size
            )

        elif args.command == "compile":

            result = compile_program(
                args.expression,
                tuple(
                    item.strip()
                    for item
                    in args.params.split(",")
                ),
                args.output,
                args.kind,
                args.selection,
            )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        return 0

    except Exception as exc:

        print(
            json.dumps({
                "verdict":"HOLD",
                "error":str(exc),
            }),
            file=sys.stderr,
        )

        return 3


if __name__ == "__main__":
    raise SystemExit(main())
