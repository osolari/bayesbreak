"""Command-line interface for BayesBreak.

Sub-commands:

- ``bayesbreak reproduce [--target {figures,tables,all}]``: regenerate the
  manuscript figures, tables and number macros from the archived artifacts
  (source checkout only; no model is fitted).
- ``bayesbreak version``

The experiments themselves are run by the registered runners
``scripts/run_*.py`` (see ``docs/reproducibility.md``).
"""

from __future__ import annotations

import argparse
import sys

from ._version import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bayesbreak",
        description="Exact Bayesian segmentation: block evidence + DP.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    rep = sub.add_parser("reproduce", help="regenerate figures and tables from archived artifacts")
    rep.add_argument("--target", choices=["figures", "tables", "all"], default="all")

    sub.add_parser("version", help="print the installed version")

    args = parser.parse_args(argv)

    if args.cmd == "reproduce":
        from .reproduce import reproduce

        reproduce(args.target)
        return 0

    if args.cmd == "version":
        print(__version__)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
