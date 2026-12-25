"""
Overity.ai frontend utility commands
====================================

**December 2026**

- Florian Dupeyron (florian.dupeyron@mugcat.fr)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

from argparse import ArgumentParser, Namespace

from overity.frontend.util import migrate_reports_cmd

CLI_SUBCOMMANDS = {migrate_reports_cmd}


def setup_parser(parser: ArgumentParser):
    subcommand = parser.add_parser("util", help="Utility commands")
    subparsers = subcommand.add_subparsers(dest="util_subcommand")

    for cmd in CLI_SUBCOMMANDS:
        subp = cmd.setup_parser(subparsers)
        subp.set_defaults(util_subcommand_clbk=cmd)

    return subcommand


def run(args: Namespace):
    if hasattr(args, "util_subcommand_clbk"):
        args.util_subcommand_clbk.run(args)
