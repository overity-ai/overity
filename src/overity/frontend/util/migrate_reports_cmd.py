"""
Migrate report graphs to the current plotly version format
==========================================================

**December 2026**

- Florian Dupeyron (florian.dupeyron@mugcat.fr)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path

from overity.backend import program as b_program
from overity.backend import report as b_report

log = logging.getLogger("frontend.util.migrate_reports")


def setup_parser(parser: ArgumentParser):
    subcommand = parser.add_parser(
        "migrate-reports",
        help="Migrate report graph data to the current plotly version format",
        description=(
            "Rewrite the graph data of stored reports, so that figures created"
            " with an older plotly version can be loaded with the current one."
            " Graphs that still fail to load after migration are left untouched."
        ),
    )

    subcommand.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Do not modify any file, only show what would be migrated",
    )

    subcommand.add_argument(
        "--backup",
        action="store_true",
        help="Write a backup of each modified report file as '<report>.json.bak'",
    )

    return subcommand


def run(args: Namespace):
    cwd = Path.cwd()
    pdir = b_program.find_current(start_path=cwd)

    log.info(f"Migrate report graphs in program {pdir!s}")

    files = b_report.list_all_report_files(pdir)

    n_migrated_graphs = 0
    n_failed_graphs = 0
    n_migrated_reports = 0

    for path in files:
        stats = b_report.migrate_report_graphs(
            path, backup=args.backup, dry_run=args.dry_run
        )

        n_migrated_graphs += stats["migrated"]
        n_failed_graphs += stats["failed"]

        if stats["changed"] or stats["failed"]:
            if args.dry_run:
                action = "would migrate"
            else:
                action = "migrated"

            line = f"{path.relative_to(pdir)}: {action} {stats['migrated']}/{stats['graphs']} graph(s)"

            if stats["failed"]:
                line += f", {stats['failed']} graph(s) still failing"

            print(line)

        if stats["changed"]:
            n_migrated_reports += 1

    print(
        f"Summary: {len(files)} report(s) scanned, {n_migrated_reports} migrated"
        f" ({n_migrated_graphs} graph(s)), {n_failed_graphs} graph(s) still failing"
    )

    if args.dry_run:
        print("Dry run: no file was modified")
