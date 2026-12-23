"""
Command to view a model with the netron visualizer
==================================================

**December 2026**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

import logging
import sys
import tempfile
import traceback
from argparse import ArgumentParser, Namespace
from pathlib import Path

from overity.backend import model as b_model
from overity.backend import program as b_program
from overity.errors import ModelNotFound, ProgramNotFound

log = logging.getLogger("frontend.model.view_cmd")


def setup_parser(parser: ArgumentParser):
    subcommand = parser.add_parser(
        "view", aliases=["v"], help="View a model with the netron visualizer"
    )
    subcommand.add_argument("slug", type=str, help="Slug of the model to view")

    return subcommand


def run(args: Namespace):
    cwd = Path.cwd()

    try:
        # Netron is an optional dependency, it is imported lazily so that
        # the whole CLI keeps working when it is not installed. Fail early
        # with an explicit message if it is missing.
        try:
            import netron
        except ImportError:
            log.error(
                "The 'netron' package is required to view models but is not installed"
            )
            print(
                "Please install the netron extra, e.g.: pip install 'overity[netron]'"
            )
            sys.exit(1)

        pdir = b_program.find_current(start_path=cwd)

        # Extract the model file from the stored archive in a temporary
        # folder, as netron requires a standalone model file
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata, model_path = b_model.model_file_extract(
                pdir, args.slug, Path(tmpdir)
            )

            print()
            print(f"Viewing model {metadata.name!s} with netron")
            print("Press [Ctrl+C] to exit")
            print()

            netron.start(str(model_path))
            netron.wait()

    except ProgramNotFound:
        log.exception("Program not found")
        log.debug(traceback.format_exc())
    except ModelNotFound:
        log.exception(f"Model {args.slug!s} not found")
        log.debug(traceback.format_exc())
