"""
Backend operations on reports
=============================

**May 2025**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

import logging
from pathlib import Path

from overity.exchange import report_json
from overity.model.report import MethodReportKind
from overity.storage.local import LocalStorage

log = logging.getLogger("backend.report")


def load(pdir: Path, kind: MethodReportKind, identifier: str):
    log.info(
        f"Load report '{identifier}' of kind '{kind.value}' from program stored at {pdir}"
    )

    st = LocalStorage(pdir)
    return st.report_load(kind, identifier)


def load_info(pdir: Path, kind: MethodReportKind, identifier: str):
    """This is a variant of the load function that should be used when requesting info for a report"""

    st = LocalStorage(pdir)
    return st.report_load(kind, identifier)


def list(pdir: Path, kind: MethodReportKind):
    log.info(f"Get list of '{kind.value}' reports for program in '{pdir}'")

    st = LocalStorage(pdir)
    return st.reports_list(kind)


def remove(pdir: Path, kind: MethodReportKind, identifier: str):
    st = LocalStorage(pdir)
    st.report_remove(kind, identifier)


def list_all_report_files(pdir: Path):
    """Get the paths of all report files stored in the program, whatever
    their kind and status

    Report kinds that are not implemented in the storage layer (experiment
    reports for now) are simply skipped, as their folder is empty.
    """

    log.info(f"Get all report files for program in '{pdir}'")

    st = LocalStorage(pdir)

    folders = (
        st.experiment_runs_folder,
        st.preparation_reports_folder,
        st.optimization_reports_folder,
        st.execution_reports_folder,
        st.analysis_reports_folder,
    )

    files = []

    for folder in folders:
        files.extend(sorted(folder.glob("*.json")))

    return files


def migrate_report_graphs(
    report_path: Path, backup: bool = False, dry_run: bool = False
) -> dict:
    """Migrate the graphs of a report file to the current plotly version format

    See `overity.exchange.report_json.migrate_report_graphs` for details.
    """

    return report_json.migrate_report_graphs(
        report_path, backup=backup, dry_run=dry_run
    )
