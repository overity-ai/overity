"""
Trace precipitates to their reports
===================================

**December 2026**

- Florian Dupeyron (florian.dupeyron@mugcat.fr)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from overity.errors import DatasetNotFound, ModelNotFound
from overity.exchange.integrity import file_sha256
from overity.model.report import MethodReport, MethodReportKind
from overity.model.traceability import ArtifactKey, ArtifactKind, ArtifactLinkKind
from overity.storage.local import LocalStorage

log = logging.getLogger("backend.trace")


class TraceDirection(Enum):
    """Direction of the trace matching for a report"""

    """The report's run led to generate the traced precipitate"""
    Generation = "generation"

    """The report's run used the traced precipitate"""
    Usage = "usage"


# Link kinds indicating that a run generated a precipitate, per precipitate kind
_GENERATION_LINK_KINDS = {
    ArtifactKind.Model: {ArtifactLinkKind.ModelGeneratedBy},
    ArtifactKind.Dataset: {ArtifactLinkKind.DatasetGeneratedBy},
}

# Link kinds indicating that a run used a precipitate, per precipitate kind
_USAGE_LINK_KINDS = {
    ArtifactKind.Model: {ArtifactLinkKind.ModelUse},
    ArtifactKind.Dataset: {ArtifactLinkKind.DatasetUse},
}


@dataclass
class TraceMatch:
    """A report matching a precipitate trace request"""

    """Kind of the matching report"""
    report_kind: MethodReportKind

    """Path of the report file in the program storage"""
    report_path: Path

    """The loaded report"""
    report: MethodReport

    """Directions in which this report matches the trace request"""
    directions: set[TraceDirection]

    """Sha256 hash recorded for the precipitate in the report traceability metadata"""
    sha256: str | None


@dataclass
class TraceResult:
    """Result of a precipitate trace request"""

    """Kind of the traced precipitate"""
    precipitate_kind: ArtifactKind

    """Slug of the traced precipitate"""
    precipitate_slug: str

    """Sha256 hash of the package archive currently stored in the program"""
    current_sha256: str | None

    """Reports that led to generate the precipitate, sorted chronologically"""
    generation: list[TraceMatch]

    """Reports that used the precipitate, sorted chronologically"""
    usage: list[TraceMatch]


def _package_path(storage: LocalStorage, kind: ArtifactKind, slug: str) -> Path:
    """Get the path of the stored package archive for a precipitate"""

    if kind == ArtifactKind.Model:
        return storage.model_package_path(slug)
    elif kind == ArtifactKind.Dataset:
        return storage.dataset_package_path(slug)
    else:
        raise ValueError(f"Unsupported precipitate kind: {kind!r}")


def _reports_identifiers(storage: LocalStorage, kind: MethodReportKind):
    """Get the identifiers of stored reports for a given kind

    Analysis reports are enumerated with all statuses, so that failed
    reports are also visible in the trace.
    """

    if kind == MethodReportKind.Experiment:
        return storage.experiment_runs()
    elif kind == MethodReportKind.Preparation:
        return storage.preparation_reports()
    elif kind == MethodReportKind.TrainingOptimization:
        return storage.optimization_reports()
    elif kind == MethodReportKind.Execution:
        return storage.execution_reports()
    elif kind == MethodReportKind.Analysis:
        return storage.analysis_reports(include_all=True)


def trace_precipitate(
    pdir: Path,
    precipitate_kind: ArtifactKind,
    precipitate_slug: str,
    report_kinds: set[MethodReportKind] | None = None,
    all_versions: bool = False,
) -> TraceResult:
    """Find the reports corresponding to a given precipitate

    Args:
        pdir: Path to the program folder
        precipitate_kind: Kind of precipitate to trace (Model or Dataset)
        precipitate_slug: Slug of the precipitate to trace
        report_kinds: Restrict the scan to those report kinds. Defaults to
                      all kinds defined in MethodReportKind
        all_versions: If True, do not filter out reports that correspond to
                      another version of the precipitate than the currently
                      stored one

    Returns:
        A TraceResult object with the matching reports for each direction
    """

    pdir = Path(pdir)
    log.info(
        f"Trace precipitate '{precipitate_slug}' of kind '{precipitate_kind.value}' in program {pdir}"
    )

    kinds = set(report_kinds) if report_kinds is not None else set(MethodReportKind)
    key = ArtifactKey(kind=precipitate_kind, id=precipitate_slug)

    st = LocalStorage(pdir)

    # Get the sha256 hash of the currently stored package archive
    pkg_path = _package_path(st, precipitate_kind, precipitate_slug)
    current_sha256 = None

    if pkg_path.is_file():
        current_sha256 = file_sha256(pkg_path).hexdigest()
    elif all_versions:
        log.warning(
            f"No package archive found for precipitate '{precipitate_slug}', tracing without version filter"
        )
    else:
        if precipitate_kind == ArtifactKind.Model:
            raise ModelNotFound(precipitate_slug)
        else:
            raise DatasetNotFound(precipitate_slug)

    gen_link_kinds = _GENERATION_LINK_KINDS[precipitate_kind]
    use_link_kinds = _USAGE_LINK_KINDS[precipitate_kind]

    generation_matches = []
    usage_matches = []

    for kind in sorted(kinds, key=lambda x: x.value):
        # Enumerate report identifiers for this kind. Kinds that are not yet
        # implemented in the storage layer (experiment reports for now) are
        # skipped with a warning, so that they are picked up automatically
        # once the storage layer supports them
        try:
            identifiers = _reports_identifiers(st, kind)
        except NotImplementedError:
            log.warning(
                f"Report kind '{kind.value}' is not implemented in storage, skipping"
            )
            continue

        for identifier in identifiers:
            # Load the report. A failed report is skipped with a warning, as it
            # should not prevent tracing the other reports
            try:
                report_path, report = st.report_load(kind, identifier)
            except Exception as exc:
                log.warning(
                    f"Failed to load report '{identifier}' of kind '{kind.value}': {exc!s}"
                )
                continue

            # Search the report traceability graph for links involving the
            # traced precipitate
            directions = set()

            for lk in report.traceability_graph.links:
                if key not in (lk.a, lk.b):
                    continue

                if lk.kind in gen_link_kinds:
                    directions.add(TraceDirection.Generation)
                elif lk.kind in use_link_kinds:
                    directions.add(TraceDirection.Usage)

            if not directions:
                continue

            # Version filter: only keep reports whose recorded hash for the
            # precipitate matches the currently stored package hash. Reports
            # with no recorded hash do not match
            recorded_sha256 = report.traceability_graph.metadata.get(key, {}).get(
                "sha256"
            )

            if not all_versions and recorded_sha256 != current_sha256:
                continue

            match = TraceMatch(
                report_kind=kind,
                report_path=report_path,
                report=report,
                directions=directions,
                sha256=recorded_sha256,
            )

            if TraceDirection.Generation in directions:
                generation_matches.append(match)

            if TraceDirection.Usage in directions:
                usage_matches.append(match)

    # Sort matches chronologically
    generation_matches.sort(key=lambda x: x.report.date_started)
    usage_matches.sort(key=lambda x: x.report.date_started)

    return TraceResult(
        precipitate_kind=precipitate_kind,
        precipitate_slug=precipitate_slug,
        current_sha256=current_sha256,
        generation=generation_matches,
        usage=usage_matches,
    )
