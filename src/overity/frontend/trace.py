"""
Trace reports linked to a precipitate
=====================================

**December 2026**

- Florian Dupeyron (florian.dupeyron@mugcat.fr)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

import json
import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path

from overity.backend import bench as b_bench
from overity.backend import program as b_program
from overity.backend import trace as b_trace
from overity.backend.trace import TraceMatch, TraceResult
from overity.frontend import types
from overity.frontend.utils.tree import tree_display
from overity.model.general_info.method import MethodKind
from overity.model.report import MethodExecutionStage, MethodExecutionStatus
from overity.model.traceability import ArtifactKind, ArtifactLinkKind

log = logging.getLogger("frontend.trace")


_METHOD_KIND_DISPLAY = {
    MethodKind.Preparation: "preparation",
    MethodKind.TrainingOptimization: "optimization",
    MethodKind.MeasurementQualification: "measurement-qualification",
    MethodKind.Analysis: "analysis",
}

_PRECIPITATE_KIND_DISPLAY = {
    ArtifactKind.Model: "model",
    ArtifactKind.Dataset: "dataset",
}

_STAGE_DISPLAY = {
    MethodExecutionStage.Preview: "Preview",
    MethodExecutionStage.Operation: "Operation",
}

_STATUS_DISPLAY = {
    MethodExecutionStatus.ExecutionSuccess: "Success",
    MethodExecutionStatus.ExecutionFailureConstraints: "Failure (constraints)",
    MethodExecutionStatus.ExecutionFailureException: "Failure (exception)",
}


def setup_parser(parser: ArgumentParser):
    subcommand = parser.add_parser(
        "trace", help="Trace reports linked to a precipitate (model or dataset)"
    )

    subcommand.add_argument(
        "precipitate_kind",
        type=types.parse_precipitate_kind,
        help="What kind of precipitate to trace (model or dataset)",
    )

    subcommand.add_argument(
        "precipitate_slug", type=str, help="Slug of the precipitate to trace"
    )

    subcommand.add_argument(
        "--usage", action="store_true", help="Show reports that use the precipitate"
    )

    subcommand.add_argument(
        "--generation",
        action="store_true",
        help="Show reports that led to generate the precipitate",
    )

    subcommand.add_argument(
        "--report-types",
        type=str,
        default=None,
        help="Comma-separated list of report kinds to trace (default: all)",
    )

    subcommand.add_argument(
        "--all-versions",
        action="store_true",
        help="Show reports for all versions of the precipitate, not only the currently stored one",
    )

    subcommand.add_argument("--json", action="store_true", help="Output result as JSON")

    return subcommand


def run(args: Namespace):
    cwd = Path.cwd()
    pdir = b_program.find_current(start_path=cwd)

    # Parse the report kinds filter
    report_kinds = None

    if args.report_types is not None:
        report_kinds = {
            types.parse_report_kind(x.strip())
            for x in args.report_types.split(",")
            if x.strip()
        }

    result = b_trace.trace_precipitate(
        pdir,
        precipitate_kind=args.precipitate_kind,
        precipitate_slug=args.precipitate_slug,
        report_kinds=report_kinds,
        all_versions=args.all_versions,
    )

    if args.json:
        print(json.dumps(_result_to_json(result), indent=2))
    else:
        _display_result(result, pdir, show_sha=args.all_versions)


def _bench_slug(report) -> str | None:
    """Get the bench slug used by a report, if any"""

    for lk in report.traceability_graph.links:
        if lk.kind == ArtifactLinkKind.BenchUse:
            return lk.b.id

    return None


def _bench_names(pdir: Path, matches: list[TraceMatch]) -> dict[str, str | None]:
    """Resolve bench display names for the benchs used by the given matches

    Returns a dict mapping bench slug to display name, or None if the bench
    informations could not be loaded
    """

    names = {}

    for m in matches:
        slug = _bench_slug(m.report)

        if slug is not None and slug not in names:
            try:
                names[slug] = b_bench.load_bench_infos(pdir, slug).display_name
            except Exception as exc:
                log.warning(f"Failed to load bench informations for '{slug}': {exc!s}")
                names[slug] = None

    return names


def _method_commit(report) -> str | None:
    """Get the recorded commit for the report's method, if any"""

    slug = report.method_info.slug

    for key, metadata in report.traceability_graph.metadata.items():
        if key.id == slug and "commit" in metadata:
            return metadata["commit"]

    return None


def _context_display(context: dict[str, str]) -> str:
    """Format a context dict for display"""

    if not context:
        return ""

    inner = ", ".join(f"{k} = {v}" for k, v in context.items())
    return f"{{{inner}}}"


def _report_item(m: TraceMatch, bench_name: str | None, show_sha: bool):
    """Build a tree item for a report match"""

    report = m.report
    method = report.method_info
    kind_display = _METHOD_KIND_DISPLAY.get(method.kind, method.kind.value)

    children: list[tuple] = []

    if report.stage is not None:
        stage = _STAGE_DISPLAY.get(report.stage, report.stage.value)
        children.append(("-", f"Stage: {stage}", ()))

    if report.status is not None:
        status = _STATUS_DISPLAY.get(report.status, report.status.value)
        children.append(("-", f"Status: {status}", ()))

    bench_slug = _bench_slug(report)
    if bench_slug is not None:
        if bench_name is not None:
            children.append(("-", f"Bench: {bench_slug} ({bench_name})", ()))
        else:
            children.append(("-", f"Bench: {bench_slug}", ()))

    method_children = [
        ("•", f"kind: {kind_display}", ()),
    ]

    commit = _method_commit(report)
    if commit is not None:
        method_children.append(("•", f"commit: {commit}", ()))

    context_str = _context_display(report.context)
    if context_str:
        method_children.append(("•", f"context: {context_str}", ()))

    children.append(
        ("-", f"Method: {method.slug} ({method.display_name})", tuple(method_children))
    )

    if show_sha:
        sha = f"{m.sha256[:12]}…" if m.sha256 is not None else "(not recorded)"
        children.append(("-", f"SHA256: {sha}", ()))

    return ("- ", f"Report: {report.uuid} ({kind_display})", tuple(children))


def _display_result(result: TraceResult, pdir: Path, show_sha: bool):
    """Display a trace result as a text tree"""

    bench_names = _bench_names(pdir, [*result.generation, *result.usage])

    def _items(matches: list[TraceMatch]):
        built = []

        for m in matches:
            slug = _bench_slug(m.report)
            name = bench_names.get(slug) if slug is not None else None
            built.append(_report_item(m, name, show_sha))

        return tuple(built)

    if result.generation:
        print(tree_display("GENERATION", _items(result.generation)), end="")

        if result.usage:
            print()

    if result.usage:
        print(tree_display("USAGE", _items(result.usage)), end="")

    if not result.generation and not result.usage:
        print(
            f"No report found for {_PRECIPITATE_KIND_DISPLAY.get(result.precipitate_kind, result.precipitate_kind.value)} '{result.precipitate_slug}'"
        )


def _match_to_json(m: TraceMatch) -> dict:
    """Convert a trace match to a JSON-serializable dict"""

    report = m.report
    method = report.method_info

    return {
        "report_id": report.uuid,
        "report_kind": m.report_kind.value,
        "date_started": report.date_started.isoformat(),
        "date_ended": report.date_ended.isoformat() if report.date_ended else None,
        "stage": report.stage.value if report.stage is not None else None,
        "status": report.status.value if report.status is not None else None,
        "method": {
            "slug": method.slug,
            "name": method.display_name,
            "kind": method.kind.value,
        },
        "bench": _bench_slug(report),
        "sha256": m.sha256,
    }


def _result_to_json(result: TraceResult) -> dict:
    """Convert a trace result to a JSON-serializable dict"""

    return {
        "precipitate": {
            "kind": _PRECIPITATE_KIND_DISPLAY.get(
                result.precipitate_kind, result.precipitate_kind.value
            ),
            "slug": result.precipitate_slug,
            "sha256": result.current_sha256,
        },
        "generation": [_match_to_json(m) for m in result.generation],
        "usage": [_match_to_json(m) for m in result.usage],
    }
