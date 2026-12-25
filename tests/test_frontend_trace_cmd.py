"""
Unit tests for frontend/trace.py
"""

import argparse
import json
from datetime import datetime as dt
from pathlib import Path

import pytest

from overity.backend.trace import TraceDirection, TraceMatch, TraceResult
from overity.frontend import trace as f_trace
from overity.model.general_info.method import MethodInfo, MethodKind
from overity.model.report import (
    MethodExecutionStage,
    MethodExecutionStatus,
    MethodReport,
    MethodReportKind,
)
from overity.model.traceability import (
    ArtifactGraph,
    ArtifactKey,
    ArtifactKind,
    ArtifactLink,
    ArtifactLinkKind,
)


def make_method_info(slug="test-method", kind=MethodKind.TrainingOptimization):
    return MethodInfo(
        slug=slug,
        kind=kind,
        display_name=f"Method {slug}",
        authors=[],
        metadata={},
        description=None,
        path=None,
    )


def make_report(
    uuid,
    method_info,
    graph=None,
    stage=MethodExecutionStage.Operation,
    status=MethodExecutionStatus.ExecutionSuccess,
    date_started=None,
    context=None,
):
    report = MethodReport.default(
        uuid=uuid,
        program="test-program",
        stage=stage,
        method_info=method_info,
        date_started=date_started or dt(2026, 1, 1, 12, 0, 0),
    )
    report.status = status

    if context is not None:
        report.context = context

    if graph is not None:
        report.traceability_graph = graph

    return report


def make_match(
    uuid="11111111-1111-1111-1111-111111111111",
    report_kind=MethodReportKind.TrainingOptimization,
    method_kind=MethodKind.TrainingOptimization,
    graph=None,
    context=None,
    sha256="a" * 64,
    directions=None,
):
    """Build a TraceMatch with a report resembling a run report"""

    if graph is None:
        graph = ArtifactGraph.default()
        graph.add(
            ArtifactLink(
                a=ArtifactKey(kind=ArtifactKind.OptimizationRun, id=uuid),
                b=ArtifactKey(
                    kind=ArtifactKind.TrainingOptimizationMethod, id="test-method"
                ),
                kind=ArtifactLinkKind.MethodUse,
            )
        )
        graph.metadata_store(
            ArtifactKey(kind=ArtifactKind.TrainingOptimizationMethod, id="test-method"),
            "commit",
            "abcdef1234567890",
        )

    report = make_report(
        uuid, make_method_info(kind=method_kind), graph=graph, context=context
    )

    return TraceMatch(
        report_kind=report_kind,
        report_path=Path(f"/tmp/fake/{uuid}.json"),
        report=report,
        directions=directions or {TraceDirection.Generation},
        sha256=sha256,
    )


def make_result(generation=None, usage=None, kind=ArtifactKind.Model, sha256="a" * 64):
    return TraceResult(
        precipitate_kind=kind,
        precipitate_slug="test-precipitate",
        current_sha256=sha256,
        generation=generation or [],
        usage=usage or [],
    )


class TestSetupParser:
    """Tests for the trace command argument parser"""

    def test_parse_minimal_arguments(self):
        """Test parsing the command with only positional arguments"""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="cmdgroup")
        f_trace.setup_parser(subparsers)

        args = parser.parse_args(["trace", "model", "my-model"])

        assert args.precipitate_kind == ArtifactKind.Model
        assert args.precipitate_slug == "my-model"
        assert args.usage is False
        assert args.generation is False
        assert args.report_types is None
        assert args.all_versions is False
        assert args.json is False

    def test_parse_dataset_kind(self):
        """Test parsing the dataset precipitate kind"""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="cmdgroup")
        f_trace.setup_parser(subparsers)

        args = parser.parse_args(["trace", "dataset", "my-dataset", "--usage"])

        assert args.precipitate_kind == ArtifactKind.Dataset
        assert args.usage is True

    def test_parse_all_options(self):
        """Test parsing the command with all options"""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="cmdgroup")
        f_trace.setup_parser(subparsers)

        args = parser.parse_args(
            [
                "trace",
                "model",
                "my-model",
                "--generation",
                "--report-types",
                "execution,analysis",
                "--all-versions",
                "--json",
            ]
        )

        assert args.generation is True
        assert args.report_types == "execution,analysis"
        assert args.all_versions is True
        assert args.json is True

    def test_invalid_precipitate_kind(self):
        """Test that an invalid precipitate kind is rejected"""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="cmdgroup")
        f_trace.setup_parser(subparsers)

        with pytest.raises(SystemExit):
            parser.parse_args(["trace", "wrong", "my-model"])


class TestReportItem:
    """Tests for the tree item built for a report match"""

    def test_item_structure(self):
        """Test the structure of a report tree item"""
        m = make_match(context={"n_estimators": "100"})
        item = f_trace._report_item(m, bench_name=None, show_sha=False)

        spec, txt, children = item

        assert spec == "- "
        assert txt == f"Report: {m.report.uuid} (optimization)"

        texts = [c[1] for c in children]
        assert "Stage: Operation" in texts
        assert "Status: Success" in texts
        assert "Method: test-method (Method test-method)" in texts
        assert not any(x.startswith("Bench:") for x in texts)
        assert not any(x.startswith("SHA256:") for x in texts)

        # Method children contain the bullet items
        method_item = next(c for c in children if c[1].startswith("Method:"))
        bullet_texts = [b[1] for b in method_item[2]]
        assert "kind: optimization" in bullet_texts
        assert "commit: abcdef1234567890" in bullet_texts
        assert "context: {n_estimators = 100}" in bullet_texts

    def test_item_with_bench(self):
        """Test that bench information is displayed when present"""
        graph = ArtifactGraph.default()
        graph.add(
            ArtifactLink(
                a=ArtifactKey(kind=ArtifactKind.ExecutionRun, id="some-run"),
                b=ArtifactKey(kind=ArtifactKind.BenchInstanciation, id="my_bench"),
                kind=ArtifactLinkKind.BenchUse,
            )
        )

        m = make_match(
            uuid="22222222-2222-2222-2222-222222222222",
            report_kind=MethodReportKind.Execution,
            method_kind=MethodKind.MeasurementQualification,
            graph=graph,
        )

        item = f_trace._report_item(m, bench_name="My bench", show_sha=False)
        texts = [c[1] for c in item[2]]

        assert "Bench: my_bench (My bench)" in texts
        assert (
            "Report: 22222222-2222-2222-2222-222222222222 (measurement-qualification)"
            == item[1]
        )

    def test_item_with_sha_display(self):
        """Test that the recorded hash is displayed on request"""
        m = make_match(sha256="a" * 64)
        item = f_trace._report_item(m, bench_name=None, show_sha=True)

        texts = [c[1] for c in item[2]]
        assert "SHA256: aaaaaaaaaaaa…" in texts

    def test_item_without_hash(self):
        """Test hash display for a report with no recorded hash"""
        m = make_match(sha256=None)
        item = f_trace._report_item(m, bench_name=None, show_sha=True)

        texts = [c[1] for c in item[2]]
        assert "SHA256: (not recorded)" in texts

    def test_item_failed_status(self):
        """Test the display of a failed report status"""
        m = make_match()
        m.report.status = MethodExecutionStatus.ExecutionFailureException

        item = f_trace._report_item(m, bench_name=None, show_sha=False)
        texts = [c[1] for c in item[2]]

        assert "Status: Failure (exception)" in texts


class TestDisplayResult:
    """Tests for the text output of a trace result"""

    def test_display_generation_and_usage(self, capsys):
        """Test that generation and usage sections are displayed"""
        result = make_result(
            generation=[make_match(uuid="11111111-1111-1111-1111-111111111111")],
            usage=[make_match(uuid="22222222-2222-2222-2222-222222222222")],
        )

        f_trace._display_result(result, Path("/tmp/fake"), show_sha=False)
        out = capsys.readouterr().out

        assert "GENERATION" in out
        assert "USAGE" in out
        assert "Report: 11111111-1111-1111-1111-111111111111" in out
        assert "Report: 22222222-2222-2222-2222-222222222222" in out

    def test_display_empty_result(self, capsys):
        """Test the message displayed when no report matches"""
        result = make_result()

        f_trace._display_result(result, Path("/tmp/fake"), show_sha=False)
        out = capsys.readouterr().out

        assert "No report found" in out

    def test_display_with_bench_name_lookup(self, capsys, monkeypatch):
        """Test that bench display names are looked up in the program"""

        class FakeBenchInfo:
            display_name = "My bench display name"

        def fake_load_bench_infos(pdir, slug):
            return FakeBenchInfo()

        monkeypatch.setattr(f_trace.b_bench, "load_bench_infos", fake_load_bench_infos)

        graph = ArtifactGraph.default()
        graph.add(
            ArtifactLink(
                a=ArtifactKey(kind=ArtifactKind.ExecutionRun, id="some-run"),
                b=ArtifactKey(kind=ArtifactKind.BenchInstanciation, id="my_bench"),
                kind=ArtifactLinkKind.BenchUse,
            )
        )

        result = make_result(
            usage=[
                make_match(
                    uuid="33333333-3333-3333-3333-333333333333",
                    report_kind=MethodReportKind.Execution,
                    method_kind=MethodKind.MeasurementQualification,
                    graph=graph,
                    directions={TraceDirection.Usage},
                )
            ]
        )

        f_trace._display_result(result, Path("/tmp/fake"), show_sha=False)
        out = capsys.readouterr().out

        assert "Bench: my_bench (My bench display name)" in out

    def test_display_with_missing_bench(self, capsys, monkeypatch):
        """Test that a bench that cannot be loaded falls back to the slug"""

        def fake_load_bench_infos(pdir, slug):
            raise FileNotFoundError(slug)

        monkeypatch.setattr(f_trace.b_bench, "load_bench_infos", fake_load_bench_infos)

        graph = ArtifactGraph.default()
        graph.add(
            ArtifactLink(
                a=ArtifactKey(kind=ArtifactKind.ExecutionRun, id="some-run"),
                b=ArtifactKey(kind=ArtifactKind.BenchInstanciation, id="gone_bench"),
                kind=ArtifactLinkKind.BenchUse,
            )
        )

        result = make_result(
            usage=[
                make_match(
                    uuid="44444444-4444-4444-4444-444444444444",
                    report_kind=MethodReportKind.Execution,
                    method_kind=MethodKind.MeasurementQualification,
                    graph=graph,
                    directions={TraceDirection.Usage},
                )
            ]
        )

        f_trace._display_result(result, Path("/tmp/fake"), show_sha=False)
        out = capsys.readouterr().out

        assert "Bench: gone_bench" in out


class TestResultToJson:
    """Tests for the JSON output of a trace result"""

    def test_json_structure(self):
        """Test the JSON structure of a trace result"""
        result = make_result(
            generation=[make_match(uuid="11111111-1111-1111-1111-111111111111")],
            usage=[make_match(uuid="22222222-2222-2222-2222-222222222222")],
        )

        data = f_trace._result_to_json(result)

        assert data["precipitate"] == {
            "kind": "model",
            "slug": "test-precipitate",
            "sha256": "a" * 64,
        }

        assert len(data["generation"]) == 1
        assert len(data["usage"]) == 1

        entry = data["generation"][0]
        assert entry["report_id"] == "11111111-1111-1111-1111-111111111111"
        assert entry["report_kind"] == "training_optimization"
        assert entry["stage"] == "operation"
        assert entry["status"] == "execution_success"
        assert entry["method"] == {
            "slug": "test-method",
            "name": "Method test-method",
            "kind": "training_optimization",
        }
        assert entry["bench"] is None
        assert entry["sha256"] == "a" * 64
        assert entry["date_started"] == "2026-01-01T12:00:00"

    def test_json_is_serializable(self):
        """Test that the result can be serialized to JSON"""
        result = make_result(
            generation=[make_match()],
            usage=[make_match(sha256=None)],
        )

        encoded = json.dumps(f_trace._result_to_json(result))
        assert isinstance(encoded, str)

    def test_json_empty_result(self):
        """Test the JSON structure for an empty result"""
        data = f_trace._result_to_json(make_result())

        assert data["generation"] == []
        assert data["usage"] == []
