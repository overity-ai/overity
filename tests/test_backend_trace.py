"""
Unit tests for backend/trace.py
"""

from datetime import datetime as dt

import pytest

from overity.backend.trace import TraceDirection, trace_precipitate
from overity.errors import DatasetNotFound, ModelNotFound
from overity.exchange.integrity import file_sha256
from overity.exchange.report_json import to_file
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
from overity.storage.local import LocalStorage

MODEL_SLUG = "test-model"
DATASET_SLUG = "test-dataset"
METHOD_SLUG = "test-method"
OTHER_SHA = "b" * 64  # A hash that does not match any stored package
SOME_SHA = "a" * 64  # An arbitrary recorded hash


def make_method_info(slug=METHOD_SLUG, kind=MethodKind.TrainingOptimization):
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
    """Build a MethodReport with the given parameters"""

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


# Mapping from report kind to the method kind used to derive the report storage path
_METHOD_KIND_FOR_REPORT = {
    MethodReportKind.Preparation: MethodKind.Preparation,
    MethodReportKind.TrainingOptimization: MethodKind.TrainingOptimization,
    MethodReportKind.Execution: MethodKind.MeasurementQualification,
    MethodReportKind.Analysis: MethodKind.Analysis,
}


def store_report(st, report, report_kind):
    """Store a report as JSON in the program storage"""

    path = st.method_run_report_path(report.uuid, _METHOD_KIND_FOR_REPORT[report_kind])
    to_file(report, path)


def store_model_package(st, slug=MODEL_SLUG, content=b"model archive"):
    """Store a fake model package archive, return its sha256 hash"""

    path = st.model_package_path(slug)
    path.write_bytes(content)
    return file_sha256(path).hexdigest()


def store_dataset_package(st, slug=DATASET_SLUG, content=b"dataset archive"):
    """Store a fake dataset package archive, return its sha256 hash"""

    path = st.dataset_package_path(slug)
    path.write_bytes(content)
    return file_sha256(path).hexdigest()


# Mapping from run artifact kind to the corresponding report artifact kind
_REPORT_ARTIFACT_KIND = {
    ArtifactKind.OptimizationRun: ArtifactKind.OptimizationReport,
    ArtifactKind.PreparationRun: ArtifactKind.PreparationReport,
    ArtifactKind.ExecutionRun: ArtifactKind.ExecutionReport,
    ArtifactKind.AnalysisRun: ArtifactKind.AnalysisReport,
}


def graph_with(
    run_uuid,
    method_slug,
    method_artifact_kind,
    run_artifact_kind,
    precipitate_links,
    precipitate_sha=None,
    commit=None,
):
    """Build a traceability graph like the ones produced during a run

    precipitate_links is a list of (link_kind, precipitate_kind, slug) tuples
    """

    graph = ArtifactGraph.default()

    run_key = ArtifactKey(kind=run_artifact_kind, id=run_uuid)
    method_key = ArtifactKey(kind=method_artifact_kind, id=method_slug)

    graph.add(
        ArtifactLink(
            a=ArtifactKey(kind=_REPORT_ARTIFACT_KIND[run_artifact_kind], id=run_uuid),
            b=run_key,
            kind=ArtifactLinkKind.ReportFor,
        )
    )
    graph.add(ArtifactLink(a=run_key, b=method_key, kind=ArtifactLinkKind.MethodUse))

    if commit is not None:
        graph.metadata_store(method_key, "commit", commit)

    for link_kind, precipitate_kind, slug in precipitate_links:
        precipitate_key = ArtifactKey(kind=precipitate_kind, id=slug)
        graph.add(ArtifactLink(a=run_key, b=precipitate_key, kind=link_kind))

        if precipitate_sha is not None:
            graph.metadata_store(precipitate_key, "sha256", precipitate_sha)

    return graph


@pytest.fixture
def program(tmp_path):
    """Create an initialized program storage folder"""
    st = LocalStorage(tmp_path)
    st.initialize()
    return tmp_path, st


class TestTracePrecipitateGeneration:
    """Tests for the generation direction matching"""

    def test_model_generated_by_optimization_report(self, program):
        """Test that a report generating a model matches in the generation direction"""
        pdir, st = program
        current_sha = store_model_package(st)

        graph = graph_with(
            run_uuid="11111111-1111-1111-1111-111111111111",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=current_sha,
            commit="abcdef123456",
        )

        report = make_report(
            "11111111-1111-1111-1111-111111111111",
            make_method_info(),
            graph=graph,
            context={"n_estimators": "100"},
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert result.precipitate_kind == ArtifactKind.Model
        assert result.precipitate_slug == MODEL_SLUG
        assert (
            result.current_sha256
            == file_sha256(st.model_package_path(MODEL_SLUG)).hexdigest()
        )

        assert len(result.generation) == 1
        assert not result.usage

        match = result.generation[0]
        assert match.report_kind == MethodReportKind.TrainingOptimization
        assert match.report.uuid == report.uuid
        assert match.directions == {TraceDirection.Generation}
        assert match.sha256 == current_sha

    def test_dataset_generated_by_preparation_report(self, program):
        """Test that a report generating a dataset matches in the generation direction"""
        pdir, st = program
        current_sha = store_dataset_package(st)

        graph = graph_with(
            run_uuid="22222222-2222-2222-2222-222222222222",
            method_slug="prep-method",
            method_artifact_kind=ArtifactKind.PreparationMethod,
            run_artifact_kind=ArtifactKind.PreparationRun,
            precipitate_links=[
                (
                    ArtifactLinkKind.DatasetGeneratedBy,
                    ArtifactKind.Dataset,
                    DATASET_SLUG,
                )
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "22222222-2222-2222-2222-222222222222",
            make_method_info(slug="prep-method", kind=MethodKind.Preparation),
            graph=graph,
        )
        store_report(st, report, MethodReportKind.Preparation)

        result = trace_precipitate(pdir, ArtifactKind.Dataset, DATASET_SLUG)

        assert len(result.generation) == 1
        assert not result.usage
        assert result.generation[0].report_kind == MethodReportKind.Preparation

    def test_model_use_link_is_not_a_generation_match(self, program):
        """Test that a ModelUse link does not match the generation direction"""
        pdir, st = program
        current_sha = store_model_package(st)

        graph = graph_with(
            run_uuid="33333333-3333-3333-3333-333333333333",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelUse, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "33333333-3333-3333-3333-333333333333", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert len(result.usage) == 1


class TestTracePrecipitateUsage:
    """Tests for the usage direction matching"""

    def test_model_used_by_execution_report(self, program):
        """Test that a report using a model matches in the usage direction"""
        pdir, st = program
        current_sha = store_model_package(st)

        graph = graph_with(
            run_uuid="44444444-4444-4444-4444-444444444444",
            method_slug="mq-method",
            method_artifact_kind=ArtifactKind.MeasurementQualificationMethod,
            run_artifact_kind=ArtifactKind.ExecutionRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelUse, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "44444444-4444-4444-4444-444444444444",
            make_method_info(
                slug="mq-method", kind=MethodKind.MeasurementQualification
            ),
            graph=graph,
        )

        # Add bench use link, as in measurement qualification runs
        report.traceability_graph.add(
            ArtifactLink(
                a=ArtifactKey(kind=ArtifactKind.ExecutionRun, id=report.uuid),
                b=ArtifactKey(kind=ArtifactKind.BenchInstanciation, id="my_bench"),
                kind=ArtifactLinkKind.BenchUse,
            )
        )

        store_report(st, report, MethodReportKind.Execution)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert len(result.usage) == 1
        assert result.usage[0].report_kind == MethodReportKind.Execution

    def test_dataset_used_by_analysis_report(self, program):
        """Test that an analysis report using a dataset matches in the usage direction"""
        pdir, st = program
        current_sha = store_dataset_package(st)

        graph = graph_with(
            run_uuid="55555555-5555-5555-5555-555555555555",
            method_slug="analysis-method",
            method_artifact_kind=ArtifactKind.AnalysisMethod,
            run_artifact_kind=ArtifactKind.AnalysisRun,
            precipitate_links=[
                (ArtifactLinkKind.DatasetUse, ArtifactKind.Dataset, DATASET_SLUG)
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "55555555-5555-5555-5555-555555555555",
            make_method_info(slug="analysis-method", kind=MethodKind.Analysis),
            graph=graph,
        )
        store_report(st, report, MethodReportKind.Analysis)

        result = trace_precipitate(pdir, ArtifactKind.Dataset, DATASET_SLUG)

        assert not result.generation
        assert len(result.usage) == 1

    def test_report_with_no_matching_link_is_ignored(self, program):
        """Test that reports without links to the precipitate are ignored"""
        pdir, st = program
        store_model_package(st)

        graph = graph_with(
            run_uuid="66666666-6666-6666-6666-666666666666",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[],
        )

        report = make_report(
            "66666666-6666-6666-6666-666666666666", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert not result.usage

    def test_link_to_other_precipitate_is_ignored(self, program):
        """Test that links involving another precipitate slug are ignored"""
        pdir, st = program
        store_model_package(st)

        graph = graph_with(
            run_uuid="77777777-7777-7777-7777-777777777777",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, "other-model")
            ],
            precipitate_sha=SOME_SHA,
        )

        report = make_report(
            "77777777-7777-7777-7777-777777777777", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert not result.usage


class TestTracePrecipitateVersionFilter:
    """Tests for the version filter behaviour"""

    def test_report_with_other_hash_is_excluded_by_default(self, program):
        """Test that a report for another version of the precipitate is excluded by default"""
        pdir, st = program
        store_model_package(st)

        graph = graph_with(
            run_uuid="88888888-8888-8888-8888-888888888888",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=OTHER_SHA,
        )

        report = make_report(
            "88888888-8888-8888-8888-888888888888", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert not result.usage

    def test_report_with_other_hash_is_included_with_all_versions(self, program):
        """Test that a report for another version is included with all_versions"""
        pdir, st = program
        store_model_package(st)

        graph = graph_with(
            run_uuid="88888888-8888-8888-8888-888888888888",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=OTHER_SHA,
        )

        report = make_report(
            "88888888-8888-8888-8888-888888888888", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(
            pdir, ArtifactKind.Model, MODEL_SLUG, all_versions=True
        )

        assert len(result.generation) == 1
        assert result.generation[0].sha256 == OTHER_SHA

    def test_report_without_hash_is_excluded_by_default(self, program):
        """Test that a report with no recorded hash is excluded by default"""
        pdir, st = program
        store_model_package(st)

        graph = graph_with(
            run_uuid="99999999-9999-9999-9999-999999999999",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=None,
        )

        report = make_report(
            "99999999-9999-9999-9999-999999999999", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)
        assert not result.generation

        result = trace_precipitate(
            pdir, ArtifactKind.Model, MODEL_SLUG, all_versions=True
        )
        assert len(result.generation) == 1
        assert result.generation[0].sha256 is None


class TestTracePrecipitateScan:
    """Tests for the report kinds scanning behaviour"""

    def test_report_kinds_filter(self, program):
        """Test that only requested report kinds are scanned"""
        pdir, st = program
        current_sha = store_model_package(st)

        # An optimization report generating the model
        graph_topt = graph_with(
            run_uuid="aaaaaaaa-1111-1111-1111-111111111111",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=current_sha,
        )
        report_topt = make_report(
            "aaaaaaaa-1111-1111-1111-111111111111", make_method_info(), graph=graph_topt
        )
        store_report(st, report_topt, MethodReportKind.TrainingOptimization)

        # An execution report using the model
        graph_exec = graph_with(
            run_uuid="aaaaaaaa-2222-2222-2222-222222222222",
            method_slug="mq-method",
            method_artifact_kind=ArtifactKind.MeasurementQualificationMethod,
            run_artifact_kind=ArtifactKind.ExecutionRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelUse, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=current_sha,
        )
        report_exec = make_report(
            "aaaaaaaa-2222-2222-2222-222222222222",
            make_method_info(
                slug="mq-method", kind=MethodKind.MeasurementQualification
            ),
            graph=graph_exec,
        )
        store_report(st, report_exec, MethodReportKind.Execution)

        result = trace_precipitate(
            pdir,
            ArtifactKind.Model,
            MODEL_SLUG,
            report_kinds={MethodReportKind.TrainingOptimization},
        )

        assert len(result.generation) == 1
        assert not result.usage

    def test_experiment_kind_is_skipped(self, program):
        """Test that unimplemented report kinds are skipped instead of failing"""
        pdir, st = program
        store_model_package(st)

        result = trace_precipitate(
            pdir,
            ArtifactKind.Model,
            MODEL_SLUG,
            report_kinds={MethodReportKind.Experiment},
        )

        assert not result.generation
        assert not result.usage

    def test_failed_analysis_reports_are_scanned(self, program):
        """Test that failed analysis reports are visible in the trace"""
        pdir, st = program
        current_sha = store_dataset_package(st)

        graph = graph_with(
            run_uuid="bbbbbbbb-1111-1111-1111-111111111111",
            method_slug="analysis-method",
            method_artifact_kind=ArtifactKind.AnalysisMethod,
            run_artifact_kind=ArtifactKind.AnalysisRun,
            precipitate_links=[
                (ArtifactLinkKind.DatasetUse, ArtifactKind.Dataset, DATASET_SLUG)
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "bbbbbbbb-1111-1111-1111-111111111111",
            make_method_info(slug="analysis-method", kind=MethodKind.Analysis),
            graph=graph,
            status=MethodExecutionStatus.ExecutionFailureException,
        )
        store_report(st, report, MethodReportKind.Analysis)

        result = trace_precipitate(pdir, ArtifactKind.Dataset, DATASET_SLUG)

        assert len(result.usage) == 1

    def test_corrupt_report_is_skipped(self, program):
        """Test that a corrupt report file does not break the scan"""
        pdir, st = program
        store_model_package(st)

        # Write a corrupt report file
        (
            st.optimization_reports_folder / "cccccccc-1111-1111-1111-111111111111.json"
        ).write_text("not json content")

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert not result.generation
        assert not result.usage


class TestTracePrecipitateResults:
    """Tests for the result structure of the trace"""

    def test_matches_are_sorted_chronologically(self, program):
        """Test that matches are sorted by report start date"""
        pdir, st = program
        current_sha = store_model_package(st)

        for i, date in enumerate([dt(2026, 3, 1), dt(2026, 1, 1), dt(2026, 2, 1)]):
            uuid = f"dddddddd-000{i}-1111-1111-111111111111"
            graph = graph_with(
                run_uuid=uuid,
                method_slug=METHOD_SLUG,
                method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
                run_artifact_kind=ArtifactKind.OptimizationRun,
                precipitate_links=[
                    (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
                ],
                precipitate_sha=current_sha,
            )
            report = make_report(
                uuid, make_method_info(), graph=graph, date_started=date
            )
            store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        dates = [m.report.date_started for m in result.generation]
        assert dates == [dt(2026, 1, 1), dt(2026, 2, 1), dt(2026, 3, 1)]

    def test_report_matching_both_directions(self, program):
        """Test that a report using and generating the same slug appears in both directions"""
        pdir, st = program
        current_sha = store_model_package(st)

        graph = graph_with(
            run_uuid="eeeeeeee-1111-1111-1111-111111111111",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelUse, ArtifactKind.Model, MODEL_SLUG),
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG),
            ],
            precipitate_sha=current_sha,
        )

        report = make_report(
            "eeeeeeee-1111-1111-1111-111111111111", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        assert len(result.generation) == 1
        assert len(result.usage) == 1
        assert result.generation[0].directions == {
            TraceDirection.Generation,
            TraceDirection.Usage,
        }

    def test_missing_package_raises_by_default(self, program):
        """Test that tracing a precipitate with no stored package raises an error"""
        pdir, _ = program

        with pytest.raises(ModelNotFound):
            trace_precipitate(pdir, ArtifactKind.Model, MODEL_SLUG)

        with pytest.raises(DatasetNotFound):
            trace_precipitate(pdir, ArtifactKind.Dataset, DATASET_SLUG)

    def test_missing_package_with_all_versions(self, program):
        """Test that tracing with all_versions works without a stored package"""
        pdir, st = program

        graph = graph_with(
            run_uuid="ffffffff-1111-1111-1111-111111111111",
            method_slug=METHOD_SLUG,
            method_artifact_kind=ArtifactKind.TrainingOptimizationMethod,
            run_artifact_kind=ArtifactKind.OptimizationRun,
            precipitate_links=[
                (ArtifactLinkKind.ModelGeneratedBy, ArtifactKind.Model, MODEL_SLUG)
            ],
            precipitate_sha=SOME_SHA,
        )

        report = make_report(
            "ffffffff-1111-1111-1111-111111111111", make_method_info(), graph=graph
        )
        store_report(st, report, MethodReportKind.TrainingOptimization)

        result = trace_precipitate(
            pdir, ArtifactKind.Model, MODEL_SLUG, all_versions=True
        )

        assert result.current_sha256 is None
        assert len(result.generation) == 1

    def test_unsupported_precipitate_kind(self, program):
        """Test that an unsupported precipitate kind raises a ValueError"""
        pdir, _ = program

        with pytest.raises(ValueError):
            trace_precipitate(pdir, ArtifactKind.InferenceAgent, "some-agent")
