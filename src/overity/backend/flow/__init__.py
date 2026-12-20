"""
Overity.ai Method flow management
=================================

**April 2025**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

from __future__ import annotations

import atexit
import logging
import sys
import tempfile
import traceback
from contextlib import contextmanager
from datetime import datetime as dt
from functools import partial
from pathlib import Path

import pandas as pd
import plotly.tools as pl_tools
from matplotlib.figure import Figure as MplFigure
from plotly.graph_objects import Figure as PlotlyFigure

from overity.backend import bench as b_bench
from overity.backend import program
from overity.backend.flow import environment as b_env
from overity.backend.flow.arguments import ArgumentParser
from overity.backend.flow.ctx import FlowCtx, RunMode
from overity.errors import (
    DuplicateFigureError,
    InvalidEpochValue,
    NotInDMQError,
    UnidentifiedMethodError,
    UninitAPIError,
    VersioningInconsistencyError,
)
from overity.exchange import report_json
from overity.exchange.method_common import file_ipynb, file_py
from overity.exchange.model_package_v1 import attachment as exch_attachment
from overity.model.dataset.metadata import (
    DatasetAuthor,
    DatasetMaintainer,
    DatasetMetadata,
)
from overity.model.dataset.package import DatasetPackageInfo
from overity.model.general_info.method import MethodKind
from overity.model.ml_model.metadata import (
    MLModelAuthor,
    MLModelMaintainer,
    MLModelMetadata,
)
from overity.model.ml_model.package import MLModelPackage
from overity.model.report import (
    MethodExecutionStage,
    MethodExecutionStatus,
    MethodReport,
    MethodReportKind,
)
from overity.model.report.metrics import (
    LinRangeValue,
    LinScaleValue,
    Metric,
    PercentageValue,
    SimpleValue,
)
from overity.model.report.table import Table
from overity.model.traceability import (
    ArtifactKey,
    ArtifactKind,
    ArtifactLink,
    ArtifactLinkKind,
)
from overity.model.versioning import VersioningStatus
from overity.storage.local import LocalStorage

log = logging.getLogger("backend.flow")


class LogArrayHandler(logging.Handler):
    def __init__(self, report: MethodReport):
        super().__init__()

        self.report = report

    def emit(self, record):
        self.report.log_add(
            tstamp=dt.now(),
            severity=record.levelname,
            source=f"{record.filename}:{record.lineno}",
            message=record.getMessage(),
        )


class LoggerWriter:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level

    def write(self, message):
        message = message.strip()

        # Remove any trailing newlines to avoid empty log entries
        if message not in ["", "^"]:
            self.logger.log(self.level, message.strip())

    def flush(self):
        # Flush method is required but can be a no-op
        pass

    def isatty(self):
        # Replacing sys.stdout/sys.stderr with a LoggerWriter breaks libraries
        # checking for a terminal (e.g. tqdm, click, colorama). Report that
        # this writer is never a tty.
        return False


class ModelPackageBuilder:
    def __init__(
        self,
        slug: str,
        tmpdir: Path | str,
        exchange_format: str,
        version: str,
        target: str = "agnostic",
    ):
        self.slug = slug
        self.version = version
        self.tmpdir = Path(tmpdir)
        self.exchange_format = exchange_format
        self.target = target

        self.authors = []
        self.maintainers = []
        self.attachments = []

        self.model_file = self.tmpdir / f"model.{exchange_format}"
        self.attachments_dir = self.tmpdir / "attachments"
        self.inference_example_dir = self.tmpdir / "inference-example"

    # ----------------------------- Initialization

    def folders_create(self):
        self.attachments_dir.mkdir(parents=True)
        self.inference_example_dir.mkdir(parents=True)

    # ----------------------------- Metadata tools

    def author_add(self, name: str, email: str, contribution: str | None = None):
        self.authors.append(
            MLModelAuthor(name=name, email=email, contribution=contribution)
        )

    def maintainer_add(self, name: str, email: str):
        self.maintainers.append(
            MLModelMaintainer(
                name=name,
                email=email,
            )
        )

    # ----------------------------- Attachments tools

    def attachment_add(self, filename: str, description: str | None = None) -> Path:
        # TODO # Check to avoid slashes in file name?

        attachment_path = self.attachments_dir / filename
        self.attachments.append((attachment_path, description))

        return attachment_path

    # ----------------------------- Build model package info

    def pkginfo(self):
        # Generate metadata for attachments
        att_meta = [
            exch_attachment.meta_from_file(att_path, description=att_desc)
            for att_path, att_desc in self.attachments
        ]

        # Create MLModelPackage object
        return MLModelPackage(
            metadata=MLModelMetadata(
                name=self.slug,
                version=self.version,
                authors=[
                    a for a in self.authors
                ],  # The list generator is used to copy the list and avoid a flaky reference
                maintainers=[
                    m for m in self.maintainers
                ],  # The list generator is used to copy the list and avoid a flaky reference
                target=self.target,
                exchange_format=self.exchange_format,
                model_file=f"model.{self.exchange_format}",
                attachments=att_meta,
            ),
            model_file_path=self.model_file,
            example_implementation_path=self.inference_example_dir,
            attachments_files=[att_path for att_path, _ in self.attachments],
        )


def _api_guard(fkt):
    def call(ctx, *args, **kwargs):
        if not ctx.init_ok:
            raise UninitAPIError()
        else:
            return fkt(ctx, *args, **kwargs)

    return call


def _dmq_guard(fkt):
    def call(ctx, *args, **kwargs):
        if not ctx.method_kind == MethodKind.MeasurementQualification:
            raise NotInDMQError()
        else:
            return fkt(ctx, *args, **kwargs)

    return call


def _is_help_requested() -> bool:
    """Check if --help or -h is in sys.argv."""
    return "--help" in sys.argv or "-h" in sys.argv


def init(ctx: FlowCtx, method_path: Path, run_mode: RunMode):
    log.info(f"Initialize API for method {method_path}")
    date_started = dt.now()

    # Set run mode
    ctx.run_mode = run_mode
    log.info(f"Running in mode: {run_mode}")

    # Check if help is requested - if so, skip report creation
    ctx.help_mode = _is_help_requested()
    if ctx.help_mode:
        log.info("Help mode detected - skipping report creation")

    # Detect execution stage
    ctx.stage = b_env.execution_stage()
    log.info(f"Running in stage: {ctx.stage}")

    # Get current programme
    ctx.pdir = program.find_current(start_path=method_path.parent)
    log.info(f"Programme directory: {ctx.pdir}")
    ctx.pinfo = program.infos(ctx.pdir)
    log.info(f"Programme slug: {ctx.pinfo.slug}")
    log.info(f"Programme name: {ctx.pinfo.display_name}")

    # Init local storage
    ctx.storage = LocalStorage(ctx.pdir)
    ctx.storage.initialize()  # Ensure all folders exist!

    # Identify method slug and kind
    ctx.method_path = method_path
    ctx.method_slug = ctx.storage.identify_method_slug(method_path)
    ctx.method_kind = ctx.storage.identify_method_kind(method_path)

    # Read method information
    ctx.method_info = method_info_get(ctx)  # Read method information from file

    log.info(f"Method identification: {ctx.method_slug} ({ctx.method_kind.value})")

    # In help mode, skip all report creation and related initialization
    # Just do minimal setup needed for argument parsing to work
    if not ctx.help_mode:
        # Initialize report and environment information
        ctx.report = MethodReport.default(
            uuid=ctx.storage.method_report_uuid_get(ctx.method_kind),
            program=ctx.pinfo.slug,
            method_info=ctx.method_info,
            date_started=date_started,
            stage=ctx.stage,
        )

        ctx.report.environment = {
            "installed_packages": b_env.installed_packages(),
            **b_env.platform_info(),
        }

        # Add lib folder to python path
        log.info(f"Add lib folder to python path: {ctx.storage.lib()}")
        sys.path.append(str(ctx.storage.lib()))

        # Get versioning status and information for ingredients
        log.info("Get versioning status and information for ingredients")
        ingredients_version_status = ctx.storage.ingredients_version_status()
        ingredients_version_info = (
            ctx.storage.ingredients_version_info()
            if ingredients_version_status != VersioningStatus.NotVersioned
            else None
        )

        catalyst_version_status = ctx.storage.catalyst_version_status()
        catalyst_version_info = (
            ctx.storage.catalyst_version_info()
            if catalyst_version_status != VersioningStatus.NotVersioned
            else None
        )

        log.info(
            f"-> Ingredients versioning status: {ingredients_version_status.value}"
        )
        log.info(f"-> Ingredients versioning info: {ingredients_version_info!r}")
        log.info(f"-> Catalyst versioning status: {catalyst_version_status.value}")
        log.info(f"-> Catalyst versioning info: {catalyst_version_info!r}")

        if ctx.stage == MethodExecutionStage.Operation:
            if ingredients_version_status != VersioningStatus.Clean:
                raise VersioningInconsistencyError()

        else:
            if ingredients_version_status != VersioningStatus.Clean:
                log.warning(
                    f"Versioning of the ingredients folder is: {ingredients_version_status.value!r}. Traceability may not be guarenteed"
                )

        # Initialize run traceability information
        # TODO: For other types
        # TODO: This is ugly.
        if ctx.method_kind == MethodKind.TrainingOptimization:
            ctx.report.method_key = ArtifactKey(
                kind=ArtifactKind.TrainingOptimizationMethod, id=ctx.method_slug
            )
            ctx.report.report_key = ArtifactKey(
                kind=ArtifactKind.OptimizationReport, id=ctx.report.uuid
            )
            ctx.report.run_key = ArtifactKey(
                kind=ArtifactKind.OptimizationRun, id=ctx.report.uuid
            )

            # Add link between run and report
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.report_key,
                    b=ctx.report.run_key,
                    kind=ArtifactLinkKind.ReportFor,
                )
            )

            # Add link between run and method
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.run_key,
                    b=ctx.report.method_key,
                    kind=ArtifactLinkKind.MethodUse,
                )
            )

            # Add versioning information for method
            if ingredients_version_info is not None:
                ctx.report.traceability_graph.metadata_store(
                    ctx.report.method_key,
                    "commit",
                    ingredients_version_info,
                )

        elif ctx.method_kind == MethodKind.Preparation:
            ctx.report.method_key = ArtifactKey(
                kind=ArtifactKind.PreparationMethod, id=ctx.method_slug
            )

            ctx.report.report_key = ArtifactKey(
                kind=ArtifactKind.PreparationReport, id=ctx.report.uuid
            )

            ctx.report.run_key = ArtifactKey(
                kind=ArtifactKind.PreparationRun, id=ctx.report.uuid
            )

            # Add link between run and report
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.report_key,
                    b=ctx.report.run_key,
                    kind=ArtifactLinkKind.ReportFor,
                )
            )

            # Add link between run and method
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.run_key,
                    b=ctx.report.method_key,
                    kind=ArtifactLinkKind.MethodUse,
                )
            )

            # Add versioning information for method
            if ingredients_version_info is not None:
                ctx.report.traceability_graph.metadata_store(
                    ctx.report.method_key,
                    "commit",
                    ingredients_version_info,
                )

        elif ctx.method_kind == MethodKind.MeasurementQualification:
            ctx.report.method_key = ArtifactKey(
                kind=ArtifactKind.MeasurementQualificationMethod, id=ctx.method_slug
            )
            ctx.report.report_key = ArtifactKey(
                kind=ArtifactKind.ExecutionReport, id=ctx.report.uuid
            )
            ctx.report.run_key = ArtifactKey(
                kind=ArtifactKind.ExecutionRun, id=ctx.report.uuid
            )

            # Add link between run and report
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.report_key,
                    b=ctx.report.run_key,
                    kind=ArtifactLinkKind.ReportFor,
                )
            )

            # Add link between run and method
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.run_key,
                    b=ctx.report.method_key,
                    kind=ArtifactLinkKind.MethodUse,
                )
            )

            # Add versioning information for method
            if ingredients_version_info is not None:
                ctx.report.traceability_graph.metadata_store(
                    ctx.report.method_key,
                    "commit",
                    ingredients_version_info,
                )

        elif ctx.method_kind == MethodKind.Analysis:
            ctx.report.method_key = ArtifactKey(
                kind=ArtifactKind.AnalysisMethod, id=ctx.method_slug
            )
            ctx.report.report_key = ArtifactKey(
                kind=ArtifactKind.AnalysisReport, id=ctx.report.uuid
            )
            ctx.report.run_key = ArtifactKey(
                kind=ArtifactKind.AnalysisRun, id=ctx.report.uuid
            )

            # Add link between run and report
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.report_key,
                    b=ctx.report.run_key,
                    kind=ArtifactLinkKind.MethodUse,
                )
            )

            # Add link between run and method
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.run_key,
                    b=ctx.report.method_key,
                    kind=ArtifactLinkKind.MethodUse,
                )
            )

            # Add versioning information for this method
            if ingredients_version_info is not None:
                ctx.report.traceability_graph.metadata_store(
                    ctx.report.method_key,
                    "commit",
                    ingredients_version_info,
                )

        else:
            raise NotImplementedError

        # Initialize logger
        root_log = logging.getLogger("")
        root_log.addHandler(LogArrayHandler(report=ctx.report))

        stdout_log = logging.getLogger("stdout")
        stderr_log = logging.getLogger("stderr")

        # Save stdout
        ctx.stdout = sys.stdout

        # Redirect stdout and stderr...
        sys.stdout = LoggerWriter(stdout_log, logging.INFO)
        sys.stderr = LoggerWriter(stderr_log, logging.ERROR)

        # Set exception handler to store exceptions in context
        sys.excepthook = partial(exception_handler, ctx)

        # Add exit handler to save report file
        atexit.register(exit_handler, ctx)

        # For DMQ Method, extract bench information
        if ctx.method_kind == MethodKind.MeasurementQualification:
            bench_slug = (
                b_env.bench()
            )  # Get bench slug from OVERITY_BENCH env var, raise exception if not defined
            log.info(
                f"Running a measurement/qualification method. Load bench information for {bench_slug}"
            )

            ctx.bench_infos = b_bench.load_bench_infos(ctx.pdir, bench_slug)
            ctx.bench_abstraction = b_bench.load_bench_abstraction_infos(
                ctx.pdir, ctx.bench_infos.abstraction_slug
            )
            ctx.bench_instance = b_bench.instanciate(
                program_path=ctx.pdir,
                bench_slug=bench_slug,
                storage=ctx.storage,
            )

            # -> Traceability information
            k_bench = ArtifactKey(kind=ArtifactKind.BenchInstanciation, id=bench_slug)
            k_abstr = ArtifactKey(
                kind=ArtifactKind.BenchAbstraction, id=ctx.bench_infos.abstraction_slug
            )

            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=k_bench, b=k_abstr, kind=ArtifactLinkKind.InstanciateBench
                )
            )
            ctx.report.traceability_graph.add(
                ArtifactLink(
                    a=ctx.report.run_key, b=k_bench, kind=ArtifactLinkKind.BenchUse
                )
            )

            if ingredients_version_info is not None:
                ctx.report.traceability_graph.metadata_store(
                    k_bench, "commit", catalyst_version_info
                )

                ctx.report.traceability_graph.metadata_store(
                    k_abstr, "commit", ingredients_version_info
                )

            # -> Log some infos
            log.info("Bench information:")
            log.info(
                f" - Name:               {ctx.bench_infos.display_name} ({bench_slug})"
            )
            log.info(
                f" - Instanciates:       {ctx.bench_abstraction.display_name} ({ctx.bench_abstraction.slug})"
            )
            log.info(f" - Compatible tags:    {ctx.bench_instance.compatible_tags}")
            log.info(f" - Compatible targets: {ctx.bench_instance.compatible_targets}")
            log.info(f" - Capabilities:       {ctx.bench_instance.capabilities}")

            # -> Start bench
            log.info("Start the bench")
            ctx.bench_instance.bench_start()

            # -> Sanity check
            log.info("Sanity check for bench")
            ctx.bench_instance.sanity_check()

            # -> Set initial state
            log.info("Set initial state for bench")
            ctx.bench_instance.state_initial()

    # Init is done!
    ctx.init_ok = True


def exception_handler(ctx: FlowCtx, exc_type, exc_value, exc_traceback):
    # exc_type can be retrieved using type(exc_value), and exc_traceback
    # can be retrieved using exc_value.__traceback__
    ctx.exceptions.append(exc_value)
    log.error("".join(traceback.format_exception(exc_value)))
    # log.error(f"Got Error of type {exc_type}: {exc_value}")


def exit_handler(ctx: FlowCtx):
    log.info("Exiting method execution")

    # Skip report saving in help mode
    if ctx.help_mode:
        log.info("Help mode - skipping report save")
        return

    if ctx.method_kind == MethodKind.MeasurementQualification:
        # Bench cleanup if in DMQ method
        log.info("Bench cleanup")
        try:
            if ctx.bench_instance:
                ctx.bench_instance.bench_cleanup()
                ctx.bench_instance.tmpdir_cleanup()

        except Exception as exc:
            log.error("Error when trying to stop the bench")
            ctx.exceptions.append(exc)
            log.error("".join(traceback.format_exception(exc)))

        # Merge bench traceability graph into main report graph
        ctx.report.traceability_graph += ctx.bench_instance.traceability_graph

    # Set end date
    ctx.report.date_ended = dt.now()

    # Set return status
    # TODO: Manage constraints failure status. For now only checking
    # if execution OK without exception.

    if len(ctx.exceptions):
        log.error("Failed method execution with errors.")
        ctx.report.status = MethodExecutionStatus.ExecutionFailureException
    else:
        ctx.report.status = MethodExecutionStatus.ExecutionSuccess

    # Save report file
    output_path = ctx.storage.method_run_report_path(ctx.report.uuid, ctx.method_kind)
    log.info(f"Save output report to {output_path}")

    report_json.to_file(ctx.report, output_path)

    # Print the report UUID to terminal
    ctx.stdout.write(ctx.report.uuid + "\n")


def method_info_get(ctx):
    if ctx.method_path.suffix == ".py":
        return file_py.from_file(ctx.method_path, kind=ctx.method_kind)
    elif ctx.method_path.suffix == ".ipynb":
        return file_ipynb.from_file(ctx.method_path, kind=ctx.method_kind)
    else:
        raise UnidentifiedMethodError(ctx.method_kind)


@_api_guard
@contextmanager
def describe_arguments(ctx):
    parser = ArgumentParser(ctx)

    yield parser

    # Parse arguments
    log.info("Parse arguments")
    parser.parse_args()

    ctx.args = parser.context()

    # Save context information (skip in help mode)
    if not ctx.help_mode:
        ctx.report.context = ctx.args


@_api_guard
def argument(ctx, name: str):
    return ctx.args[name]


@_api_guard
def model_use(ctx, slug: str):
    log.info(f"Search for model: {slug}")

    tmpdir = tempfile.TemporaryDirectory()
    tmpdir_path = Path(tmpdir.name).resolve()

    pkginfo, sha256, attachments = ctx.storage.model_load(slug, tmpdir_path)

    # Add traceability
    # -> Create artifact key for model
    model_key = ArtifactKey(
        kind=ArtifactKind.Model,
        id=slug,
    )

    # -> Model use for optimization run
    ctx.report.traceability_graph.add(
        ArtifactLink(
            a=ctx.report.run_key,
            b=model_key,
            kind=ArtifactLinkKind.ModelUse,
        )
    )

    # -> Store SHA256 hash in traceability metadata
    ctx.report.traceability_graph.metadata_store(
        model_key, "sha256", sha256.hexdigest()
    )

    ctx.tmpdirs.append(tmpdir)

    return tmpdir_path / pkginfo.model_file, pkginfo, attachments


@_api_guard
@contextmanager
def model_package(
    ctx: FlowCtx,
    slug: str,
    exchange_format: str,
    version: str | None = None,
    target: str = "agnostic",
):
    # TODO # Add name argument as the display name is not the same as the slug
    with tempfile.TemporaryDirectory() as tmpdir:
        # Initialize package builder
        builder = ModelPackageBuilder(
            slug=slug,
            tmpdir=tmpdir,
            exchange_format=exchange_format,
            version=version,
            target=target,
        )

        builder.folders_create()

        # By default, add method's authors as model authors
        # TODO Add option to remove this behaviour if needed?
        for a in ctx.method_info.authors:
            builder.author_add(a.name, a.email, a.contribution)

        yield builder

        pkginfo = builder.pkginfo()

        # -> Now the user should have stored files...
        # TODO: Add check that model file is effectively stored here, or else raise some exception

        # Create traceability information
        model_key = ArtifactKey(
            kind=ArtifactKind.Model,
            id=slug,
        )

        ctx.report.traceability_graph.add(
            ArtifactLink(
                a=model_key,
                b=ctx.report.run_key,
                kind=ArtifactLinkKind.ModelGeneratedBy,
            )
        )

        # Now that package is created, we can create the archive
        sha256 = ctx.storage.model_store(
            slug,
            pkginfo,
        )

        # Add artifact metadata
        ctx.report.traceability_graph.metadata_store(
            model_key, "sha256", sha256.hexdigest()
        )


@_api_guard
def dataset_use(ctx, slug: str):
    log.info(f"Search for dataset: {slug}")

    tmpdir = tempfile.TemporaryDirectory()
    tmpdir_path = Path(tmpdir.name).resolve()

    pkginfo, sha256 = ctx.storage.dataset_load(slug, tmpdir_path)

    # Add traceability
    # -> Create artifact key for dataset
    dataset_key = ArtifactKey(kind=ArtifactKind.Dataset, id=slug)

    # -> Dataset use for run
    ctx.report.traceability_graph.add(
        ArtifactLink(
            a=ctx.report.run_key,
            b=dataset_key,
            kind=ArtifactLinkKind.DatasetUse,
        )
    )

    # -> Store SHA256 hash in traceability metadata
    ctx.report.traceability_graph.metadata_store(
        dataset_key, "sha256", sha256.hexdigest()
    )

    ctx.tmpdirs.append(tmpdir)

    return tmpdir_path / "data", pkginfo


@_api_guard
@contextmanager
def dataset_package(ctx, slug: str, name: str, description: str | None = None):
    # TODO # Maybe not useful to create tmpdir for that thing here, as we may fetch data
    # from internet or directly use an existing folder on the PC. To check

    # TODO # Maybe better to just ask for the slug here, then implement some kind of builder pattern
    # in the yielded object to set the metadata information?

    with tempfile.TemporaryDirectory() as tmpdir:
        # Initialize package metadata
        meta = DatasetMetadata(
            name=name,
            # TODO # How to treat this?
            authors=[
                DatasetAuthor(name=a.name, email=a.email, contribution=a.contribution)
                for a in ctx.method_info.authors
            ],
            # TODO # By default maintainers are the authors of the method
            maintainers=[
                DatasetMaintainer(name=a.name, email=a.email)
                for a in ctx.method_info.authors
            ],
            description=description,
        )

        # Initialize context information
        pkginfo = DatasetPackageInfo(
            metadata=meta,
            dataset_data_path=Path(tmpdir).resolve(),
        )

        yield pkginfo

        # -> Now the user should have stored its file in the temp folder

        # Create traceability information
        dataset_key = ArtifactKey(
            kind=ArtifactKind.Dataset,
            id=slug,
        )

        ctx.report.traceability_graph.add(
            ArtifactLink(
                a=dataset_key,
                b=ctx.report.run_key,
                kind=ArtifactLinkKind.DatasetGeneratedBy,
            )
        )

        # Now that the package is created, we can create the archive
        sha256 = ctx.storage.dataset_store(slug, pkginfo)

        # Add artifact metadata
        ctx.report.traceability_graph.metadata_store(
            dataset_key, "sha256", sha256.hexdigest()
        )


# TODO Add checks for duplicates and value constraints (when constructing?)
class MetricSaver:
    SECTION_LENGTH = 64
    VAR_NAME_LENGTH = 16

    def __init__(
        self, name: str, output_dict: dict[str, Metric], display_output: bool = True
    ):
        self.name = name
        self.output_dict = output_dict
        self.display_output = display_output

    def _sect(self, x: str):
        pad_str = " " + x + " "

        pad_left = self.SECTION_LENGTH // 2 - len(pad_str) // 2
        pad_right = self.SECTION_LENGTH - pad_left - len(pad_str)

        return ("-" * pad_left) + pad_str + ("-" * pad_right)

    def _sect_end(self):
        return "-" * self.SECTION_LENGTH

    def _var(self, name: str, value: str):
        # Generate a format string using f-string and call the format function
        return (f"{{:{self.VAR_NAME_LENGTH}s}} = {{}}").format(name, value)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.display_output:
            output_str = "\n" + self._sect(self.name) + "\n"

            for metric_key, metric_value in self.output_dict.items():
                if isinstance(metric_value, SimpleValue):
                    output_str += (
                        self._var(metric_key, f"{metric_value.value:.3f}") + "\n"
                    )
                elif isinstance(metric_value, (LinScaleValue, LinRangeValue)):
                    output_str += (
                        self._var(
                            metric_key,
                            f"{metric_value.value:.3f} ({metric_value.low:.3f}/{metric_value.high:.3f})",
                        )
                        + "\n"
                    )
                elif isinstance(metric_value, PercentageValue):
                    output_str += (
                        self._var(metric_key, f"{metric_value.value * 100.0:.2f} %")
                        + "\n"
                    )
                else:  # Fallback
                    output_str += self._var(metric_key, str(metric_value)) + "\n"

            output_str += self._sect_end()
            log.info(output_str)

    ###

    def simple(self, name: str, value: float):
        self.output_dict[name] = SimpleValue(value=value)

    def scale_lin(self, name: str, value: float, low: float, high: float):
        self.output_dict[name] = LinScaleValue(low=low, high=high, value=value)

    def range_lin(self, name: str, value: int, low: int, high: int):
        self.output_dict[name] = LinRangeValue(low=low, high=high, value=value)

    def percentage(self, name: str, value: float):
        self.output_dict[name] = PercentageValue(value=value)


@_api_guard
def metrics_save(ctx: FlowCtx):
    return MetricSaver("Output metrics", ctx.report.metrics)


@_api_guard
def epoch_metrics(ctx: FlowCtx, epoch: int, display_output: bool = True):
    # Validate epoch value
    if epoch < 0:
        raise InvalidEpochValue(epoch)

    if epoch not in ctx.report.epoch_metrics:
        ctx.report.epoch_metrics[epoch] = {}

    return MetricSaver(
        f"Epoch {epoch} metrics",
        ctx.report.epoch_metrics[epoch],
        display_output=display_output,
    )


@_api_guard
def in_preview_stage(ctx: FlowCtx):
    return ctx.stage == MethodExecutionStage.Preview


@_api_guard
def epoch_metric_df(ctx: FlowCtx, key: str):
    return ctx.report.epoch_metric_df(key)


####################################################
# Graphs API
####################################################


@_api_guard
def graph_save_mpl(ctx: FlowCtx, identifier: str, fig: MplFigure):
    """Saves a matplotlib figure (by converting it to a plotly figure)"""
    log.info(f"-> Save matplotlib figure {identifier}")

    if identifier in ctx.report.graphs:
        raise DuplicateFigureError(identifier)

    # Convert to plotly figure
    pl_fig = pl_tools.mpl_to_plotly(fig)

    # Save into report
    ctx.report.graphs[identifier] = pl_fig


@_api_guard
def graph_save_plotly(ctx: FlowCtx, identifier: str, fig: PlotlyFigure):
    """Saves a plotly figure into the report"""
    log.info(f"-> Save plotly figure {identifier}")

    if identifier in ctx.report.graphs:
        raise DuplicateFigureError(identifier)

    # Save into report
    ctx.report.graphs[identifier] = fig


####################################################
# Bench API
####################################################

# TODO: Design: Just allow to get the instance, or create a specific
# API call for each bench method? How to manage specific API calls
# Given by additional capabilities?


@_api_guard
@_dmq_guard
def bench_instance(ctx):
    return ctx.bench_instance


####################################################
# Tables API
####################################################


@_api_guard
def table_save(ctx: FlowCtx, table: Table):
    """Save a table to the report"""
    log.info(f"-> Save table {table.identifier}")

    if ctx.report.tables is None:
        ctx.report.tables = {}

    if table.identifier in ctx.report.tables:
        raise ValueError(f"Table with identifier '{table.identifier}' already exists")

    # Save into report
    ctx.report.tables[table.identifier] = table


@_api_guard
def table_save_df(ctx: FlowCtx, identifier: str, df: pd.DataFrame, caption: str = ""):
    """Save a pandas DataFrame as a table"""
    log.info(f"-> Save table from DataFrame: {identifier}")

    if ctx.report.tables is None:
        ctx.report.tables = {}

    if identifier in ctx.report.tables:
        raise ValueError(f"Table with identifier '{identifier}' already exists")

    # Create table from DataFrame
    table = Table.from_df(df, identifier, caption)

    # Save into report
    ctx.report.tables[identifier] = table


@_api_guard
def table_save_dict(ctx: FlowCtx, identifier: str, data: list[dict], caption: str = ""):
    """Save a list of dictionaries as a table"""
    log.info(f"-> Save table from dict list: {identifier}")

    if ctx.report.tables is None:
        ctx.report.tables = {}

    if identifier in ctx.report.tables:
        raise ValueError(f"Table with identifier '{identifier}' already exists")

    if not data:
        # Handle empty data case
        table = Table(identifier=identifier, caption=caption, columns=(), rows=())
    else:
        # Get all unique column names from all dictionaries, preserving order of first appearance
        seen = set()
        columns = []
        for row_dict in data:
            for key in row_dict:
                if key not in seen:
                    columns.append(key)
                    seen.add(key)

        columns = tuple(columns)

        # Convert each dictionary to a row tuple, filling missing values with None
        rows = tuple(
            tuple(row_dict.get(col, None) for col in columns) for row_dict in data
        )

        table = Table(
            identifier=identifier, caption=caption, columns=columns, rows=rows
        )

    # Save into report
    ctx.report.tables[identifier] = table


####################################################
# Report Retrieval API
####################################################


def _report_kind_to_artifact_kind(kind: MethodReportKind) -> ArtifactKind:
    """Convert MethodReportKind to corresponding ArtifactKind for traceability"""
    mapping = {
        MethodReportKind.Experiment: ArtifactKind.ExperimentRun,
        MethodReportKind.TrainingOptimization: ArtifactKind.OptimizationReport,
        MethodReportKind.Execution: ArtifactKind.ExecutionReport,
        MethodReportKind.Analysis: ArtifactKind.AnalysisReport,
    }
    return mapping[kind]


@_api_guard
def report_get(ctx: FlowCtx, kind: MethodReportKind, uuid: str):
    """Get a report by kind and UUID, with traceability tracking"""
    log.info(f"-> Get {kind.value} report: {uuid}")

    # Use existing storage backend to load report - let storage exceptions bubble up
    report = ctx.storage.report_load(kind, uuid)

    # Update traceability graph to show this access
    report_key = ArtifactKey(kind=_report_kind_to_artifact_kind(kind), id=uuid)

    # Add link showing this run used the report
    ctx.report.traceability_graph.add(
        ArtifactLink(
            a=ctx.report.run_key, b=report_key, kind=ArtifactLinkKind.ReportUse
        )
    )

    return report
