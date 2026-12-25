"""
Unit tests for frontend/util commands
=====================================
"""

import base64
import json
import zlib
from argparse import ArgumentParser
from datetime import datetime as dt
from pathlib import Path

import pytest

from overity.frontend import util as f_util
from overity.frontend.util import migrate_reports_cmd
from overity.model.general_info.method import MethodKind, MethodInfo
from overity.model.report import (
    MethodExecutionStage,
    MethodExecutionStatus,
    MethodReport,
)
from overity.storage.local import LocalStorage


def make_report(uuid: str) -> MethodReport:
    method_info = MethodInfo(
        slug="test-method",
        kind=MethodKind.TrainingOptimization,
        display_name="Test Method",
        authors=[],
        metadata={},
        description=None,
        path=None,
    )

    report = MethodReport.default(
        uuid=uuid,
        program="test-program",
        stage=MethodExecutionStage.Operation,
        method_info=method_info,
        date_started=dt(2026, 1, 1, 12, 0, 0),
    )
    report.status = MethodExecutionStatus.ExecutionSuccess

    return report


def write_old_style_graph(report_path: Path, graph_id: str):
    """Add a graph blob with an old plotly style figure to a report file"""

    with open(report_path) as fhandle:
        data = json.load(fhandle)

    fig_data = {
        "data": [
            {"x": [1, 2], "y": [3, 4], "type": "scatter"},
            {"type": "scattermapbox", "lat": [1.0], "lon": [2.0]},
        ],
        "layout": {
            "template": {
                "data": {
                    "scatter": [{"type": "scatter"}],
                    "scattermapbox": [{"type": "scattermapbox"}],
                }
            },
            "mapbox": {"style": "open-street-map"},
        },
    }

    blob = base64.b64encode(zlib.compress(json.dumps(fig_data).encode("utf-8"))).decode(
        "ascii"
    )
    data["graphs"][graph_id] = blob

    with open(report_path, "w") as fhandle:
        json.dump(data, fhandle)


@pytest.fixture
def program_with_old_report(tmp_path, monkeypatch):
    """Create a program with a report holding an old plotly style graph,
    and make it the current working directory"""

    (tmp_path / "program.toml").write_text('[program]\nname = "test-program"\n')

    st = LocalStorage(tmp_path)
    st.initialize()

    report = make_report("5e18d3e9-7f04-47ec-b1ff-f4ab63d487be")
    path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)

    from overity.exchange.report_json import to_file

    to_file(report, path)
    write_old_style_graph(path, "old_map")

    monkeypatch.chdir(tmp_path)

    return tmp_path, path


def parse_args(argv):
    """Build an argument namespace as the overity CLI would"""

    parser = ArgumentParser(prog="overity")
    subparsers = parser.add_subparsers(dest="cmdgroup")

    f_util.setup_parser(subparsers)

    return parser.parse_args(argv)


class TestSetupParser:
    """Tests for the util command argument parser"""

    def test_parse_minimal_arguments(self):
        """Test parsing the command without optional arguments"""
        args = parse_args(["util", "migrate-reports"])

        assert args.cmdgroup == "util"
        assert args.util_subcommand_clbk is migrate_reports_cmd
        assert args.dry_run is False
        assert args.backup is False

    def test_parse_all_options(self):
        """Test parsing the command with all options"""
        args = parse_args(["util", "migrate-reports", "--dry-run", "--backup"])

        assert args.dry_run is True
        assert args.backup is True


class TestMigrateReportsCommand:
    """Tests for the util migrate-reports command"""

    def test_dry_run_does_not_modify_report(self, program_with_old_report, capsys):
        """Test that a dry run reports the migration without modifying the file"""
        pdir, report_path = program_with_old_report
        original_content = report_path.read_text()

        args = parse_args(["util", "migrate-reports", "--dry-run"])
        f_util.run(args)

        out = capsys.readouterr().out

        assert "would migrate 1/1 graph(s)" in out
        assert "Dry run: no file was modified" in out
        assert report_path.read_text() == original_content

    def test_migration_rewrites_report(self, program_with_old_report, capsys):
        """Test that the command migrates the report file"""
        pdir, report_path = program_with_old_report
        original_content = report_path.read_text()

        args = parse_args(["util", "migrate-reports"])
        f_util.run(args)

        out = capsys.readouterr().out

        assert "migrated 1/1 graph(s)" in out
        assert "1 migrated (1 graph(s))" in out

        # The report file has been rewritten
        assert report_path.read_text() != original_content

        # The migrated graph loads with the current plotly version
        from overity.exchange.report_json import from_file

        loaded = from_file(report_path)
        trace_types = [t.type for t in loaded.graphs["old_map"].data]

        assert "scattermap" in trace_types
        assert "scattermapbox" not in trace_types

    def test_backup_option(self, program_with_old_report):
        """Test that the backup option writes a backup of the original file"""
        pdir, report_path = program_with_old_report
        original_content = report_path.read_text()

        args = parse_args(["util", "migrate-reports", "--backup"])
        f_util.run(args)

        backup_path = Path(str(report_path) + ".bak")
        assert backup_path.is_file()
        assert backup_path.read_text() == original_content

    def test_nothing_to_migrate(self, tmp_path, monkeypatch, capsys):
        """Test the command output when there is nothing to migrate"""
        (tmp_path / "program.toml").write_text('[program]\nname = "test-program"\n')

        st = LocalStorage(tmp_path)
        st.initialize()

        monkeypatch.chdir(tmp_path)

        args = parse_args(["util", "migrate-reports"])
        f_util.run(args)

        out = capsys.readouterr().out

        assert "0 report(s) scanned" in out
        assert "0 migrated (0 graph(s))" in out