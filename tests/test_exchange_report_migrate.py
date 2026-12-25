"""
Unit tests for report graph migration
=====================================

Tests for the migrate_graph_data and migrate_report_graphs functions of
overity.exchange.report_json
"""

import base64
import json
import zlib
from datetime import datetime as dt
from pathlib import Path

import pytest

from overity.exchange import report_json
from overity.exchange.report_json import (
    from_file,
    migrate_graph_data,
    migrate_report_graphs,
    to_file,
)
from overity.model.general_info.method import MethodKind, MethodInfo
from overity.model.report import (
    MethodExecutionStage,
    MethodExecutionStatus,
    MethodReport,
)
from overity.storage.local import LocalStorage


def make_old_plotly_figure_data() -> dict:
    """Build a figure data dict as written by an old plotly version, with
    a removed scattermapbox template entry and a mapbox-based trace"""

    return {
        "data": [
            {"x": [1, 2], "y": [3, 4], "type": "scatter", "mode": "lines"},
            {"type": "scattermapbox", "lat": [1.0], "lon": [2.0]},
        ],
        "layout": {
            "template": {
                "data": {
                    "scatter": [{"type": "scatter"}],
                    "scattermapbox": [{"type": "scattermapbox"}],
                    "not_a_trace_type": [{"type": "whatever"}],
                }
            },
            "mapbox": {"style": "open-street-map"},
        },
    }


@pytest.fixture
def program(tmp_path):
    """Create an initialized program storage folder"""
    st = LocalStorage(tmp_path)
    st.initialize()
    return tmp_path, st


def make_report(graphs: dict) -> MethodReport:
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
        uuid="5e18d3e9-7f04-47ec-b1ff-f4ab63d487be",
        program="test-program",
        stage=MethodExecutionStage.Operation,
        method_info=method_info,
        date_started=dt(2026, 1, 1, 12, 0, 0),
    )
    report.status = MethodExecutionStatus.ExecutionSuccess
    report.graphs = graphs

    return report


class TestMigrateGraphData:
    """Tests for the migrate_graph_data function"""

    def test_removed_template_entries_are_dropped(self):
        """Test that unsupported template data entries are removed"""
        fig_data = make_old_plotly_figure_data()

        migrated = migrate_graph_data(fig_data)
        template_data = migrated["layout"]["template"]["data"]

        assert "scattermapbox" not in template_data
        assert "not_a_trace_type" not in template_data
        assert "scatter" in template_data

    def test_mapbox_traces_are_renamed(self):
        """Test that mapbox-based traces are renamed to their maplibre counterpart"""
        fig_data = make_old_plotly_figure_data()

        migrated = migrate_graph_data(fig_data)
        trace_types = [t["type"] for t in migrated["data"]]

        assert "scatter" in trace_types
        assert "scattermap" in trace_types
        assert "scattermapbox" not in trace_types

    def test_layout_mapbox_is_renamed(self):
        """Test that the layout mapbox section is renamed to map"""
        fig_data = make_old_plotly_figure_data()

        migrated = migrate_graph_data(fig_data)

        assert "mapbox" not in migrated["layout"]
        assert migrated["layout"]["map"] == {"style": "open-street-map"}

    def test_existing_map_section_is_not_overwritten(self):
        """Test that an existing layout map section is not overwritten"""
        fig_data = {
            "data": [],
            "layout": {
                "mapbox": {"style": "open-street-map"},
                "map": {"style": "basic"},
            },
        }

        migrated = migrate_graph_data(fig_data)

        assert migrated["layout"]["map"] == {"style": "basic"}
        assert "mapbox" in migrated["layout"]

    def test_input_dict_is_not_modified(self):
        """Test that the input figure data is left untouched"""
        fig_data = make_old_plotly_figure_data()
        original = json.dumps(fig_data)

        migrate_graph_data(fig_data)

        assert json.dumps(fig_data) == original

    def test_figure_without_layout(self):
        """Test that a figure with no layout is returned unchanged"""
        fig_data = {"data": [{"x": [1], "y": [2], "type": "scatter"}]}

        migrated = migrate_graph_data(fig_data)

        assert migrated == fig_data

    def test_current_figure_is_unchanged(self):
        """Test that a figure already compatible with the current plotly version is unchanged"""
        fig_data = {
            "data": [{"x": [1, 2], "y": [3, 4], "type": "scatter"}],
            "layout": {"template": {"data": {"scatter": [{"type": "scatter"}]}}},
        }

        migrated = migrate_graph_data(fig_data)

        assert migrated == fig_data


class TestMigrateReportGraphs:
    """Tests for the file level migrate_report_graphs function"""

    @staticmethod
    def write_old_style_graph(report_path: Path, graph_id: str):
        """Replace the blob of a graph with an old plotly style figure"""

        with open(report_path) as fhandle:
            data = json.load(fhandle)

        fig_data = make_old_plotly_figure_data()
        blob = base64.b64encode(
            zlib.compress(json.dumps(fig_data).encode("utf-8"))
        ).decode("ascii")
        data["graphs"][graph_id] = blob

        with open(report_path, "w") as fhandle:
            json.dump(data, fhandle)

    def test_report_graphs_are_migrated(self, program):
        """Test that old style graphs are migrated in place"""
        pdir, st = program

        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, 2], y=[3, 4]))

        report = make_report(graphs={"loss_curve": fig})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        self.write_old_style_graph(path, "old_map")

        stats = migrate_report_graphs(path)

        assert stats["graphs"] == 2
        assert stats["migrated"] == 1
        assert stats["failed"] == 0
        assert stats["changed"] is True

        # The migrated report loads, and the migrated graph holds its traces
        loaded = from_file(path)
        migrated_fig = loaded.graphs["old_map"]
        trace_types = [t.type for t in migrated_fig.data]

        assert "scattermap" in trace_types
        assert "scattermapbox" not in trace_types

        # The untouched graph still loads with its original data
        assert len(loaded.graphs["loss_curve"].data) == 1

    def test_backup_is_written_on_request(self, program):
        """Test that a backup of the original file is written with backup=True"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        self.write_old_style_graph(path, "old_map")

        original_content = path.read_text()
        migrate_report_graphs(path, backup=True)

        backup_path = Path(str(path) + ".bak")
        assert backup_path.is_file()
        assert backup_path.read_text() == original_content
        assert path.read_text() != original_content

    def test_no_backup_by_default(self, program):
        """Test that no backup file is written by default"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        self.write_old_style_graph(path, "old_map")
        migrate_report_graphs(path)

        assert not Path(str(path) + ".bak").exists()

    def test_dry_run_does_not_modify_file(self, program):
        """Test that dry_run computes the migration without rewriting the file"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        self.write_old_style_graph(path, "old_map")
        original_content = path.read_text()

        stats = migrate_report_graphs(path, dry_run=True)

        assert stats["changed"] is True
        assert stats["migrated"] == 1
        assert path.read_text() == original_content

    def test_report_without_graphs(self, program):
        """Test that a report with no graph is left unchanged"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)
        original_content = path.read_text()

        stats = migrate_report_graphs(path)

        assert stats == {"graphs": 0, "migrated": 0, "failed": 0, "changed": False}
        assert path.read_text() == original_content

    def test_unloadable_graph_is_left_untouched(self, program):
        """Test that a graph that still fails to load after migration is not rewritten"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        # A graph with an invalid trace property, that migration cannot fix
        broken_data = {
            "data": [{"x": [1, 2], "y": [3, 4], "type": "scatter", "not_a_prop": 42}],
            "layout": {},
        }
        blob = base64.b64encode(
            zlib.compress(json.dumps(broken_data).encode("utf-8"))
        ).decode("ascii")

        with open(path) as fhandle:
            data = json.load(fhandle)
        data["graphs"]["broken"] = blob
        with open(path, "w") as fhandle:
            json.dump(data, fhandle)
        original_content = path.read_text()

        stats = migrate_report_graphs(path)

        assert stats["failed"] == 1
        assert stats["changed"] is False
        assert path.read_text() == original_content

    def test_corrupt_graph_blob_is_left_untouched(self, program):
        """Test that a corrupt graph blob does not break the migration"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        with open(path) as fhandle:
            data = json.load(fhandle)
        data["graphs"]["corrupt"] = "not base64 data !"
        with open(path, "w") as fhandle:
            json.dump(data, fhandle)
        original_content = path.read_text()

        stats = migrate_report_graphs(path)

        assert stats["failed"] == 1
        assert stats["changed"] is False
        assert path.read_text() == original_content

    def test_migrated_report_needs_no_further_migration(self, program):
        """Test that running the migration twice is a no operation the second time"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        self.write_old_style_graph(path, "old_map")

        migrate_report_graphs(path)
        stats = migrate_report_graphs(path)

        assert stats["changed"] is False
        assert stats["migrated"] == 0

class TestMigrateGraphDataMapbox:
    """Tests for the migration of mapbox based elements"""

    def test_template_layout_mapbox_is_renamed(self):
        """Test that a mapbox section in the template layout is renamed to map"""
        fig_data = {
            "data": [],
            "layout": {
                "template": {"layout": {"mapbox": {"style": "open-street-map"}}}
            },
        }

        migrated = migrate_graph_data(fig_data)
        template_layout = migrated["layout"]["template"]["layout"]

        assert "mapbox" not in template_layout
        assert template_layout["map"] == {"style": "open-street-map"}

    def test_template_layout_invalid_entries_are_dropped(self):
        """Test that unsupported template layout entries are removed"""
        fig_data = {
            "data": [],
            "layout": {
                "template": {
                    "layout": {
                        "mapbox": {"style": "open-street-map"},
                        "not_a_layout_prop": 1,
                        "title": {"text": "Hello"},
                    }
                }
            },
        }

        migrated = migrate_graph_data(fig_data)
        template_layout = migrated["layout"]["template"]["layout"]

        assert "mapbox" not in template_layout
        assert "not_a_layout_prop" not in template_layout
        assert template_layout["title"] == {"text": "Hello"}

    def test_renamed_trace_props_are_pruned(self):
        """Test that trace properties not supported by the new trace type are removed"""
        fig_data = {
            "data": [
                {
                    "type": "scattermapbox",
                    "lat": [1.0],
                    "lon": [2.0],
                    "accesstoken": "pk.xxx",
                }
            ],
            "layout": {},
        }

        migrated = migrate_graph_data(fig_data)
        trace = migrated["data"][0]

        assert trace["type"] == "scattermap"
        assert trace["lat"] == [1.0]
        assert trace["lon"] == [2.0]
        assert "accesstoken" not in trace

    def test_map_section_props_are_pruned(self):
        """Test that map properties not supported by the maplibre map section are removed"""
        fig_data = {
            "data": [],
            "layout": {
                "mapbox": {
                    "style": "open-street-map",
                    "accesstoken": "pk.xxx",
                    "zoom": 3,
                }
            },
        }

        migrated = migrate_graph_data(fig_data)
        map_section = migrated["layout"]["map"]

        assert map_section["style"] == "open-street-map"
        assert map_section["zoom"] == 3
        assert "accesstoken" not in map_section


class TestMigrateAndLoadEscalation:
    """Tests for the template removal fallback of the migration"""

    def test_full_old_figure_migration(self, program):
        """Test the migration of a figure with all old plotly mapbox elements"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        fig_data = {
            "data": [
                {"x": [1, 2], "y": [3, 4], "type": "scatter"},
                {
                    "type": "scattermapbox",
                    "lat": [45.0],
                    "lon": [5.0],
                    "accesstoken": "pk.xxx",
                },
            ],
            "layout": {
                "mapbox": {"style": "open-street-map", "accesstoken": "pk.xxx"},
                "template": {
                    "data": {"scattermapbox": [{"type": "scattermapbox"}]},
                    "layout": {"mapbox": {"style": "open-street-map"}},
                },
            },
        }

        blob = base64.b64encode(
            zlib.compress(json.dumps(fig_data).encode("utf-8"))
        ).decode("ascii")

        with open(path) as fhandle:
            data = json.load(fhandle)
        data["graphs"]["map_fig"] = blob
        with open(path, "w") as fhandle:
            json.dump(data, fhandle)

        stats = migrate_report_graphs(path)

        assert stats["migrated"] == 1
        assert stats["failed"] == 0
        assert stats["changed"] is True

        # The migrated figure loads with the current plotly version
        loaded = from_file(path)
        fig = loaded.graphs["map_fig"]
        trace_types = [t.type for t in fig.data]

        assert trace_types == ["scatter", "scattermap"]
        assert fig.layout.map.style == "open-street-map"

    def test_escalation_drops_unfixable_template(self, program):
        """Test that the template section is dropped when nothing else works"""
        pdir, st = program

        report = make_report(graphs={})
        path = st.method_run_report_path(report.uuid, MethodKind.TrainingOptimization)
        to_file(report, path)

        # A template layout with an unsupported nested property, that the
        # key level migration cannot fix
        fig_data = {
            "data": [{"x": [1, 2], "y": [3, 4], "type": "scatter"}],
            "layout": {
                "template": {"layout": {"xaxis": {"old_removed_prop": 1}}},
            },
        }

        blob = base64.b64encode(
            zlib.compress(json.dumps(fig_data).encode("utf-8"))
        ).decode("ascii")

        with open(path) as fhandle:
            data = json.load(fhandle)
        data["graphs"]["fig"] = blob
        with open(path, "w") as fhandle:
            json.dump(data, fhandle)

        stats = migrate_report_graphs(path)

        assert stats["migrated"] == 1
        assert stats["failed"] == 0
        assert stats["changed"] is True

        # The migrated figure loads, and its template section was dropped
        loaded = from_file(path)
        assert len(loaded.graphs["fig"].data) == 1

        blob = _read_report_blob(path, "fig")
        stored_fig_data = json.loads(zlib.decompress(base64.b64decode(blob)).decode("utf-8"))
        assert "template" not in stored_fig_data["layout"]


def _read_report_blob(report_path: Path, graph_id: str) -> str:
    """Get the raw encoded blob of a graph from a report file"""

    with open(report_path) as fhandle:
        data = json.load(fhandle)

    return data["graphs"][graph_id]
