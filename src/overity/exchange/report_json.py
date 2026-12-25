"""
Overity.ai report encoder/decoder
=================================

**April 2025**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import shutil
import zlib
from datetime import datetime as dt
from pathlib import Path
from typing import Any

import plotly.graph_objects
import plotly.graph_objs.layout
import plotly.graph_objs.layout.template
import plotly.io

from overity.model.general_info.method import MethodAuthor, MethodInfo, MethodKind
from overity.model.report import (
    MethodExecutionStage,
    MethodExecutionStatus,
    MethodReport,
    MethodReportLogItem,
)
from overity.model.report.metrics import Metric
from overity.model.report.metrics import from_data as metrics_from_data
from overity.model.report.table import Table
from overity.model.traceability import (
    ArtifactGraph,
    ArtifactKey,
    ArtifactKind,
    ArtifactLink,
    ArtifactLinkKind,
)

log = logging.getLogger("exchange.report_json")

# --------------------------- Encoder


def _encode_method_author(author: MethodAuthor) -> dict[str, str]:
    x = {
        "name": author.name,
        "email": author.email,
    }

    if author.contribution is not None:
        x["contribution"] = author.contribution

    return x


def _encode_method_info(method: MethodInfo) -> dict[str, Any]:
    x = {
        "slug": method.slug,
        "kind": method.kind.value,
        "display_name": method.display_name,
        "authors": [_encode_method_author(x) for x in method.authors],
        "metadata": method.metadata,
    }

    if method.description:
        x["description"] = method.description

    if method.path:
        x["path"] = str(method.path)

    return x


def _encode_artifact_key(x: ArtifactKey) -> dict[str, str]:
    return {
        "kind": x.kind.value,
        "id": x.id,
    }


def _encode_traceability_graph(gr: ArtifactGraph) -> dict[str, Any]:
    def do_item(x):
        return {
            "a": _encode_artifact_key(x.a),
            "b": _encode_artifact_key(x.b),
            "kind": x.kind.value,
        }

    return {
        "links": [do_item(link) for link in gr.links],
        "metadata": [
            {
                "kind": key.kind.value,
                "id": key.id,
                "data": data,
            }
            for key, data in gr.metadata.items()
        ],
    }


def _encode_logs(x: list[MethodReportLogItem]) -> list[dict[str, Any]]:
    def do_item(x):
        return {
            "dt": x.timestamp.isoformat(),
            "severity": x.severity,
            "source": x.source,
            "message": x.message,
        }

    return [do_item(item) for item in x]


def _encode_metrics(x: dict[str, Metric]) -> dict[str, Any]:
    return {k: v.data() for k, v in x.items()}


def _encode_epoch_metrics(x: dict[int, dict[str, Metric]]):
    return {str(k): _encode_metrics(v) for k, v in x.items()}


def _encode_graph(x: plotly.graph_objects.Figure) -> str:
    json_str = plotly.io.to_json(x)
    gz_data = zlib.compress(json_str.encode("utf-8"))
    b64_data = base64.b64encode(gz_data)

    return b64_data.decode("ascii")


def _encode_graphs(graphs: dict[str, plotly.graph_objects.Figure]) -> dict[str, str]:
    return {
        graph_id: _encode_graph(graph_data) for graph_id, graph_data in graphs.items()
    }


def _encode_table(table: Table) -> dict[str, Any]:
    return {
        "identifier": table.identifier,
        "caption": table.caption,
        "columns": table.columns,
        "rows": table.rows,
    }


def _encode_tables(tables: dict[str, Table]) -> dict[str, dict[str, Any]]:
    return {
        table_id: _encode_table(table_data) for table_id, table_data in tables.items()
    }


def to_file(report: MethodReport, path: Path):
    output_obj = {
        "uuid": report.uuid,
        "program": report.program,
        "date_started": report.date_started.isoformat(),
        "date_ended": report.date_ended.isoformat(),
        "stage": report.stage.value,
        "status": report.status.value,
        "environment": report.environment,
        "context": report.context,
        "method_info": _encode_method_info(report.method_info),
        "traceability_graph": _encode_traceability_graph(report.traceability_graph),
        "logs": _encode_logs(report.logs),
        "metrics": _encode_metrics(report.metrics or {}),
        "epoch_metrics": _encode_epoch_metrics(report.epoch_metrics or {}),
        "graphs": _encode_graphs(report.graphs or {}),
        "tables": _encode_tables(report.tables or {}),
        # outputs TODO #
    }

    with open(path, "w") as fhandle:
        json.dump(output_obj, fhandle)


# --------------------------- Decoder


def _parse_method_author(data: dict[str, str]) -> MethodAuthor:
    return MethodAuthor(
        name=data["name"],
        email=data["email"],
        contribution=data.get("contribution", None),
    )


def _parse_method_info(data: dict[str, Any]) -> MethodInfo:
    return MethodInfo(
        slug=data["slug"],
        kind=MethodKind(data["kind"]),
        display_name=data["display_name"],
        authors=[_parse_method_author(x) for x in data["authors"]],
        metadata=data["metadata"],
        description=data.get("description", None),
        path=Path(data["path"]) if data.get("path") else None,
    )


def _parse_artifact_key(data: dict[str, Any]) -> ArtifactKey:
    return ArtifactKey(kind=ArtifactKind(data["kind"]), id=data["id"])


def _parse_traceability_graph(data: dict[str, Any]) -> ArtifactGraph:
    def process_item(x):
        return ArtifactLink(
            a=_parse_artifact_key(x["a"]),
            b=_parse_artifact_key(x["b"]),
            kind=ArtifactLinkKind(x["kind"]),
        )

    def process_metadata(metadata_list):
        parsed_dict = {
            _parse_artifact_key(item): item["data"] for item in metadata_list
        }
        return parsed_dict

    return ArtifactGraph(
        links={process_item(link) for link in data["links"]},
        metadata=process_metadata(data["metadata"]),
    )


def _parse_logs(data: list[dict[str, Any]]) -> list[MethodReportLogItem]:
    def process_item(x):
        return MethodReportLogItem(
            timestamp=dt.fromisoformat(x["dt"]),
            severity=x["severity"],
            source=x["source"],
            message=x["message"],
        )

    return [process_item(item) for item in data]


def _parse_metrics(data: dict[str, dict[str, Any]]) -> dict[str, Metric]:
    return {k: metrics_from_data(v) for k, v in data.items()}


def _parse_epoch_metrics(
    data: dict[int, dict[str, dict[str, any]]],
) -> dict[int, dict[str, Metric]]:
    return {int(k): _parse_metrics(v) for k, v in data.items()}


def _parse_graph(data: str) -> plotly.graph_objects.Figure:
    gz_bytes = base64.b64decode(data)
    json_str = zlib.decompress(gz_bytes).decode("utf-8")

    pl_fig = plotly.io.from_json(json_str)

    return pl_fig


def _parse_graphs(data: dict[str, str]):
    output = {}

    for graph_id, graph_data in data.items():
        try:
            output[graph_id] = _parse_graph(graph_data)
        except ValueError:
            # The graph may have been created with another plotly version, with
            # unsupported figures. Use an empty figure instead, so that the rest
            # of the report can still be loaded
            log.warning(
                f"Failed to load graph '{graph_id}' with current plotly version,"
                " using an empty figure instead"
            )
            output[graph_id] = plotly.graph_objects.Figure()

    return output


# --------------------------- Graph migration

# Mapbox-based trace types removed in plotly 6, and their maplibre counterparts
_RENAMED_TRACE_TYPES = {
    "scattermapbox": "scattermap",
    "choroplethmapbox": "choroplethmap",
    "densitymapbox": "densitymap",
}


def migrate_graph_data(fig_data: dict[str, Any]) -> dict[str, Any]:
    """Migrate an encoded plotly figure to the current plotly version format

    The input dict is not modified, a migrated copy is returned.

    The following migrations are applied:

    - Remove template data entries that are not supported anymore. Template
      data entries only hold default style information for trace types
    - Migrate mapbox-based elements to their maplibre counterparts, as
      plotly 6 removed mapbox-based traces and layout sections. Properties
      that are not supported by the maplibre counterparts are removed
    - Remove template layout entries that are not supported anymore
    """

    data = copy.deepcopy(fig_data)

    layout = data.get("layout")

    if isinstance(layout, dict):
        # -> Migrate the template section
        template = layout.get("template")

        if isinstance(template, dict):
            # --> Template data entries
            template_data = template.get("data")

            if isinstance(template_data, dict):
                valid_props = plotly.graph_objs.layout.template.Data._valid_props

                for key in [k for k in template_data if k not in valid_props]:
                    del template_data[key]

            # --> Template layout entries
            template_layout = template.get("layout")

            if isinstance(template_layout, dict):
                if "mapbox" in template_layout and "map" not in template_layout:
                    template_layout["map"] = template_layout.pop("mapbox")

                valid_props = plotly.graph_objects.Layout._valid_props

                for key in [k for k in template_layout if k not in valid_props]:
                    del template_layout[key]

        # -> Migrate mapbox-based traces
        traces = data.get("data")

        if isinstance(traces, list):
            for trace in traces:
                if not isinstance(trace, dict):
                    continue

                trace_type = trace.get("type")

                if trace_type in _RENAMED_TRACE_TYPES:
                    new_type = _RENAMED_TRACE_TYPES[trace_type]
                    trace["type"] = new_type

                    # Remove trace properties that are not supported by the
                    # new trace type
                    trace_cls = getattr(plotly.graph_objects, new_type.title(), None)

                    if trace_cls is not None and hasattr(trace_cls, "_valid_props"):
                        invalid_keys = [
                            k
                            for k in trace
                            if k != "type" and k not in trace_cls._valid_props
                        ]

                        for key in invalid_keys:
                            del trace[key]

        # -> Migrate the layout mapbox section
        if "mapbox" in layout and "map" not in layout:
            layout["map"] = layout.pop("mapbox")

        # -> Remove properties that are not supported by the maplibre map
        # section
        map_section = layout.get("map")

        if isinstance(map_section, dict):
            valid_props = plotly.graph_objs.layout.Map._valid_props

            for key in [k for k in map_section if k not in valid_props]:
                del map_section[key]

    return data


def _migrate_and_load(fig_data: dict[str, Any]) -> dict[str, Any] | None:
    """Migrate figure data and return a version that can be loaded with the
    current plotly version, or None if loading still fails
    """

    migrated = migrate_graph_data(fig_data)

    try:
        plotly.io.from_json(json.dumps(migrated))
        return migrated
    except ValueError:
        pass

    # The figure still fails to load: drop the whole template section, which
    # only holds default style information, and try again
    escalated = copy.deepcopy(migrated)

    layout = escalated.get("layout")

    if isinstance(layout, dict):
        layout.pop("template", None)

    try:
        plotly.io.from_json(json.dumps(escalated))
        return escalated
    except ValueError:
        return None


def _exc_msg(exc: Exception) -> str:
    """Get a short, one line message for an exception"""

    lines = str(exc).splitlines()
    return lines[0] if lines else repr(exc)


def _decode_graph_blob(blob: str) -> dict[str, Any]:
    gz_bytes = base64.b64decode(blob)
    json_str = zlib.decompress(gz_bytes).decode("utf-8")

    return json.loads(json_str)


def _encode_graph_data(fig_data: dict[str, Any]) -> str:
    json_str = json.dumps(fig_data)
    gz_data = zlib.compress(json_str.encode("utf-8"))

    return base64.b64encode(gz_data).decode("ascii")


def migrate_report_graphs(
    path: Path, backup: bool = False, dry_run: bool = False
) -> dict[str, Any]:
    """Migrate the graphs of a report file to the current plotly version format

    Only graphs that can be loaded with the current plotly version after
    migration are rewritten. Graphs that fail to load, whatever the reason,
    are left untouched: the report loader falls back to an empty figure
    for those.

    Args:
        path: Path to the report json file
        backup: If True, write a backup of the original file as
                '<report>.json.bak' before rewriting it
        dry_run: If True, do not modify any file, only compute what would
                 be migrated

    Returns:
        A dict with statistics: 'graphs' (total graph count), 'migrated'
        (count of migrated graphs), 'failed' (count of graphs that still
        fail to load after migration), and 'changed' (True if the report
        file has been migrated, or would be with dry_run disabled)
    """

    path = Path(path)
    log.info(f"Migrate graphs of report file {path!s}")

    with open(path) as fhandle:
        data = json.load(fhandle)

    stats = {"graphs": 0, "migrated": 0, "failed": 0, "changed": False}

    graphs = data.get("graphs", {})
    stats["graphs"] = len(graphs)

    for graph_id, blob in graphs.items():
        try:
            # -> Decode the graph blob
            fig_data = _decode_graph_blob(blob)

            # -> Migrate the figure data, falling back to dropping the whole
            # template section if the migrated figure still fails to load
            migrated = _migrate_and_load(fig_data)

            if migrated is None:
                raise ValueError(
                    "Graph still fails to load with current plotly version after migration"
                )

            # -> Rewrite the graph blob if migration changed something
            if migrated != fig_data:
                graphs[graph_id] = _encode_graph_data(migrated)
                stats["migrated"] += 1
                stats["changed"] = True

        except Exception as exc:
            log.warning(
                f"Failed to migrate graph '{graph_id}' in {path!s}: {_exc_msg(exc)}"
            )
            stats["failed"] += 1
            continue

    # -> Rewrite the report file if needed
    if stats["changed"] and not dry_run:
        if backup:
            backup_path = Path(str(path) + ".bak")
            shutil.copy2(path, backup_path)
            log.info(f"Backup of original report written to {backup_path!s}")

        with open(path, "w") as fhandle:
            json.dump(data, fhandle)

    return stats


def _parse_table(data: dict[str, Any]) -> Table:
    return Table(
        identifier=data["identifier"],
        caption=data["caption"],
        columns=tuple(str(col) for col in data["columns"]),
        rows=tuple(tuple(row) for row in data["rows"]),
    )


def _parse_tables(data: dict[str, dict[str, Any]]) -> dict[str, Table]:
    return {table_id: _parse_table(table_data) for table_id, table_data in data.items()}


def from_file(path: Path):
    path = Path(path)

    with open(path, "r") as fhandle:
        data = json.load(fhandle)

    # TODO: Schema validation
    out_report = MethodReport(
        uuid=data["uuid"],
        program=data["program"],
        date_started=dt.fromisoformat(data["date_started"]),
        date_ended=dt.fromisoformat(data["date_ended"]),
        stage=MethodExecutionStage(data["stage"]),
        status=MethodExecutionStatus(data["status"]),
        environment=data["environment"],
        context=data["context"],
        method_info=_parse_method_info(data["method_info"]),
        traceability_graph=_parse_traceability_graph(data["traceability_graph"]),
        logs=_parse_logs(data["logs"]),
        metrics=_parse_metrics(data["metrics"]),
        epoch_metrics=_parse_epoch_metrics(data["epoch_metrics"]),
        graphs=_parse_graphs(data.get("graphs", {})),
        tables=_parse_tables(data.get("tables", {})),
        outputs=None,  # TODO: Parse outputs
    )

    return out_report
