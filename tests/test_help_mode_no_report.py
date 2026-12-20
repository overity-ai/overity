"""
Unit tests for help mode functionality - ensures no report is created when --help is requested
"""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from overity.backend.flow import init, exit_handler, _is_help_requested
from overity.backend.flow.ctx import FlowCtx, RunMode
from overity.model.general_info.method import MethodKind


class TestHelpModeNoReport:
    """Test cases for help mode functionality"""

    def test_is_help_requested_with_help_flag(self):
        """Test that _is_help_requested detects --help flag."""
        with patch('overity.backend.flow.sys.argv', ['script.py', '--help']):
            assert _is_help_requested() is True

    def test_is_help_requested_with_short_help_flag(self):
        """Test that _is_help_requested detects -h flag."""
        with patch('overity.backend.flow.sys.argv', ['script.py', '-h']):
            assert _is_help_requested() is True

    def test_is_help_requested_without_help_flag(self):
        """Test that _is_help_requested returns False when no help flag."""
        with patch('overity.backend.flow.sys.argv', ['script.py', '--option', 'value']):
            assert _is_help_requested() is False

    def test_is_help_requested_with_empty_argv(self):
        """Test that _is_help_requested handles empty argv."""
        with patch('overity.backend.flow.sys.argv', ['script.py']):
            assert _is_help_requested() is False

    def test_exit_handler_skips_report_in_help_mode(self):
        """Test that exit_handler skips report saving in help mode."""
        # Create mock context in help mode
        mock_ctx = Mock()
        mock_ctx.help_mode = True
        mock_ctx.method_kind = MethodKind.TrainingOptimization
        mock_ctx.exceptions = []
        mock_ctx.bench_instance = None

        # Mock stdout
        mock_stdout = Mock()
        mock_ctx.stdout = mock_stdout

        with patch('overity.backend.flow.report_json.to_file') as mock_to_file:
            with patch('overity.backend.flow.log') as mock_log:
                # Call exit_handler
                exit_handler(mock_ctx)

                # Verify report was NOT saved
                mock_to_file.assert_not_called()

                # Verify stdout was NOT written to
                mock_stdout.write.assert_not_called()

                # Verify log message about help mode
                mock_log.info.assert_any_call("Exiting method execution")
                mock_log.info.assert_any_call("Help mode - skipping report save")

    def test_exit_handler_saves_report_in_normal_mode(self):
        """Test that exit_handler saves report in normal mode."""
        # Create mock context NOT in help mode
        mock_ctx = Mock()
        mock_ctx.help_mode = False
        mock_ctx.method_kind = MethodKind.TrainingOptimization
        mock_ctx.exceptions = []
        mock_ctx.bench_instance = None

        # Mock report
        mock_report = Mock()
        mock_report.uuid = "test-uuid-123"
        mock_report.status = None
        mock_report.date_ended = None
        mock_report.traceability_graph = []
        mock_ctx.report = mock_report

        # Mock storage
        mock_storage = Mock()
        mock_storage.method_run_report_path.return_value = Path("/test/report.json")
        mock_ctx.storage = mock_storage

        # Mock stdout
        mock_stdout = Mock()
        mock_ctx.stdout = mock_stdout

        with patch('overity.backend.flow.report_json.to_file') as mock_to_file:
            # Call exit_handler
            exit_handler(mock_ctx)

            # Verify report WAS saved
            mock_to_file.assert_called_once()

            # Verify stdout WAS written to
            mock_stdout.write.assert_called_once_with("test-uuid-123\n")


class TestFlowCtxHelpMode:
    """Test cases for FlowCtx help_mode attribute"""

    def test_flow_ctx_has_help_mode_attribute(self):
        """Test that FlowCtx has help_mode attribute."""
        ctx = FlowCtx.default()
        assert hasattr(ctx, 'help_mode')
        assert ctx.help_mode is False

    def test_flow_ctx_help_mode_can_be_set(self):
        """Test that FlowCtx help_mode can be set."""
        ctx = FlowCtx.default()
        ctx.help_mode = True
        assert ctx.help_mode is True
