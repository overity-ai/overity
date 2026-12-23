"""
Unit tests for model view_cmd.py
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from argparse import ArgumentParser, Namespace

from overity.frontend.model.view_cmd import setup_parser, run
from overity.model.ml_model.metadata import MLModelMetadata, MLModelAuthor
from overity.errors import ModelNotFound, ProgramNotFound


class TestModelViewCmd:
    def test_setup_parser(self):
        """Test that the parser is set up correctly."""
        parser = ArgumentParser()
        subparsers = parser.add_subparsers()

        # Setup the view command parser
        setup_parser(subparsers)

        # Test basic argument parsing
        args = parser.parse_args(["view", "test_model"])

        assert args.slug == "test_model"

    def test_setup_parser_alias(self):
        """Test that the view command is available through its alias."""
        parser = ArgumentParser()
        subparsers = parser.add_subparsers()

        # Setup the view command parser
        setup_parser(subparsers)

        # Parse using the "v" alias
        args = parser.parse_args(["v", "test_model"])

        assert args.slug == "test_model"

    @patch("overity.frontend.model.view_cmd.sys.exit")
    def test_run_netron_not_installed(self, mock_exit, capsys):
        """Test that the command fails with an explicit message when netron is not installed."""

        # Simulate a missing netron package: a None entry in sys.modules
        # makes "import netron" raise an ImportError
        with patch.dict("sys.modules", {"netron": None}):
            args = Namespace(slug="test_model")

            run(args)

        # Check the command exited with an error code
        mock_exit.assert_called_once_with(1)

        # Check an explicit message is displayed
        captured = capsys.readouterr()
        assert "netron" in captured.out
        assert "overity[netron]" in captured.out

    def test_run_view_model(self):
        """Test that the model file is extracted and served with netron."""

        metadata = MLModelMetadata(
            name="Test Model",
            version="1.0.0",
            authors=[MLModelAuthor(name="John Doe", email="john@example.com")],
            maintainers=[],
            target="test-target",
            exchange_format="onnx",
            model_file="model.onnx",
        )

        model_path = Path("/tmp/whatever/model.onnx")

        with patch(
            "overity.frontend.model.view_cmd.b_program.find_current"
        ) as mock_find_program, patch(
            "overity.frontend.model.view_cmd.b_model.model_file_extract"
        ) as mock_extract:
            mock_find_program.return_value = Path("/test/program")
            mock_extract.return_value = (metadata, model_path)

            # Inject a mock netron module, as the command imports it lazily
            mock_netron = MagicMock()

            with patch.dict("sys.modules", {"netron": mock_netron}):
                args = Namespace(slug="test_model")

                run(args)

            # Check the model file was extracted from the program storage
            mock_find_program.assert_called_once_with(start_path=Path.cwd())
            mock_extract.assert_called_once()

            # Check netron was started on the extracted model file
            mock_netron.start.assert_called_once_with(str(model_path))
            mock_netron.wait.assert_called_once()

    def test_run_model_not_found(self):
        """Test that a ModelNotFound error is handled gracefully."""

        with patch(
            "overity.frontend.model.view_cmd.b_program.find_current"
        ) as mock_find_program, patch(
            "overity.frontend.model.view_cmd.b_model.model_file_extract"
        ) as mock_extract:
            mock_find_program.return_value = Path("/test/program")
            mock_extract.side_effect = ModelNotFound("test_model")

            # Inject a mock netron module, as the command imports it lazily
            with patch.dict("sys.modules", {"netron": MagicMock()}):
                args = Namespace(slug="test_model")

                # Should not raise, the error is caught and logged
                run(args)

    def test_run_program_not_found(self):
        """Test that a ProgramNotFound error is handled gracefully."""

        with patch(
            "overity.frontend.model.view_cmd.b_program.find_current"
        ) as mock_find_program:
            mock_find_program.side_effect = ProgramNotFound(Path.cwd(), recursive=False)

            # Inject a mock netron module, as the command imports it lazily
            with patch.dict("sys.modules", {"netron": MagicMock()}):
                args = Namespace(slug="test_model")

                # Should not raise, the error is caught and logged
                run(args)
