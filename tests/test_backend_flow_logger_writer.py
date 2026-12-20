"""
Unit tests for the LoggerWriter class in overity.backend.flow

LoggerWriter replaces sys.stdout/sys.stderr when a method runs. Some
libraries check whether the stream is a terminal by calling isatty(),
so the writer must expose a working isatty() method.
"""

import logging
from unittest.mock import Mock

from overity.backend.flow import LoggerWriter


class TestLoggerWriter:
    """Test cases for the LoggerWriter class"""

    def setup_method(self):
        """Set up test fixtures"""
        self.mock_logger = Mock(spec=logging.Logger)
        self.writer = LoggerWriter(self.mock_logger, logging.INFO)

    def test_isatty_returns_false(self):
        """Test that isatty() always returns False, since the writer is not a terminal"""
        assert self.writer.isatty() is False

    def test_isatty_returns_false_for_stderr_level(self):
        """Test that isatty() returns False regardless of the log level"""
        writer = LoggerWriter(self.mock_logger, logging.ERROR)
        assert writer.isatty() is False

    def test_replacing_sys_stdout_does_not_break_isatty_checks(self):
        """Test that code checking sys.stdout.isatty() keeps working when replaced by a LoggerWriter"""
        import sys
        from unittest.mock import patch

        original_stdout = sys.stdout
        try:
            with patch.object(sys, "stdout", self.writer):
                # Libraries such as tqdm, click or colorama call this to
                # detect a terminal; it must not raise and must be falsy
                assert sys.stdout.isatty() is False
        finally:
            sys.stdout = original_stdout

    def test_write_logs_message_at_configured_level(self):
        """Test that write() logs the message at the configured level"""
        self.writer.write("Hello world\n")
        self.mock_logger.log.assert_called_once_with(logging.INFO, "Hello world")

    def test_write_strips_whitespace(self):
        """Test that write() strips surrounding whitespace from the message"""
        self.writer.write("   Hello world   \n")
        self.mock_logger.log.assert_called_once_with(logging.INFO, "Hello world")

    def test_write_ignores_empty_messages(self):
        """Test that write() does not log empty messages (e.g. bare newlines from print)"""
        self.writer.write("\n")
        self.mock_logger.log.assert_not_called()

    def test_write_ignores_whitespace_only_messages(self):
        """Test that write() does not log whitespace-only messages"""
        self.writer.write("   \n")
        self.mock_logger.log.assert_not_called()

    def test_flush_is_noop(self):
        """Test that flush() can be called without raising"""
        self.writer.flush()

    def test_error_level_is_forwarded(self):
        """Test that a writer configured with ERROR level logs at ERROR level"""
        writer = LoggerWriter(self.mock_logger, logging.ERROR)
        writer.write("Something went wrong\n")
        self.mock_logger.log.assert_called_once_with(
            logging.ERROR, "Something went wrong"
        )
