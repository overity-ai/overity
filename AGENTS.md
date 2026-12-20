# Development Commands

This file documents the commands used for development tasks in the Overity.ai project.

## Type Checking
- `just lint-types`: Run mypy for type checking.

## Linting and Formatting
- `just lint-rules`: Lint the code using ruff.
- `just lint-format`: Format the code using black.

## Documentation
- `just docs`: Build the project documentation using mkdocs.

## Project Structure

The `src/overity` folder contains the following subfolders:

- `api`: API definition that can be used in overity methods
- `backend`: Internal operations
- `bench`: Bench abstraction definition
- `exchange`: Exchange file parsers and encoders
- `frontend`: CLI related code
- `model`: Data structures (especially dataclasses) definition
- `storage`: Storage abstractions definition

## Testing

Test code is available in the `tests` folder

To run the full test suite with coverage measurement, use the `just test` command

To run tests with a specific python version, indicate it as a recipe parameter, for instance: `just test 3.12`

To run tests for all supported python versions and print a summary table, use the `just test-all` command

To run a subset of the tests, or pass extra pytest arguments, use the `just pytest` recipe:

- `just pytest tests/test_api.py`: run a single test file
- `just pytest tests/test_api.py::test_name`: run a single test function
- `just pytest -k "pattern"`: run tests matching the given pattern
- `just pytest -n auto`: run tests in parallel using pytest-xdist
