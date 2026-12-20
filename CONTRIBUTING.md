Contributing
============

Suggest a new feature
---------------------

If you like to see a new feature, feel free to open an issue. We shall look if it can be planned on an upcoming version if it matches the scheduled roadmap.

Submitting code changes
-----------------------

Submitting code changes follow the usual procedure:

1. Fork the repo
2. Make your changes
3. Make sure your changes follow the required code rules and format, more info below
4. Submit a PR

Please make sure to attach your PR with an existing issue, or create a new one.


Development
-----------

### Environment

The development environment is managed by the [Nix](https://nixos.org/) flake available at the root of the repository. It provides all the tools required to work on the project. Nix shall be installed on your system, with flakes support enabled.

To enter the development environment, run from the repository root:

```
nix develop
```

### Tools

Inside the development environment, the project relies on the following tools:

- `uv`: Python project and dependency management, virtual environments, packaging;
- `just`: task runner exposing the common development commands.

Python dependencies, including development tooling, are declared in the `pyproject.toml` file, and pinned in the `uv.lock` lock file. The first time you enter the environment, and each time the dependencies change, synchronize the virtual environment using:

```
just uv sync
```

### Commands

The common development tasks are exposed as `just` recipes:

#### Documentation

Build the project documentation using `mkdocs`:

```
just docs
```

Generated documentation shall be available in the `site` output folder.

#### Tests

Run the test suite, with coverage measurement enabled:

```
just test
```

The default Python version is used. To run the tests with another supported Python version, indicate it as a recipe parameter:

```
just test 3.12
```

To run the tests for all supported Python versions and print a summary table:

```
just test-all
```

#### Type checking

Run the `mypy` type checker on the source code:

```
just lint-types
```

#### Linting and formatting

Lint the code using `ruff`:

```
just lint-rules
```

Format the code using `black`:

```
just lint-format
```

Check that source file headers follow the required format (see below):

```
just lint-headers
```

#### Packaging

Build the project package:

```
just build
```

The `just uv` recipe may also be used to pass any command to `uv`, for instance:

```
just uv run python
```

### File header

Each Python source file shall include a module docstring following the header format below. This header is checked by the `just lint-headers` command:

```
[Main file title]
=================

**[Month] [year]**

- [Your Name] ([your email])

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.

Optional file description and documentation
```

Here is a complete example:

```
"""
This file is here for this
==========================

**August 2025**

- John Doe (john.doe@mail.com) : Initial version

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.

This is the optional file description.
"""
```

Please note that:

- The `=` underline shall be as long as the title text;
- The date shall use the English month name, and a four digit year;
- An optional contribution note may be added after each author's mail, after a colon;
- The license block shall match exactly the text shown above.

You can omit your mail if you do not want to share it.
