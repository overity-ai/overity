"""
Overity.ai model backend features
=================================

**April 2025**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

import logging
from pathlib import Path

from overity.storage.local import LocalStorage

log = logging.getLogger("backend.model")


def list_models(program_path: Path | str):
    """List the current available models"""

    program_path = Path(program_path).resolve()

    log.info(f"List models from program {program_path}")
    st = LocalStorage(program_path)

    models, errors = st.models()

    return models, errors


def model_file_extract(program_path: Path | str, slug: str, target_folder: Path):
    """Extract the model file of a given model slug to a target folder

    The model archive file contains the model file, and additional metadata
    and attachments. Only the model file is extracted to the target folder.

    Returns:
        A tuple of (metadata, path to the extracted model file)
    """

    program_path = Path(program_path).resolve()

    log.info(f"Extract model file for model {slug} from program {program_path}")
    st = LocalStorage(program_path)

    return st.model_file_get(slug, target_folder)
