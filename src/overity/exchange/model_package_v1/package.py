"""
ML Model packaging tools
========================

**December 2024**

- Florian Dupeyron (florian.dupeyron@elsys-design.com)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""

from __future__ import annotations

import json
import tarfile
import tempfile
from pathlib import Path

from overity.errors import MalformedModelPackage
from overity.exchange import integrity
from overity.exchange.model_package_v1 import metadata as ml_metadata
from overity.model.ml_model.attachment import AttachmentMetadata, ExtractedAttachment
from overity.model.ml_model.metadata import MLModelMetadata
from overity.model.ml_model.package import MLModelPackage


def package_archive_create(model_data: MLModelPackage, output_path: Path):
    output_path = Path(output_path)

    with tempfile.NamedTemporaryFile(delete_on_close=False) as fhandle:
        # Encode metadata to JSON temporary file
        fhandle.close()  # File will be reopened by exchange encoding
        ml_metadata.to_file(model_data.metadata, fhandle.name)

        # Create output archive
        with tarfile.open(output_path, "w:gz") as archive:
            # Add model metadata
            archive.add(fhandle.name, arcname="model-metadata.json")

            # Add model file
            archive.add(
                model_data.model_file_path, arcname=model_data.metadata.model_file
            )

            # Add attachments
            for att in model_data.attachments_files:
                archive.add(str(att), arcname=f"attachments/{att.name}")

            # Add inference example folder
            if model_data.example_implementation_path is not None:
                archive.add(model_data.example_implementation_path, "inference-example")

    # -> fhandle file is removed automatically when exiting the with... clause
    return integrity.file_sha256(output_path)


def _process_metadata(archive_path: Path, tf: tarfile.TarFile):
    """Utility function to load metadata from archive file"""

    try:
        info_json = tf.getmember("model-metadata.json")
    except KeyError:
        raise MalformedModelPackage(archive_path, "No model-metadata.json file")

    with tf.extractfile(info_json) as fhandle:
        data = json.load(fhandle)

    return ml_metadata.from_dict(data)


def _process_model_file(
    archive_path: Path,
    tf: tarfile.TarFile,
    metadata: MLModelMetadata,
    target_folder: Path,
):
    target_folder = Path(target_folder)

    try:
        model_file = tf.getmember(metadata.model_file)
    except KeyError:
        raise MalformedModelPackage(
            archive_path,
            f"Indicated model_file, '{metadata.model_file}', is not found in archive",
        )

    with (
        open(target_folder / metadata.model_file, "wb") as ftarget,
        tf.extractfile(model_file) as fmod,
    ):
        ftarget.write(fmod.read())
        ftarget.flush()


def _process_attachment(
    archive_path: Path,
    tf: tarfile.TarFile,
    target_folder: Path,
    att_meta: AttachmentMetadata,
) -> ExtractedAttachment:
    try:
        att_file = tf.getmember(f"attachments/{att_meta.filename}")
    except KeyError:
        raise MalformedModelPackage(
            archive_path, f"Attachment '{att_meta.filename}' not found in archive file"
        )

    target_path = target_folder / att_meta.filename

    with open(target_path, "wb") as ftarget, tf.extractfile(att_file) as fatt:
        ftarget.write(fatt.read())
        ftarget.flush()

    return ExtractedAttachment(
        meta=att_meta,
        path=target_path,
    )


def metadata_load(archive_path: Path) -> MLModelMetadata:
    """Load only metadata from archive path"""

    archive_path = Path(archive_path)

    with tarfile.open(archive_path, "r:gz") as archive:
        meta = _process_metadata(archive_path, archive)

    return meta


def model_load(
    archive_path: Path, target_folder: Path
) -> tuple[MLModelMetadata, dict[str, ExtractedAttachment]]:
    """Load model metadata from archive, and load model implementation in ftarget"""

    archive_path = Path(archive_path)
    target_folder = Path(target_folder)

    attachments_folder = target_folder / "attachments"

    with tarfile.open(archive_path, "r:gz") as archive:
        meta = _process_metadata(archive_path, archive)
        _process_model_file(archive_path, archive, meta, target_folder)

        attachments = {}

        # Process attachments if any
        if meta.attachments:
            attachments_folder.mkdir(parents=True)
            attachments = {
                att.filename: _process_attachment(
                    archive_path, archive, attachments_folder, att
                )
                for att in meta.attachments
            }

    return meta, attachments


def model_file_extract(
    archive_path: Path, target_folder: Path
) -> tuple[MLModelMetadata, Path]:
    """Load model metadata from archive, and extract only the model file to target_folder

    Returns:
        A tuple of (metadata, path to the extracted model file)
    """

    archive_path = Path(archive_path)
    target_folder = Path(target_folder)

    with tarfile.open(archive_path, "r:gz") as archive:
        meta = _process_metadata(archive_path, archive)

        try:
            model_file = archive.getmember(meta.model_file)
        except KeyError:
            raise MalformedModelPackage(
                archive_path,
                f"Indicated model_file, '{meta.model_file}', is not found in archive",
            )

        target_path = target_folder / meta.model_file

        with (
            open(target_path, "wb") as ftarget,
            archive.extractfile(model_file) as fmod,
        ):
            ftarget.write(fmod.read())
            ftarget.flush()

    return meta, target_path
