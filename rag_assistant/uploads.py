"""Persist uploaded source files in the local knowledge-base directory."""

from pathlib import Path
from typing import Iterable


def save_uploaded_files(
    uploads: Iterable[tuple[str, bytes]],
    upload_dir: Path,
) -> tuple[list[Path], list[Path]]:
    """Save uploads and return selected paths and paths with changed contents."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    selected_paths: list[Path] = []
    changed_paths: list[Path] = []

    for filename, content in uploads:
        path = upload_dir / Path(filename).name
        if not path.exists() or path.read_bytes() != content:
            path.write_bytes(content)
            changed_paths.append(path)
        if path not in selected_paths:
            selected_paths.append(path)

    return selected_paths, changed_paths
