"""Tests for persisting uploaded knowledge-base documents."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_assistant.uploads import save_uploaded_files


class UploadPersistenceTests(unittest.TestCase):
    def test_saves_multiple_files_and_only_reports_changed_contents(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            upload_dir = Path(temporary_directory) / "uploads"
            files = [
                ("policy.pdf", b"pdf contents"),
                ("handbook.docx", b"docx contents"),
                ("notes.txt", b"text contents"),
            ]

            paths, changed_paths = save_uploaded_files(files, upload_dir)
            repeated_paths, repeated_changes = save_uploaded_files(
                files,
                upload_dir,
            )

            self.assertEqual(len(paths), 3)
            self.assertEqual(repeated_paths, paths)
            self.assertEqual(changed_paths, paths)
            self.assertEqual(repeated_changes, [])
            self.assertEqual(
                [path.read_bytes() for path in paths],
                [content for _, content in files],
            )

    def test_sanitizes_uploaded_filename_to_its_basename(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            upload_dir = Path(temporary_directory) / "uploads"

            paths, _ = save_uploaded_files(
                [("../policy.txt", b"policy")],
                upload_dir,
            )

            self.assertEqual(paths, [upload_dir / "policy.txt"])
            self.assertEqual(paths[0].read_bytes(), b"policy")


if __name__ == "__main__":
    unittest.main()
