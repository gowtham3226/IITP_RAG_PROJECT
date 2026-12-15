"""Regression tests for source freshness and grounded answer validation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from rag_assistant.rag_pipeline import RAGPipeline


class RAGRegressionTests(unittest.TestCase):
    def test_source_manifest_detects_same_filename_content_changes(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            source = data_dir / "leave_policy.txt"
            source.write_text("Annual leave is 18 days.", encoding="utf-8")

            with patch("rag_assistant.rag_pipeline.config.DATA_DIR", data_dir):
                first_manifest = RAGPipeline._source_manifest()
                source.write_text("Annual leave is 20 days.", encoding="utf-8")
                second_manifest = RAGPipeline._source_manifest()

        self.assertEqual(first_manifest.keys(), second_manifest.keys())
        self.assertNotEqual(first_manifest, second_manifest)

    def test_verifier_accepts_explicit_supported_true(self) -> None:
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.chat_model = Mock()
        pipeline.chat_model.invoke.return_value = Mock(
            content=json.dumps({"supported": True})
        )

        self.assertTrue(
            pipeline.verify_answer(
                "How many annual leave days?",
                "Full-time employees receive 18 days of annual leave.",
                "Full-time employees receive 18 days of annual leave.",
            )
        )

    def test_verifier_rejects_unsupported_answer(self) -> None:
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.chat_model = Mock()
        pipeline.chat_model.invoke.return_value = Mock(
            content=json.dumps({"supported": False})
        )

        self.assertFalse(
            pipeline.verify_answer(
                "How many annual leave days?",
                "Full-time employees receive 18 days of annual leave.",
                "Full-time employees receive 25 days of annual leave.",
            )
        )

    def test_verifier_fails_closed_on_malformed_response(self) -> None:
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.chat_model = Mock()
        pipeline.chat_model.invoke.return_value = Mock(content="Probably supported.")

        self.assertFalse(
            pipeline.verify_answer("Question?", "Evidence.", "Answer.")
        )

    def test_answer_generation_rejects_truncated_model_output(self) -> None:
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.chat_model = Mock()
        pipeline.chat_model.invoke.return_value = Mock(
            content="Annual leave is",
            response_metadata={"finish_reason": "MAX_TOKENS"},
        )

        with self.assertRaisesRegex(RuntimeError, "output-token limit"):
            pipeline.generate_answer("How much leave?", "Policy says 18 days.")

    def test_sources_include_file_page_and_relevance_metadata(self) -> None:
        pipeline = RAGPipeline.__new__(RAGPipeline)
        source = Document(
            page_content="Full-time employees receive 18 days of annual leave.",
            metadata={"source": "leave_policy.pdf", "page": 2, "chunk_id": 1},
        )

        result = pipeline.format_sources([(source, 0.91)])

        self.assertEqual(
            result,
            [
                {
                    "source": "leave_policy.pdf",
                    "page": 2,
                    "section": None,
                    "score": 0.91,
                    "preview": "Full-time employees receive 18 days of annual leave.",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
