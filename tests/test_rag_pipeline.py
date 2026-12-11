"""Focused tests for local hybrid retrieval and grounded-answer behavior."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from rag_assistant.document_processor import load_documents
from rag_assistant.error_guidance import get_quota_error_guidance
from rag_assistant.llm_client import ANSWER_MAX_OUTPUT_TOKENS, create_chat_model
from rag_assistant.rag_pipeline import RAGPipeline


class ErrorGuidanceTests(unittest.TestCase):
    def test_openai_no_credits_error_has_billing_guidance(self) -> None:
        guidance = get_quota_error_guidance(
            RuntimeError("RateLimitError: 429 - You have no credits remaining.")
        )

        self.assertIsNotNone(guidance)
        self.assertIn("OpenAI API credits", guidance[0])
        self.assertIn("billing", guidance[1])

    def test_gemini_daily_quota_guidance_is_preserved(self) -> None:
        guidance = get_quota_error_guidance(
            RuntimeError("ResourceExhausted: free_tier_requests limit exceeded")
        )

        self.assertIsNotNone(guidance)
        self.assertIn("Gemini", guidance[0])

    def test_unrelated_rate_limit_is_not_mislabeled_as_credit_exhaustion(self) -> None:
        guidance = get_quota_error_guidance(
            RuntimeError("RateLimitError: Too many requests; retry later.")
        )

        self.assertIsNone(guidance)


class DocumentLoadingTests(unittest.TestCase):
    def test_loads_supported_files_recursively_with_relative_source_paths(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            nested_dir = data_dir / "uploads"
            nested_dir.mkdir()
            (nested_dir / "policy.txt").write_text(
                "Employees receive paid annual leave.",
                encoding="utf-8",
            )

            documents = load_documents(data_dir)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["source"], "uploads/policy.txt")


class ModelClientTests(unittest.TestCase):
    @patch("rag_assistant.llm_client.require_api_key", return_value="test-key")
    @patch("rag_assistant.llm_client.ChatGoogleGenerativeAI")
    def test_gemini_chat_model_does_not_retry_exhausted_quota(
        self,
        chat_model_factory: Mock,
        _require_api_key: Mock,
    ) -> None:
        create_chat_model("gemini", "gemini-test-model", 0.2)

        self.assertEqual(chat_model_factory.call_args.kwargs["retries"], 0)
        self.assertEqual(
            chat_model_factory.call_args.kwargs["max_output_tokens"],
            ANSWER_MAX_OUTPUT_TOKENS,
        )

    @patch("rag_assistant.llm_client.require_api_key", return_value="test-key")
    @patch("rag_assistant.llm_client.ChatOpenAI")
    def test_openai_chat_model_limits_answer_length(
        self,
        chat_model_factory: Mock,
        _require_api_key: Mock,
    ) -> None:
        create_chat_model("openai", "gpt-test-model", 0.2)

        self.assertEqual(
            chat_model_factory.call_args.kwargs["max_tokens"],
            ANSWER_MAX_OUTPUT_TOKENS,
        )


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.top_k = 2
        self.pipeline.similarity_threshold = 0.35
        self.pipeline.documents = [
            Document(
                page_content="Employees receive twenty days of paid annual leave.",
                metadata={"source": "policies.pdf", "page": 1, "chunk_id": 1},
            ),
            Document(
                page_content="Use multi-factor authentication for company systems.",
                metadata={"source": "security.pdf", "page": 1, "chunk_id": 2},
            ),
            Document(
                page_content="The office cafeteria serves lunch each weekday.",
                metadata={"source": "handbook.pdf", "page": 2, "chunk_id": 3},
            ),
        ]
        self.pipeline.vector_store = Mock()

    def test_keyword_match_is_included_and_reranked_ahead_of_dense_mismatch(self) -> None:
        self.pipeline.vector_store.similarity_search_with_score.return_value = [
            (self.pipeline.documents[1], 0.5),
            (self.pipeline.documents[2], 0.8),
        ]

        results = self.pipeline.retrieve_documents("annual leave days")

        self.assertEqual(results[0][0].metadata["source"], "policies.pdf")
        self.assertGreaterEqual(results[0][1], 0.35)
        self.pipeline.vector_store.similarity_search_with_score.assert_called_once()

    def test_unrelated_query_is_rejected_by_relevance_threshold(self) -> None:
        self.pipeline.vector_store.similarity_search_with_score.return_value = [
            (self.pipeline.documents[1], 1.8),
            (self.pipeline.documents[2], 1.9),
        ]

        results = self.pipeline.filter_documents(
            self.pipeline.retrieve_documents("quantum spacecraft propulsion")
        )

        self.assertEqual(results, [])

    def test_missing_evidence_returns_refusal_without_calling_the_model(self) -> None:
        self.pipeline.retrieve_documents = Mock(return_value=[])
        self.pipeline.chat_model = Mock()

        result = self.pipeline.ask("What is the lunar travel allowance?")

        self.assertIn("could not find that information", result["answer"])
        self.assertEqual(result["sources"], [])
        self.pipeline.chat_model.invoke.assert_not_called()

    def test_answer_generation_reads_langchain_message_content(self) -> None:
        self.pipeline.chat_model = Mock()
        self.pipeline.chat_model.invoke.return_value = Mock(
            content="Employees receive 20 days of annual leave. [policies.pdf]"
        )

        answer = self.pipeline.generate_answer("How much leave?", "Policy text.")

        self.assertEqual(
            answer,
            "Employees receive 20 days of annual leave. [policies.pdf]",
        )

    def test_answer_generation_extracts_text_and_ignores_non_text_blocks(self) -> None:
        self.pipeline.chat_model = Mock()
        self.pipeline.chat_model.invoke.return_value = Mock(
            content=[
                {"type": "text", "text": "Report incidents to Security. [policy.pdf]"},
                {"type": "image", "data": "long-encoded-payload"},
            ]
        )

        answer = self.pipeline.generate_answer("How do I report incidents?", "Policy text.")

        self.assertEqual(answer, "Report incidents to Security. [policy.pdf]")
        self.assertNotIn("encoded", answer)

    def test_answer_generation_surfaces_unreadable_model_responses(self) -> None:
        self.pipeline.chat_model = Mock()
        self.pipeline.chat_model.invoke.return_value = Mock(
            content=[{"type": "image", "data": "encoded-payload"}]
        )

        with self.assertRaisesRegex(ValueError, "no readable text"):
            self.pipeline.generate_answer("Question?", "Policy text.")

    def test_source_records_include_a_bounded_passage_preview(self) -> None:
        long_text = "Annual leave details. " * 30

        sources = self.pipeline.format_sources(
            [
                (
                    Document(
                        page_content=long_text,
                        metadata=self.pipeline.documents[0].metadata.copy(),
                    ),
                    0.9,
                )
            ]
        )

        self.assertLessEqual(len(sources[0]["preview"]), 263)
        self.assertTrue(sources[0]["preview"].endswith("..."))

    def test_index_summary_reports_chunks_per_indexed_source(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            store_path = Path(temporary_directory)
            (store_path / "index.faiss").write_bytes(b"index")
            (store_path / "index.pkl").write_bytes(b"metadata")
            self.pipeline._store_path = Mock(return_value=store_path)

            summary = self.pipeline.get_index_summary()

        self.assertEqual(summary["chunk_count"], 3)
        self.assertEqual(
            summary["chunks_by_source"],
            {
                "policies.pdf": 1,
                "security.pdf": 1,
                "handbook.pdf": 1,
            },
        )
        self.assertIsNotNone(summary["indexed_at"])


if __name__ == "__main__":
    unittest.main()
