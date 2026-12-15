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
            (nested_dir / "annual_test_question_bank.txt").write_text(
                "Expected answer: leave information.",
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
        create_chat_model("gemini", "gemini-2.5-flash", 0.2)

        self.assertEqual(chat_model_factory.call_args.kwargs["retries"], 0)
        self.assertEqual(
            chat_model_factory.call_args.kwargs["max_output_tokens"],
            ANSWER_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(chat_model_factory.call_args.kwargs["thinking_budget"], 0)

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

    def test_self_contained_question_is_not_rewritten_from_chat_history(self) -> None:
        question = (
            "How many annual leave days does a full-time employee receive, "
            "and what is the carry-forward limit?"
        )
        self.pipeline.chat_model = Mock()

        rewritten = self.pipeline.rewrite_query(
            question,
            [{"role": "assistant", "content": "Previous answer."}],
        )

        self.assertEqual(rewritten, question)
        self.pipeline.chat_model.invoke.assert_not_called()

    def test_follow_up_rewrite_extracts_structured_text_content(self) -> None:
        self.pipeline.chat_model = Mock()
        self.pipeline.chat_model.invoke.return_value = Mock(
            content=[
                {"type": "text", "text": "When must carried-forward leave be used?"}
            ]
        )

        rewritten = self.pipeline.rewrite_query(
            "By when must I use those days?",
            [{"role": "user", "content": "What is the carry-forward limit?"}],
        )

        self.assertEqual(
            rewritten,
            "When must carried-forward leave be used?",
        )

    def test_existing_index_rebuilds_when_its_sources_are_no_longer_indexable(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "data"
            upload_dir = data_dir / "uploads"
            upload_dir.mkdir(parents=True)
            (upload_dir / "policy.pdf").write_bytes(b"policy")

            index_dir = Path(temporary_directory) / "index"
            index_dir.mkdir()
            (index_dir / "index.faiss").write_bytes(b"index")
            (index_dir / "index.pkl").write_bytes(b"metadata")

            indexed_document = Document(
                page_content="Evaluation answer key.",
                metadata={
                    "source": "uploads/annual_test_question_bank.txt",
                    "chunk_id": 1,
                },
            )
            index = Mock()
            index.index_to_docstore_id = {"chunk-1": "document-1"}
            index.docstore.search.return_value = indexed_document
            self.pipeline.embeddings = Mock()
            self.pipeline._store_path = Mock(return_value=index_dir)
            self.pipeline.build_vector_store = Mock(return_value=4)

            with (
                patch("rag_assistant.rag_pipeline.config.DATA_DIR", data_dir),
                patch(
                    "rag_assistant.rag_pipeline.FAISS.load_local",
                    return_value=index,
                ),
            ):
                status = self.pipeline.load_or_build_vector_store()

        self.pipeline.build_vector_store.assert_called_once_with()
        self.assertIn("Rebuilt the vector store", status)

    def test_keyword_match_is_included_and_reranked_ahead_of_dense_mismatch(self) -> None:
        self.pipeline.vector_store.similarity_search_with_score.return_value = [
            (self.pipeline.documents[1], 0.5),
            (self.pipeline.documents[2], 0.8),
        ]

        results = self.pipeline.retrieve_documents("annual leave days")

        self.assertEqual(results[0][0].metadata["source"], "policies.pdf")
        self.assertGreaterEqual(results[0][1], 0.35)
        self.pipeline.vector_store.similarity_search_with_score.assert_called_once()

    def test_multi_part_query_keeps_evidence_for_each_question_facet(self) -> None:
        question = (
            "How many annual leave days does a full-time employee receive, "
            "and what is the carry-forward limit?"
        )
        faq = Document(
            page_content="Full-time employees receive 18 days of annual leave.",
            metadata={"source": "uploads/07_Company_FAQ.txt", "chunk_id": 1},
        )
        policy = Document(
            page_content=(
                "Full-time employees receive 18 days of paid annual leave, "
                "credited at 1.5 days per completed month. A maximum of 5 "
                "unused annual leave days may be carried forward and must be "
                "used by 31 March. Sick and casual leave cannot be carried forward."
            ),
            metadata={"source": "uploads/02_Leave_Policy.pdf", "page": 1, "chunk_id": 2},
        )
        self.pipeline.documents = [faq, policy]
        self.pipeline.top_k = 2
        self.pipeline.vector_store.similarity_search_with_score.return_value = [
            (faq, 0.02),
            (policy, 0.8),
        ]

        results = self.pipeline.retrieve_documents(question)

        result_sources = [document.metadata["source"] for document, _ in results]
        self.assertIn("uploads/02_Leave_Policy.pdf", result_sources)
        self.assertEqual(self.pipeline._best_source(results, question), "uploads/02_Leave_Policy.pdf")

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

    def test_answer_includes_only_the_top_source_filename(self) -> None:
        question = (
            "How many annual leave days does a full-time employee receive, "
            "and what is the carry-forward limit?"
        )
        faq = Document(
            page_content="Full-time employees receive 18 days of annual leave.",
            metadata={"source": "uploads/07_Company_FAQ.txt", "chunk_id": 1},
        )
        policy = Document(
            page_content=(
                "Full-time employees receive 18 days of annual leave, credited "
                "at 1.5 days per month. A maximum of 5 annual leave days can "
                "carry forward and must be used by 31 March. Sick and casual "
                "leave cannot be carried forward."
            ),
            metadata={"source": "uploads/02_Leave_Policy.pdf", "page": 1, "chunk_id": 2},
        )
        self.pipeline.rewrite_query = Mock(return_value=question)
        self.pipeline.retrieve_documents = Mock(
            return_value=[(faq, 0.95), (policy, 0.8)]
        )
        self.pipeline.generate_answer = Mock(
            return_value="Full-time employees receive 18 days of annual leave."
        )

        result = self.pipeline.ask(question)

        self.assertEqual(
            result["answer"],
            "Full-time employees receive 18 days of annual leave.\n\n"
            "Source: 02_Leave_Policy.pdf",
        )
        context = self.pipeline.generate_answer.call_args.args[1]
        self.assertTrue(context.startswith("[Source: uploads/02_Leave_Policy.pdf"))

    def test_answer_generation_reads_langchain_message_content(self) -> None:
        self.pipeline.chat_model = Mock()
        self.pipeline.chat_model.invoke.return_value = Mock(
            content="At NovaTech Solutions, employees receive 20 days of leave."
        )

        answer = self.pipeline.generate_answer("How much leave?", "Policy text.")

        self.assertEqual(answer, "At the company, employees receive 20 days of leave.")
        system_message = self.pipeline.chat_model.invoke.call_args.args[0][0]
        self.assertIn("Do not mention", system_message.content)
        self.assertIn("organization name", system_message.content)
        self.assertIn("answer every part of the question", system_message.content)
        self.assertIn("bullet list", system_message.content)
        self.assertIn("combine evidence needed", system_message.content)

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
