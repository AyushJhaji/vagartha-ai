import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO

from rag.assistant import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    LLMConfigurationError,
    LLMError,
    LLMSettings,
    OpenAICompatibleClient,
    RAGAssistant,
    build_context,
    build_messages,
)


class FakeRetriever:
    def __init__(self, records):
        self.records = records
        self.queries = []

    def search(self, query, sources=None, top_k=5):
        self.queries.append((query, sources, top_k))
        return self.records


class FakeLLM:
    def __init__(self, answer="A generated interpretation based on the records."):
        self.answer = answer
        self.messages = None

    def complete(self, messages):
        self.messages = list(messages)
        return self.answer


def sample_record(
    record_id=14,
    source="mahabharata/test",
    score=0.82,
):
    return {
        "record_id": record_id,
        "source": source,
        "shloka": "धर्मेण जयते लोकः।",
        "explanation": "The explanation describes a world upheld by dharma.",
        "similarity": score,
    }


class ContextConstructionTests(unittest.TestCase):
    def test_context_preserves_exact_dataset_fields_and_unicode(self):
        context = build_context([sample_record()])
        decoded = json.loads(context)
        self.assertEqual(
            decoded,
            [
                {
                    "record_id": 14,
                    "source": "mahabharata/test",
                    "shloka": "धर्मेण जयते लोकः।",
                    "original_dataset_explanation": (
                        "The explanation describes a world upheld by dharma."
                    ),
                }
            ],
        )

    def test_context_rejects_missing_metadata(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            build_context([{"record_id": 1, "source": "source"}])

    def test_messages_include_recent_followup_history_and_no_fake_citation_request(self):
        context = build_context([sample_record()])
        messages = build_messages(
            "How does that apply here?",
            context,
            [
                {"role": "user", "content": "What does this verse explain?"},
                {"role": "assistant", "content": "It discusses dharma."},
            ],
        )
        self.assertEqual(messages[1]["content"], "What does this verse explain?")
        self.assertEqual(messages[2]["content"], "It discusses dharma.")
        self.assertIn("How does that apply here?", messages[3]["content"])
        self.assertIn("original_dataset_explanation", messages[3]["content"])
        self.assertIn("Do not invent source citations", messages[0]["content"])


class RAGAssistantTests(unittest.TestCase):
    def test_retrieves_evidence_generates_answer_and_passes_followup_context(self):
        retriever = FakeRetriever([sample_record()])
        llm = FakeLLM()
        assistant = RAGAssistant(retriever, llm)

        response = assistant.ask(
            "Can you explain it further?",
            [{"role": "user", "content": "What is dharma in this verse?"}],
        )

        self.assertEqual(
            retriever.queries,
            [("What is dharma in this verse? Can you explain it further?", None, 5)],
        )
        self.assertFalse(response.insufficient_evidence)
        self.assertEqual(response.evidence[0]["record_id"], 14)
        self.assertEqual(response.evidence[0]["source"], "mahabharata/test")
        self.assertIn("Do not invent source citations", llm.messages[0]["content"])
        self.assertIn("mahabharata/test", llm.messages[-1]["content"])
        self.assertIn("धर्मेण जयते लोकः।", llm.messages[-1]["content"])

    def test_insufficient_evidence_does_not_call_llm(self):
        retriever = FakeRetriever([sample_record(score=0.12)])
        llm = FakeLLM()
        assistant = RAGAssistant(retriever, llm, minimum_similarity=0.30)

        response = assistant.ask("Question outside the dataset.")

        self.assertTrue(response.insufficient_evidence)
        self.assertEqual(response.answer, DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(response.evidence, ())
        self.assertEqual(len(response.candidates), 1)
        self.assertIsNone(llm.messages)

    def test_rejects_invalid_questions_and_similarity_scores(self):
        with self.assertRaises(ValueError):
            RAGAssistant(FakeRetriever([]), FakeLLM()).ask(" ")
        with self.assertRaisesRegex(ValueError, "similarity"):
            RAGAssistant(
                FakeRetriever([{**sample_record(), "similarity": float("nan")}]),
                FakeLLM(),
            ).ask("Explain this.")


class LLMClientTests(unittest.TestCase):
    def test_requires_credentials_from_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigurationError):
                LLMSettings.from_environment()

    def test_reads_credentials_and_overrides_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "VAGARTHA_LLM_API_KEY": "test-key",
                "VAGARTHA_LLM_BASE_URL": "https://llm.example/v1/",
                "VAGARTHA_LLM_MODEL": "test-model",
            },
            clear=True,
        ):
            settings = LLMSettings.from_environment()
        self.assertEqual(settings.base_url, "https://llm.example/v1")
        self.assertEqual(settings.model, "test-model")
        self.assertNotIn("test-key", repr(settings))

    def test_rejects_credentials_embedded_in_base_url(self):
        with patch.dict(
            os.environ,
            {
                "VAGARTHA_LLM_API_KEY": "test-key",
                "VAGARTHA_LLM_BASE_URL": "https://user:password@llm.example/v1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(LLMConfigurationError, "embedded credentials"):
                LLMSettings.from_environment()

    def test_sends_authenticated_request_and_extracts_answer(self):
        settings = LLMSettings(
            "test-key",
            base_url="https://llm.example/v1",
            model="test-model",
        )
        client = OpenAICompatibleClient(settings)

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"choices": [{"message": {"content": "Grounded answer."}}]}
                ).encode("utf-8")

        def fake_urlopen(request, timeout):
            self.assertEqual(request.full_url, "https://llm.example/v1/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
            self.assertEqual(timeout, 60.0)
            body = json.loads(request.data.decode("utf-8"))
            self.assertEqual(body["model"], "test-model")
            return FakeResponse()

        with patch("rag.assistant.urlopen", side_effect=fake_urlopen):
            self.assertEqual(
                client.complete([{"role": "user", "content": "Question"}]),
                "Grounded answer.",
            )

    def test_http_errors_are_reported_without_echoing_credentials(self):
        client = OpenAICompatibleClient(LLMSettings("secret-test-key"))
        error = HTTPError(
            "https://llm.example",
            401,
            "Unauthorized",
            {},
            BytesIO(b""),
        )
        with patch("rag.assistant.urlopen", side_effect=error):
            with self.assertRaisesRegex(LLMError, "HTTP 401") as raised:
                client.complete([{"role": "user", "content": "Question"}])
        self.assertNotIn("secret-test-key", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
