import contextlib
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

import rag
from ollama_client import request_json
from semantic import SemanticIndex


class RagTests(unittest.TestCase):
    def setUp(self):
        self.hit = rag.Chunk("Debug Pods", "https://example.com", "Inspect Pod events with kubectl describe pod.")
        self.hits = [self.hit]
        self.evidence = {"source": 1}
        self.static = {"requires_cluster_data": False}

    def test_blank_question_does_not_load_corpus(self):
        with patch("sys.argv", ["rag.py", "   "]), patch("rag.load_corpus") as load:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                rag.main()
            load.assert_not_called()
            self.assertIn(rag.UNSUPPORTED, output.getvalue())

    def test_missing_evidence(self):
        with patch("rag.ask_json", return_value={"source": 0}) as ask:
            self.assertEqual(rag.generate("question", self.hits, "model"), (rag.UNSUPPORTED, []))
            ask.assert_called_once()

    def test_empty_corpus(self):
        with patch("sys.argv", ["rag.py", "--retriever", "semantic", "question"]):
            with patch("rag.load_corpus", return_value=[]), contextlib.redirect_stdout(io.StringIO()) as output:
                rag.main()
            self.assertIn(rag.UNSUPPORTED, output.getvalue())

    def test_invented_command(self):
        with patch("rag.ask_json") as ask:
            self.assertEqual(rag.generate("kubectl teleport-to-mars", self.hits, "model"), (rag.UNSUPPORTED, []))
            ask.assert_not_called()

    def test_current_cluster_value(self):
        with patch("rag.ask_json", side_effect=[self.evidence, {"requires_cluster_data": True}]) as ask:
            self.assertEqual(rag.generate("How many nodes do I have?", self.hits, "model"), (rag.UNSUPPORTED, []))
            self.assertEqual(ask.call_count, 2)

    def test_invalid_evidence_source(self):
        with patch("rag.ask_json", return_value={"source": 9}):
            with self.assertRaises(RuntimeError):
                rag.generate("question", self.hits, "model")

    def test_valid_answer_and_citation(self):
        result = {"steps": ["Inspect events."]}
        with patch("rag.ask_json", side_effect=[self.evidence, self.static, result]):
            self.assertEqual(rag.generate("question", self.hits, "model"), ("- Inspect events. [1]", [1]))

    def test_citation_uses_selected_excerpt(self):
        hits = [rag.Chunk("Other", "", "Unrelated"), self.hit]
        with patch("rag.ask_json", side_effect=[{"source": 2}, self.static, {"steps": ["Inspect events."]}]):
            self.assertEqual(rag.generate("question", hits, "model"), ("- Inspect events. [2]", [2]))

    def test_invalid_generated_step(self):
        result = {"steps": [{"text": "Inspect events.", "source": 9}]}
        with patch("rag.ask_json", side_effect=[self.evidence, self.static, result]):
            with self.assertRaises(RuntimeError):
                rag.generate("question", self.hits, "model")

    def test_empty_generated_answer(self):
        with patch("rag.ask_json", side_effect=[self.evidence, self.static, {"steps": []}]):
            self.assertEqual(rag.generate("question", self.hits, "model"), (rag.UNSUPPORTED, []))

    def test_malformed_model_answer(self):
        with patch("rag.request_json", return_value={"response": "not JSON"}):
            with self.assertRaises(RuntimeError):
                rag.ask_json("model", "system", "prompt", {}, 20)

    def test_transport_errors(self):
        for error in (TimeoutError(), URLError(TimeoutError()), URLError("connection refused")):
            with self.subTest(error=error), patch("ollama_client.urlopen", side_effect=error):
                with self.assertRaises(RuntimeError):
                    request_json("http://localhost", {}, 1, "model")

    def test_invalid_http_json(self):
        for data in (b"not JSON", json.dumps([]).encode()):
            with patch("ollama_client.urlopen", return_value=io.BytesIO(data)):
                with self.assertRaises(RuntimeError):
                    request_json("http://localhost", {}, 1, "model")

    def test_semantic_threshold(self):
        index = SemanticIndex.__new__(SemanticIndex)
        index.chunks = [self.hit, rag.Chunk("Other", "", "")]
        index.vectors = [[1.0, 0.0], [0.0, 1.0]]
        with patch("semantic.embed", return_value=[[1.0, 0.0]]):
            self.assertEqual(index.search("question", min_score=0.55), [self.hit])
            self.assertEqual(index.search("question"), index.chunks)


if __name__ == "__main__":
    unittest.main()
