import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from contextlib import redirect_stdout

import main
from evaluation import first_rank, gold_ids
from retrieval import Search, rrf

CHUNKS = [
    {"source": "Сад", "num": 4, "text": "Грегор нашёл ключ."},
    {"source": "Дом", "num": 4, "text": "Грегор нашёл ключ."},
    {"source": "Океан", "num": 9, "text": "Корабль плыл к берегу."},
]


class SearchTests(unittest.TestCase):
    def setUp(self):
        with patch("retrieval.load_corpus", return_value=CHUNKS):
            self.engine = Search()

    def test_empty_lexical_list_keeps_dense_order(self):
        self.assertEqual(self.engine.search("абвгдеёж", "bm25"), [])
        self.assertEqual(rrf([2, 0, 1], [], 3), [2, 0, 1])

    @patch("retrieval.cross_encoder")
    def test_reranker_returns_corpus_ids(self, ce):
        ce.return_value.predict.return_value = [0.1, 0.9]
        with patch.object(self.engine, "retrieve", return_value=[2, 0]):
            self.assertEqual(self.engine.search("ключ", rerank=True), [0, 2])

    def test_gold_requires_book_and_quote(self):
        gold = gold_ids(CHUNKS, {"book": "Дом", "spans": ["нашел ключ"]})
        self.assertEqual(gold, {1})
        self.assertEqual(first_rank([0, 1], gold), 2)
        self.assertIsNone(first_rank([0], gold))


class ConsoleTests(unittest.TestCase):
    def run_commands(self, lines, offline=False):
        out = io.StringIO()
        args = SimpleNamespace(mode="bm25", ce=False, llm=False, offline=offline)
        engine = Mock(chunks=CHUNKS)
        engine.search.return_value = [2, 0]
        with redirect_stdout(out), patch("builtins.input", side_effect=lines):
            main.run(engine, args)
        return engine, out.getvalue()

    @patch("main.get_response")
    def test_offline_repeat_and_open(self, api):
        engine, output = self.run_commands(
            ["2", "", "ключ", "3", "1", "4", "4", "2", "0", "2", "5", "0"],
            offline=True,
        )
        self.assertEqual(engine.search.call_args_list,
                         [call("ключ", "bm25", False), call("ключ", "dense", True)])
        self.assertIn("Океан", output)
        api.assert_not_called()

    def test_query_is_literal_and_cancel_keeps_results(self):
        engine, output = self.run_commands(["", "/q", "1", "", "3", "1", "0"])
        engine.search.assert_called_once_with("/q", "bm25", False)
        self.assertIn("Корабль плыл к берегу.", output)
        self.assertNotIn("\x1b", output)

    @patch.dict("os.environ", {"AIKEYS_API_KEY": "test"})
    @patch("main.get_response")
    def test_one_answer_uses_current_results(self, api):
        api.return_value = {"found": False}
        _, output = self.run_commands(["1", "ключ", "5", "1", "море", "0"])
        api.assert_called_once_with([CHUNKS[2], CHUNKS[0]], "ключ")
        self.assertIn("не нашлось подтверждения", output)
