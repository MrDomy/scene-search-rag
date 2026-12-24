import unittest

from llm_processing import SceneAnswer, check_answer


class AnswerTests(unittest.TestCase):
    chunks = [
        {"source": "Сад", "num": 7, "text": "В саду росла яблоня."},
        {"source": "Ключ", "num": 7, "text": "Лада спрятала ключ в чашку."},
    ]

    def test_source_from_local_metadata(self):
        answer = SceneAnswer(found=True, chunk_id=1, description="Тайник", quote="ключ в чашку")
        result = check_answer(answer, self.chunks)
        self.assertEqual((result["source"], result["num"]), ("Ключ", 7))

    def test_invalid_evidence(self):
        for index, quote in [(-1, "ключ"), (2, "ключ"), (0, "ключ"), (1, "чайник"), (1, " ")]:
            with self.subTest(index=index, quote=quote), self.assertRaises(ValueError):
                answer = SceneAnswer(found=True, chunk_id=index, description="Тайник", quote=quote)
                check_answer(answer, self.chunks)

    def test_no_match(self):
        answer = SceneAnswer(found=False, chunk_id=None, description=None, quote=None)
        self.assertIsNone(check_answer(answer, self.chunks)["source"])
        with self.assertRaises(ValueError):
            check_answer(answer.model_copy(update={"chunk_id": 0}), self.chunks)
