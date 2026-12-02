from embanding import query_vec, chunk_vecs
from chunker import load_corpus

from multiplication import get_score
from filter import ranking
import eval_queries

def normalize(text: str) -> str:
    return ' '.join(text.lower().replace('ё', 'е').split())

def relevant_ids(chunks: list[str], spans: list[str]) -> set[int]:
    '''принимает чанки и верные фрагменты чанков. Возвращает номера чанков, в которых нашлись верные фрагменты'''
    result = set()
    for i, chunk in enumerate(chunks):
        chunk = normalize(chunk["text"])
        if any(normalize(span) in chunk for span in spans):
            result.add(i)
    return result

def hit_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    for chunk_num in ranked[:k]:
        if chunk_num in relevant: return 1.0
    return 0.0

def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    for place, chunk_num in enumerate(ranked, start=1):
        if chunk_num in relevant:
            return 1/place
    return 0.0

def show_top(chunks: list[dict], found: list[int], scores, n: int = 3) -> None:
    for i in found[:n]:
        c = chunks[i]
        preview = c["text"][:110].replace("\n", " ")
        print(f"    [{c['source']} #{c['num']}] ({scores[i]:.3f}): {preview}...")

def evaluate(chunks, vecs, queries):
    h1, h3, h5, rr, b1 = [], [], [], [], []
    for query in queries:
        correct_chunks = relevant_ids(chunks, query["spans"])
        if not correct_chunks:
            print("Пропуск (цитата не найдена):", query["query"])
            continue

        current_query_vec = query_vec(query["query"])
        scores = get_score(current_query_vec, vecs)
        found_chunks = ranking(scores)

        rr_score = reciprocal_rank(found_chunks, correct_chunks)
        place = round(1 / rr_score) if rr_score > 0 else None
        print(f"Место {place}: {query['query']}")

        if place is None or place > 3:
            expected = [f"{chunks[i]['source']} #{chunks[i]['num']}" for i in sorted(correct_chunks)]
            print(f"  Ожидались: {', '.join(expected)}")
            show_top(chunks, found_chunks, scores)

        h1.append(hit_at_k(found_chunks, correct_chunks, 1))
        h3.append(hit_at_k(found_chunks, correct_chunks, 3))
        h5.append(hit_at_k(found_chunks, correct_chunks, 5))
        rr.append(rr_score)
        b1.append(1.0 if chunks[found_chunks[0]]["source"] == query["book"] else 0.0)

    n = len(rr)
    if n == 0:
        print("Ни один запрос не попал в оценку.")
        return {}

    metrics = {
        "hit@1": sum(h1) / n,
        "hit@3": sum(h3) / n,
        "hit@5": sum(h5) / n,
        "mrr": sum(rr) / n,
        "book@1": sum(b1) / n,
    }

    print(f"\nЗапросов в оценке: {n}")
    for name, val in metrics.items():
        print(f"{name:7s}: {val:.3f}")

    return metrics