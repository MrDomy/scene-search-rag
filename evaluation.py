import argparse
from statistics import median
from time import perf_counter

from eval_queries import CONTROL_QUERIES, QUERIES
from retrieval import POOL, TOP_K, Search

CONFIGS = [
    ("dense", False), ("bm25", False), ("hybrid", False),
    ("dense", True), ("hybrid", True),
]


def normalize(text):
    return " ".join(text.lower().replace("ё", "е").split())


def gold_ids(chunks, case):
    anchors = [normalize(s) for s in case["spans"] if s.strip()]
    gold = set()
    for i, chunk in enumerate(chunks):
        if chunk["source"] == case["book"]:
            text = normalize(chunk["text"])
            if any(s in text for s in anchors):
                gold.add(i)
    if not gold:
        raise ValueError(f"Проверь разметку: {case['query']}")
    return gold


def first_rank(ids, gold):
    return next((r for r, i in enumerate(ids, 1) if i in gold), None)


def evaluate(fast=False, details=False, queries=QUERIES):
    engine = Search()
    cases = [(q, gold_ids(engine.chunks, q)) for q in queries]
    n = len(cases)
    print(f"Чанков {len(engine.chunks)}, запросов {n}. Время без загрузки моделей и LLM.")
    print(f"Метод        Hit@1  Hit@{TOP_K} Hit@{POOL}  MRR@{POOL}   p50, мс")
    for mode, ce in CONFIGS:
        if ce and fast:
            continue
        engine.search(cases[0][0]["query"], mode, ce)
        ranks, times = [], []
        for case, gold in cases:
            start = perf_counter()
            ids = engine.search(case["query"], mode, ce)
            times.append(1000 * (perf_counter() - start))
            ranks.append(first_rank(ids, gold))

        hits = [sum(r is not None and r <= k for r in ranks) / n for k in (1, TOP_K, POOL)]
        mrr = sum(1 / r for r in ranks if r is not None) / n
        name = mode + ("+CE" if ce else "")
        print(f"{name:<11} {hits[0]:6.0%} {hits[1]:6.0%} {hits[2]:6.0%} "
              f"{mrr:7.3f} {median(times):9.1f}", flush=True)
        if details:
            for (case, _), rank in zip(cases, ranks):
                print(f"   {rank or '—':>2}   {case['query']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Оценка локального поиска на размеченных запросах")
    parser.add_argument("--fast", action="store_true", help="пропустить Cross-Encoder")
    parser.add_argument("--details", action="store_true", help="показать места по запросам")
    parser.add_argument("--control", action="store_true", help="проверить новые сцены")
    args = parser.parse_args()
    evaluate(args.fast, args.details, CONTROL_QUERIES if args.control else QUERIES)
