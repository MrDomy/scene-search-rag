import argparse
import os
from time import perf_counter

from openai import OpenAIError

import console_ui as ui
from llm_processing import get_response
from retrieval import MODES, TOP_K, Search


def parse_args():
    parser = argparse.ArgumentParser(description="Поиск сцен в рассказах Шекли")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--ce", action="store_true", help="включить реранкер")
    parser.add_argument("--llm", action="store_true", help="отправлять запрос и выдачу в Luna")
    parser.add_argument("--offline", action="store_true", help="только локальные модели, без Luna")
    args = parser.parse_args()
    if args.offline and args.llm:
        parser.error("--offline несовместим с --llm")
    return args


def ask_luna(query, chunks):
    if not chunks:
        print("Сначала найди фрагменты.")
        return
    if not os.getenv("AIKEYS_API_KEY"):
        print("Нет AIKEYS_API_KEY в .env. Локальный поиск доступен.")
        return
    start = perf_counter()
    try:
        print("  Luna выбирает сцену и цитату…", flush=True)
        data = get_response(chunks, query)
    except OpenAIError as exc:
        print(f"Luna недоступна ({type(exc).__name__}). Выдача сохранена.")
    except ValueError:
        print("Ответ не прошёл проверку формата или цитаты.")
    else:
        ui.answer(data, perf_counter() - start)


def find_chunks(engine, query, args):
    start = perf_counter()
    print("  Ищу сцену… Первый запрос может занять минуту.", flush=True)
    try:
        ids = engine.search(query, args.mode, args.ce)
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        print(f"  Ошибка поиска ({type(exc).__name__}). В настройках выбери BM25 и отключи реранкер.")
        return []

    chunks = [engine.chunks[i] for i in ids[:TOP_K]]
    ui.results(query, chunks, len(ids), perf_counter() - start)
    return chunks


def run(engine, args):
    ui.header(engine.chunks)
    query, chunks = "", []
    while True:
        action = ui.menu(args, bool(query), len(chunks))
        if action == "0":
            break
        if action == "4":
            ui.configure(args)
            continue
        if action == "3" and chunks:
            ui.open_fragment(chunks)
            continue
        if action == "5" and chunks and not args.offline:
            ask_luna(query, chunks)
            continue

        if action == "1":
            scene = input("\n  Опиши сцену (Enter — назад)\n  > ").strip()
            if not scene:
                continue
            query = scene
        elif action == "2" and query:
            print(f"  Повторяю поиск по запросу «{query}»")
        else:
            print("  Выбери номер из меню.")
            continue

        chunks = find_chunks(engine, query, args)
        if args.llm and chunks:
            ask_luna(query, chunks)


def main():
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        engine = Search()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Не удалось открыть корпус. {exc}") from exc
    try:
        run(engine, args)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
