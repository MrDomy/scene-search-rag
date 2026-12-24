import re
from shutil import get_terminal_size
from textwrap import fill

from lexical import TOKEN, lemma, tokenize

MODES_RU = {"dense": "E5", "bm25": "BM25", "hybrid": "E5 + BM25"}


def width():
    return min(88, get_terminal_size().columns - 1)


def paragraph(text, indent="    "):
    print(fill(text, width=max(20, width()), initial_indent=indent, subsequent_indent=indent))


def header(chunks):
    books = len({c["source"] for c in chunks})
    print("\n  Роберт Шекли  /  Поиск сцен")
    print(f"  Рассказов: {books}    Фрагментов: {len(chunks)}")
    print("  Пример запроса: Грегор строит лабиринт из мебели")


def settings(args):
    ce = "вкл" if args.ce else "выкл"
    luna = "офлайн" if args.offline else f"Luna {'авто' if args.llm else 'вручную'}"
    print(f"\n  {MODES_RU[args.mode]}   |   Реранкер {ce}   |   {luna}")


def menu(args, has_query, count):
    settings(args)
    print("-" * width())
    print("  [1] Новый поиск (Enter)     [4] Настройки")
    if has_query:
        print("  [2] Повторить поиск")
    if count:
        print("  [3] Открыть фрагмент")
        if not args.offline:
            print("  [5] Ответ Luna по выдаче (API)")
    print("  [0] Выход")
    return input("\n  Выбор > ").strip() or "1"


def configure(args):
    while True:
        settings(args)
        print("  [1] Гибридный поиск    [2] По смыслу    [3] По словам")
        print("  [4] " + ("Отключить" if args.ce else "Включить") + " реранкер")
        if not args.offline:
            print("  [5] " + ("Отключить" if args.llm else "Включить") + " автоответ Luna")
            print("  Luna получает запрос и фрагменты. Вызовы расходуют токены.")
        print("  [0] Назад (Enter)")
        option = input("\n  Настройки > ").strip()
        if option in ("", "0"):
            return
        if option in ("1", "2", "3"):
            args.mode = {"1": "hybrid", "2": "dense", "3": "bm25"}[option]
        elif option == "4":
            args.ce = not args.ce
        elif option == "5" and not args.offline:
            args.llm = not args.llm
        else:
            print("  Выбери номер из списка.")


def excerpt(text, terms):
    matches = [m for m in TOKEN.finditer(text)
               if lemma(m.group().lower()) in terms]
    size = max(60, min(170, 2 * (width() - 12)))
    focus = max(matches, key=lambda m: len(m.group())).start() if matches else 0
    start = max(0, min(focus - size // 3, len(text) - size))
    end = start + size
    if start:
        start = text.rfind(" ", 0, start + 1) + 1
    if end < len(text):
        boundary = text.rfind(" ", focus, end + 1)
        if boundary > focus:
            end = boundary
    prefix = "… " if start else ""
    return prefix + text[start:end] + ("…" if end < len(text) else "")


def source(chunk):
    title = re.sub(r"^\d+\.\s+", "", chunk["source"])
    return f"{title}  /  фрагмент {chunk['num']}"


def results(query, chunks, total, seconds):
    print("\n" + "=" * width())
    paragraph(f"«{query}»", "  ")
    print(f"  Показано {len(chunks)} из {total} кандидатов    {seconds:.2f} с")
    print("=" * width())
    if not chunks:
        print("  Совпадений нет. Попробуй изменить запрос или режим поиска.")
        return
    terms = set(tokenize(query))
    for rank, chunk in enumerate(chunks, 1):
        print(f"\n  [{rank}]  {source(chunk)}")
        paragraph(excerpt(chunk["text"], terms), "       ")


def open_fragment(chunks):
    number = input(f"  Номер фрагмента в выдаче (1–{len(chunks)}, Enter — назад) > ").strip()
    if not number:
        return
    if number not in [str(i) for i in range(1, len(chunks) + 1)]:
        print("  Такого номера в выдаче нет.")
        return
    chunk = chunks[int(number) - 1]
    print(f"\n  {source(chunk)}")
    print("-" * width())
    paragraph(chunk["text"])


def answer(data, seconds):
    print(f"\n  Ответ Luna    {seconds:.2f} с")
    print("-" * width())
    if data["found"]:
        print(f"  [{data['chunk_id'] + 1}]  {source(data)}\n")
        paragraph(data["description"])
        print()
        paragraph(f"«{data['quote']}»")
    else:
        print("  В переданных фрагментах не нашлось подтверждения сцены.")
