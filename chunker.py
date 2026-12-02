from pathlib import Path
CHUNK = 150
STEP = 120

def split_words(text, chunk_size = CHUNK, step = STEP):
    words = text.split()
    return [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), step)]

def load_corpus(folder, chunk_size=CHUNK, step=STEP):
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        if path.is_file():
            text = path.read_text(encoding='utf-8')
            for n, piece in enumerate(split_words(text, chunk_size, step)):
                chunks.append({"text": piece, "source": path.stem, "num": n})
    return chunks