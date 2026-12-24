from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import hashlib

MODEL_NAME = 'intfloat/multilingual-e5-small'

model = SentenceTransformer(MODEL_NAME)


def chunk_vecs(chunks):
    cache = generate_cache(chunks)
    if cache.exists():
        return np.load(cache)
    else:
        texts = ["passage: " + c["text"] for c in chunks]
        res = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        np.save(cache, res)
        return res
    
def query_vec(query: str):
    return model.encode("query: " + query, normalize_embeddings=True)

def generate_cache(chunks):
    text = MODEL_NAME + '\n'.join([chunk["text"] for chunk in chunks])
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
    return Path(__file__).with_name(f"vecs_{digest}.npy")
