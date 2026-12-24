import pymorphy3
import re
from functools import lru_cache
from collections import Counter
import numpy as np

morph = pymorphy3.MorphAnalyzer()
TOKEN = re.compile(r"[а-яёa-z]{2,}|\d+", re.IGNORECASE)

@lru_cache(maxsize=50_000)
def lemma(word: str):
    if word.isdigit():
        return word
    return morph.parse(word)[0].normal_form.replace('ё', 'е')

def tokenize(text: str):
    return [lemma(word) for word in TOKEN.findall(text.lower())]

class BM25():
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = np.array([sum(doc.values()) for doc in self.docs])
        self.avg_len = self.lengths.mean() if self.docs else 0
        self.norm = k1 * (1 - b + b * self.lengths / (self.avg_len or 1))

        N = len(self.lengths)
        df = {}
        for doc in self.docs:
            for word in doc:
                df[word] = df.get(word, 0) + 1

        self.idf = {word: np.log((N - df[word] + 0.5) / (df[word] + 0.5) + 1) for word in df}


    def scores(self, query):
        results = np.zeros(len(self.docs))
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc.get(term,0)
                if tf:
                    results[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[i])
        return results


if __name__ == '__main__':
    b = BM25(['кошка пьёт молоко', 'собака грызёт кость', 'кошка и собака'])
    print(b.scores('кошка'))
