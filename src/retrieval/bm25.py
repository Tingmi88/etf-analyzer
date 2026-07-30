import math
import re
from collections import Counter, defaultdict


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._corpus: list[list[str]] = []
        self._chunk_ids: list[int] = []
        self._tickers: list[str] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0
        self._N: int = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def fit(self, texts: list[str], chunk_ids: list[int], tickers: list[str]) -> None:
        self._corpus = [self._tokenize(t) for t in texts]
        self._chunk_ids = chunk_ids
        self._tickers = tickers
        self._N = len(self._corpus)
        total_len = sum(len(doc) for doc in self._corpus)
        self._avgdl = total_len / self._N if self._N else 1.0
        df: dict[str, int] = defaultdict(int)
        for doc in self._corpus:
            for term in set(doc):
                df[term] += 1
        self._df = dict(df)

    def _idf(self, term: str) -> float:
        n = self._df.get(term, 0)
        return math.log((self._N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, ticker: str, top_k: int = 40) -> list[tuple[int, float]]:
        q_terms = self._tokenize(query)
        scores: list[tuple[int, float]] = []
        for doc, chunk_id, t in zip(self._corpus, self._chunk_ids, self._tickers):
            if t != ticker:
                continue
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = self._idf(term)
                tf_score = tf[term] * (self.k1 + 1) / (
                    tf[term] + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                )
                score += idf * tf_score
            if score > 0:
                scores.append((chunk_id, score))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
