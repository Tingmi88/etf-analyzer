from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[dict], top_k: int = 6) -> list[dict]:
        if not chunks:
            return []
        pairs = [(query, c["text"]) for c in chunks]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(chunks, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        result = []
        for chunk, score in ranked[:top_k]:
            result.append({**chunk, "rerank_score": score})
        return result
