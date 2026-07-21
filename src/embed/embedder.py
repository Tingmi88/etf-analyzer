from sentence_transformers import SentenceTransformer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(
            [BGE_QUERY_PREFIX + text],
            normalize_embeddings=True,
        )
        return vec[0].tolist()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()
