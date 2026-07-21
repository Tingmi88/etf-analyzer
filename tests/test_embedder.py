import pytest
from embed.embedder import BGEEmbedder


@pytest.fixture(scope="module")
def embedder():
    return BGEEmbedder()


def test_embed_query_shape(embedder):
    vec = embedder.embed_query("What is the expense ratio?")
    assert len(vec) == 768


def test_embed_passages_shape(embedder):
    vecs = embedder.embed_passages(["First passage.", "Second passage."])
    assert len(vecs) == 2
    assert all(len(v) == 768 for v in vecs)


def test_query_differs_from_passage(embedder):
    text = "What is the expense ratio of VOO?"
    q_vec = embedder.embed_query(text)
    p_vec = embedder.embed_passages([text])[0]
    # BGE prefix should produce different vectors for same text
    assert q_vec != p_vec


def test_embed_passages_no_prefix(embedder):
    # passages should NOT have the BGE instruction prefix applied
    # proxy: embedding of bare text == embedding via embed_passages
    raw = embedder._model.encode(["plain text"], normalize_embeddings=True).tolist()[0]
    via_passages = embedder.embed_passages(["plain text"])[0]
    assert raw == via_passages
