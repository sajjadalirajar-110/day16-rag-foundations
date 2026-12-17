from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.chunking import chunk_document, chunk_text
from src.documents import Document, load_documents
from src.embeddings import OfflineEmbeddingClient
from src.rag import FakeLLMClient, RAGPipeline
from src.vector_store import VectorStore


def test_chunking_creates_non_empty_overlapping_chunks() -> None:
    text = "one two three four five six seven"

    chunks = chunk_text(text, chunk_size=4, chunk_overlap=2)

    assert chunks == [
        "one two three four",
        "three four five six",
        "five six seven",
    ]
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk.split()) <= 4 for chunk in chunks)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]


def test_document_loading_and_chunk_metadata(tmp_path) -> None:
    (tmp_path / "z.md").write_text("# Policy\n\nA sample policy.", encoding="utf-8")
    (tmp_path / "a.txt").write_text("A text document.", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_text("ignored", encoding="utf-8")

    documents = load_documents(tmp_path)
    chunks = chunk_document(
        Document(source="a.txt", text="one two three four five"),
        chunk_size=3,
        chunk_overlap=1,
    )

    assert [document.source for document in documents] == ["a.txt", "z.md"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.source == "a.txt" for chunk in chunks)


def test_index_save_load_roundtrip(tmp_path) -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = ["refund request policy", "support office hours"]
    store.add_many(
        chunks,
        "refund_policy.txt",
        embedder.embed(chunks),
        chunk_indices=[4, 5],
    )
    path = tmp_path / "data" / "index.json"

    store.save(path)
    loaded = VectorStore.load(path)

    assert loaded.count == 2
    results = loaded.search(embedder.embed(["refund policy"])[0], top_k=1)
    assert results[0].source == "refund_policy.txt"
    assert results[0].chunk_index == 4


def test_vector_store_returns_most_relevant_chunk() -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = [
        "Refund requests are accepted within 30 days.",
        "Support hours are Monday through Friday.",
    ]
    store.add_many(chunks, "policy.txt", embedder.embed(chunks))

    query_embedding = embedder.embed(["refund within 30 days"])[0]
    results = store.search(query_embedding, top_k=1)

    assert results[0].chunk_text == chunks[0]
    assert results[0].score > 0.0


def test_rag_passes_only_retrieved_context_to_mock_llm() -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = [
        "Refund requests are accepted within 30 days.",
        "Support hours are Monday through Friday.",
    ]
    store.add_many(chunks, "refunds.txt", embedder.embed(chunks))

    class CapturingLLM:
        prompt: str | None = None

        def generate(self, prompt: str) -> str:
            self.prompt = prompt
            return "mock answer"

    llm = CapturingLLM()
    rag = RAGPipeline(
        embedding_client=embedder,
        vector_store=store,
        llm_client=llm,
        top_k=1,
        min_similarity=0.0,
    )

    response = rag.answer("refund within 30 days")

    assert response.answer == "mock answer"
    assert llm.prompt is not None
    assert "Refund requests are accepted within 30 days." in llm.prompt
    assert "Support hours are Monday through Friday." not in llm.prompt


def test_rag_handles_empty_retrieval_without_calling_llm() -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()

    class CapturingLLM:
        called = False

        def generate(self, prompt: str) -> str:
            self.called = True
            return "unexpected"

    llm = CapturingLLM()
    rag = RAGPipeline(embedder, store, llm, top_k=1)

    response = rag.answer("refund")

    assert response.retrieved == []
    assert "don't have enough relevant context" in response.answer
    assert llm.called is False


def test_rag_falls_back_below_similarity_threshold() -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = ["Refund requests are accepted within 30 days."]
    store.add_many(chunks, "refunds.txt", embedder.embed(chunks))
    rag = RAGPipeline(
        embedder,
        store,
        FakeLLMClient(),
        top_k=1,
        min_similarity=0.99,
    )

    response = rag.answer("weather forecast")

    assert response.retrieved == []
    assert "documents do not contain enough information" in response.answer


def test_fake_llm_answer_cites_retrieved_source() -> None:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = ["Refund requests are accepted within 30 days."]
    store.add_many(chunks, "refunds.txt", embedder.embed(chunks))
    rag = RAGPipeline(
        embedder,
        store,
        FakeLLMClient(),
        top_k=1,
        min_similarity=0.0,
    )

    response = rag.answer("refund request")

    assert "refunds.txt" in response.answer
    assert "[Source: refunds.txt]" in response.answer


def test_offline_embedder_is_deterministic_and_has_consistent_shape() -> None:
    embedder = OfflineEmbeddingClient()
    texts = ["refund policy", "refund policy details", "support hours"]

    first = embedder.embed(texts)
    second = embedder.embed(texts)

    assert first.shape == (3, embedder.dimension)
    assert np.array_equal(first, second)
    assert cosine_similarity(first[0:1], first[1:2])[0][0] > cosine_similarity(
        first[0:1], first[2:3]
    )[0][0]

