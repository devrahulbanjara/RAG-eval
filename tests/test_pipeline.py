"""The RAG app itself, with Pinecone, the embedding model and OpenAI faked."""

from types import SimpleNamespace

import numpy as np

from src import generate_response, llm
from src.index_to_pinecone import NAMESPACE, QUERY_PREFIX


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, text, normalize_embeddings):
        self.calls.append((text, normalize_embeddings))
        return np.array([0.1, 0.2])


class FakeIndex:
    def __init__(self):
        self.calls = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "matches": [
                {
                    "score": 0.91,
                    "metadata": {"chunk_text": "  Grant of cover.  ", "source": "a"},
                },
                {
                    "score": 0.85,
                    "metadata": {"chunk_text": "Exclusion.", "source": "b"},
                },
            ]
        }


def test_retrieve_prefixes_the_query_and_keeps_pinecone_order(monkeypatch):
    embedder, index = FakeEmbedder(), FakeIndex()
    monkeypatch.setattr(generate_response, "_get_embedding_model", lambda: embedder)
    monkeypatch.setattr(generate_response, "get_pinecone_index", lambda name: index)

    chunks = generate_response.retrieve("Is knee replacement covered?", top_k=2)

    assert embedder.calls == [(QUERY_PREFIX + "Is knee replacement covered?", True)]
    (query,) = index.calls
    assert query["namespace"] == NAMESPACE
    assert query["top_k"] == 2
    assert query["include_metadata"] is True
    assert [chunk["source"] for chunk in chunks] == ["a", "b"]
    assert chunks[0]["score"] == 0.91


def test_context_is_labelled_with_its_source():
    chunks = [{"text": "  Grant of cover.\n", "source": "hdfc_ergo_health"}]
    assert generate_response.format_as_context(chunks) == [
        "[hdfc_ergo_health]\nGrant of cover."
    ]


def test_generator_sends_every_chunk_and_the_question(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content="Covered after 24 months.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm, "_client", lambda: fake_client)

    answer = llm.generate_response_from_context(
        "Is knee replacement covered?", ["[a]\nfirst", "[b]\nsecond"]
    )

    assert answer == "Covered after 24 months."
    assert sent["model"] == llm.LLM_MODEL
    assert sent["temperature"] == 0
    system, user = sent["messages"]
    assert system == {"role": "system", "content": llm.SYSTEM_PROMPT}
    assert "[a]\nfirst\n\n[b]\nsecond" in user["content"]
    assert (
        user["content"]
        .rstrip()
        .endswith("Question: Is knee replacement covered?\n\nAnswer:")
    )
