from app import retriever as retriever_module
from app.retriever import retrieve


def test_retrieve_returns_real_pinecone_context():
    """Verify retrieval against the configured real Pinecone index."""
    result = retrieve("Best TV", top_k=3)

    print("Retrieved Pinecone context:")
    print(result)

    assert isinstance(result, str)
    assert result.strip()
