"""Retrieval pipeline for product data using OpenAI embeddings and Pinecone."""

import logging
import os

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)
index = None

load_dotenv()

def chunk_product_documents(docs_to_chunk):
    """
    Takes a list of raw text documents and uses a RecursiveCharacterTextSplitter
    to divide them into smaller, semantically consistent text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=20,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.create_documents(docs_to_chunk)
    logger.info("Successfully split raw documents into %s text chunks.", len(chunks))
    return chunks


def initialize_pinecone_index():
    """Create or connect to the configured Pinecone serverless index."""
    global index

    # 1. Retrieve API keys safely from Colab secrets
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not configured")

    # 2. Initialize Pinecone client
    pc = Pinecone(api_key=pinecone_api_key)

    # 3. Define Index configuration
    index_name = "text-embedding-3-small"
    dimension = 1536  # Must match text-embedding-3-small output size

    # Check if the index already exists; if not, create it
    if not pc.has_index(index_name):
        logger.info(f"Creating new Pinecone index: {index_name}...")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )

    # Connect to and return the index
    connected_index = pc.Index(index_name)
    logger.info(f"Successfully connected to Pinecone index: {index_name}")
    return connected_index


def get_openai_embedding(text_to_embed: str) -> list[float]:
    """Generate an embedding with text-embedding-3-small."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")

    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text_to_embed
    )
    return response.data[0].embedding


def retrieve(query: str, top_k: int = 5) -> str:
    """
    Embeds the user query, retrieves top_k matches from the Pinecone vector index,
    and joins their content into a single cohesive string for context injection.
    """
    global index

    logger.info("Retriever called for query: %s", query)

    if index is None:
        index = initialize_pinecone_index()

    query_embedding = get_openai_embedding(query)

    # 2. Query the Pinecone Index
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    matches = results.get("matches", [])
    logger.info("Pinecone returned %d matches for query.", len(matches))

    # 3. Compile the context
    retrieved_texts = []

    for match in matches:
        text_chunk = match.get('metadata', {}).get('chunk_text', 'No context available.')
        retrieved_texts.append(text_chunk)

    return "\n---\n".join(retrieved_texts)


retriever = RunnableLambda(retrieve)