import os
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

from rag_api.utils.constants import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, DEFAULT_TOP_K


def scrape_and_save(urls: list[str], filepath: str) -> dict:
    """Scrape each URL and overwrite filepath with combined content."""
    # Overwrite file on each ingest to avoid duplicate chunks
    open(filepath, "w").close()

    processed = 0
    errors = {}

    for url in urls:
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(str(soup))
            processed += 1
        except Exception as e:
            errors[url] = str(e)

    return {"processed": processed, "errors": errors}


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def embed_and_store(chunks: list[str], collection, embedding_model: SentenceTransformer) -> int:
    """Clear collection and store new chunks."""
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    embeddings = embedding_model.encode(chunks, show_progress_bar=False).tolist()
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk-{i}" for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve_context(
    query: str,
    collection,
    embedding_model: SentenceTransformer,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[str]]:
    query_emb = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_emb, n_results=top_k)
    docs = results["documents"][0] if results["documents"] else []
    return "\n\n".join(docs), docs


def rag_ask(
    query: str,
    collection,
    embedding_model: SentenceTransformer,
    generative_model,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[str]]:
    context, chunks = retrieve_context(query, collection, embedding_model, top_k)

    prompt = f"""Use the context below to answer the question. Be concise and specific.
If the answer isn't in the context, say so.

Context:
{context}

Question: {query}

Answer:"""

    response = generative_model.generate_content(prompt)
    return response.text, chunks
