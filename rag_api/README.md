# Website RAG API

A FastAPI service that scrapes websites, indexes content into ChromaDB using local embeddings, and answers questions via Google Gemini.

## Prerequisites

- Python 3.10+
- A valid [Google Gemini API key](https://aistudio.google.com/app/apikey)

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key

# 3. Start the server (run from the rag_api/ directory)
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/rag/ingest` | Scrape URLs and index content into ChromaDB |
| `POST` | `/rag/query` | Ask a question against indexed content |
| `GET` | `/rag/status` | Check DB state and loaded models |

### POST /rag/ingest

**Request**
```json
{
  "urls": ["https://www.w3schools.com/python/python_file_write.asp"]
}
```

**Response**
```json
{
  "message": "Ingest complete",
  "chunks_stored": 42,
  "urls_processed": 1
}
```

### POST /rag/query

**Request**
```json
{
  "question": "How do you write to a file in Python?",
  "top_k": 3
}
```

**Response**
```json
{
  "answer": "To write to a file in Python, use the open() function with mode 'w' ...",
  "context_chunks": ["...", "...", "..."]
}
```

### GET /rag/status

**Response**
```json
{
  "status": "ok",
  "chunks_in_db": 42,
  "embedding_model": "all-MiniLM-L6-v2",
  "generative_model": "gemini-2.5-pro"
}
```

## Notes

- Each `POST /rag/ingest` call **overwrites** previously indexed content to avoid duplicate chunks.
- The embedding model (`all-MiniLM-L6-v2`) runs locally — no external API needed for indexing.
- ChromaDB data persists in `CHROMA_DIR` between restarts.
