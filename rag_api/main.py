import os
from contextlib import asynccontextmanager

import chromadb
import google.generativeai as genai
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer

from rag_api.controllers import rag_controller
from rag_api.utils.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.DATA_DIR, exist_ok=True)
    os.makedirs(settings.CHROMA_DIR, exist_ok=True)

    print("Loading embedding model...")
    app.state.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)

    chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DIR)
    app.state.collection = chroma_client.get_or_create_collection(name=settings.COLLECTION_NAME)

    genai.configure(api_key=settings.GEMINI_API_KEY)
    app.state.generative_model = genai.GenerativeModel(settings.GEMINI_MODEL)

    app.state.settings = settings

    print("Startup complete.")
    yield


app = FastAPI(title="Website RAG API", lifespan=lifespan)
app.include_router(rag_controller.router)
