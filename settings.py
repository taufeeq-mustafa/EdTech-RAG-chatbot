# settings.py
import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")

INDEX_NAME = "physics2e"
CHUNK_JSON_PATH = "data/physics2e_chunks.json"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
LLM_MODEL_NAME = os.getenv("GOOGLE_GENAI_MODEL_NAME")

