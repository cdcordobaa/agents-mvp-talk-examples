from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load .env from parent directory
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

PERSIST_DIR = "data/chroma"
COLLECTION = "supergizmo_policies"
EMBED_MODEL = "gemini-embedding-001"


@dataclass
class Hit:
    doc_id: str
    text: str
    score: float


def client_and_collection():
    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    # Use the new Chroma client API
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_or_create_collection(
        name=COLLECTION, 
        metadata={"hnsw:space": "cosine"}
    )
    return client, col


def embed_texts(texts: List[str]) -> List[List[float]]:
    cli = genai.Client()  # gets GEMINI_API_KEY from env
    result = cli.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
    )
    return [e.values for e in result.embeddings]


def seed_docs(pairs: List[Tuple[str, str]]):
    """pairs: [(doc_id, text), ...]"""
    _, col = client_and_collection()
    ids = [doc for doc, _ in pairs]
    docs = [txt for _, txt in pairs]
    embs = embed_texts(docs)
    col.upsert(ids=ids, documents=docs, embeddings=embs)


def search(query: str, k: int = 4) -> List[Hit]:
    _, col = client_and_collection()
    [q_emb] = embed_texts([query])
    
    # Get all documents - default get() returns all data including IDs
    all_data = col.get()
    
    res = col.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["distances", "documents"],
    )
    
    hits: List[Hit] = []
    if res["documents"] and res["documents"][0]:
        for i, doc in enumerate(res["documents"][0]):
            d = res["distances"][0][i]
            sim = 1 - d  # cosine space in Chroma
            
            # Find the actual document ID by matching the document text
            doc_id = f"doc_{i}"  # fallback
            if all_data['documents'] and all_data['ids']:
                try:
                    doc_index = all_data['documents'].index(doc)
                    doc_id = all_data['ids'][doc_index]
                except ValueError:
                    pass  # use fallback
            
            hits.append(Hit(doc_id=doc_id, text=doc, score=sim))
    return hits 