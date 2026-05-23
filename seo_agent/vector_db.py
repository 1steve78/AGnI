import os
import chromadb
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Define embedding model cache. Instantiated lazily.
_embeddings = None

def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        _embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return _embeddings

# Initialize ChromaDB client (persistent local directory)
CHROMA_PATH = os.path.join(os.getcwd(), "chroma_db")
client = chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(allow_reset=True))

def get_or_create_collection(collection_name: str = "seo_knowledge"):
    """Gets the main collection used by the SEO agent."""
    return client.get_or_create_collection(name=collection_name)

def add_to_vector_db(texts: list[str], metadatas: list[dict], ids: list[str], collection_name: str = "seo_knowledge"):
    """Generates embeddings via HuggingFace and inserts them into ChromaDB."""
    collection = get_or_create_collection(collection_name)
    embeds = _get_embeddings().embed_documents(texts)
    collection.add(
        embeddings=embeds,
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )

def search_vector_db(query: str, n_results: int = 5, collection_name: str = "seo_knowledge") -> list[dict]:
    """Searches ChromaDB text embeddings for the nearest semantic matches."""
    collection = get_or_create_collection(collection_name)
    query_embed = _get_embeddings().embed_query(query)
    
    results = collection.query(
        query_embeddings=[query_embed],
        n_results=n_results
    )
    
    # Format results to be easily readable by the LLM
    formatted = []
    if results and results["documents"]:
        for i in range(len(results["documents"][0])):
            formatted.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else None
            })
    return formatted
