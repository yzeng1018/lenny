"""
retrieve.py — Used by Claude Code to retrieve context from ChromaDB.
Usage: .venv/bin/python retrieve.py "your question here"
"""
import sys
import json
import chromadb
from sentence_transformers import SentenceTransformer

query = " ".join(sys.argv[1:])
model = SentenceTransformer("all-MiniLM-L6-v2")
embedding = model.encode([query])[0].tolist()

client = chromadb.PersistentClient(path="chroma_db")
col = client.get_collection("lenny")
results = col.query(query_embeddings=[embedding], n_results=8,
                    include=["documents", "metadatas", "distances"])

output = []
for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
    output.append({
        "title": meta["title"],
        "type": meta["type"],
        "date": meta.get("date", ""),
        "guest": meta.get("guest", ""),
        "similarity": round(1 - dist, 3),
        "text": doc,
    })

print(json.dumps(output, ensure_ascii=False, indent=2))
