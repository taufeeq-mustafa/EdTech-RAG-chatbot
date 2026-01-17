import json
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

from settings import (
    PINECONE_API_KEY,
    PINECONE_ENV,
    INDEX_NAME,
    CHUNK_JSON_PATH,
    EMBEDDING_MODEL_NAME
)


def main():
    # -----------------------------
    # 1. Init Pinecone client
    # -----------------------------
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # -----------------------------
    # 2. Create index if missing
    # -----------------------------
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,  # all-MiniLM-L6-v2
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region=PINECONE_ENV
            )
        )

    index = pc.Index(INDEX_NAME)

    # -----------------------------
    # 3. Load embedding model
    # -----------------------------
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # -----------------------------
    # 4. Load chunked JSON
    # -----------------------------
    with open(CHUNK_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # -----------------------------
    # 5. Create vectors (SAFE metadata)
    # -----------------------------
    vectors = []
    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk["text"]).tolist()

        metadata = {
            "text": chunk["text"]
        }

        # Pinecone does NOT allow null metadata
        if chunk.get("chapter") is not None:
            metadata["chapter"] = str(chunk["chapter"])

        if chunk.get("page") is not None:
            metadata["page"] = int(chunk["page"])

        vectors.append({
            "id": f"physics2e_chunk_{i}",
            "values": embedding,
            "metadata": metadata
        })

    # -----------------------------
    # 6. Batch upsert
    # -----------------------------
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i:i + batch_size])

    print(f"✅ Successfully indexed {len(vectors)} chunks into Pinecone")


if __name__ == "__main__":
    main()
