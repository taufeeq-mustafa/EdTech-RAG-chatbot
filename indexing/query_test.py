from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from settings import (
    PINECONE_API_KEY,
    INDEX_NAME,
    EMBEDDING_MODEL_NAME
)

def main():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    question = "What is Gauss's Law in electrostatics?"

    query_vector = model.encode(question).tolist()

    result = index.query(
        vector=query_vector,
        top_k=5,
        include_metadata=True
    )

    print("\n🔍 Question:")
    print(question)
    print("\n📚 Top retrieved chunks:\n")

    for match in result["matches"]:
        print(f"Score: {match['score']:.4f}")
        print(f"Chapter: {match['metadata'].get('chapter', 'N/A')}")
        print(f"Text preview: {match['metadata']['text'][:300]}...\n")

if __name__ == "__main__":
    main()
