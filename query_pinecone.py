# query_pinecone.py

import pinecone
from sentence_transformers import SentenceTransformer
from settings import PINECONE_API_KEY, PINECONE_ENV, INDEX_NAME, EMBEDDING_MODEL_NAME

def query_pinecone(question, top_k=5):
    # Initialize Pinecone
    pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
    index = pinecone.Index(INDEX_NAME)
    
    # Load embedding model
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    # Embed query
    query_vector = model.encode(question).tolist()
    
    # Query Pinecone index
    result = index.query(query_vector, top_k=top_k, include_metadata=True)
    
    return result.matches

def main():
    question = input("Enter your question: ")
    matches = query_pinecone(question, top_k=5)
    
    print("\nTop relevant chunks:\n")
    for match in matches:
        print(f"Score: {match.score:.4f}")
        print(f"ID: {match.id}")
        print(f"Metadata: {match.metadata}")
        print()

if __name__ == "__main__":
    main()
