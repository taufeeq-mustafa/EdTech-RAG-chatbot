from langchain_google_genai import GoogleGenerativeAI
import pinecone
from sentence_transformers import SentenceTransformer
from settings import GEMINI_API_KEY, LLM_MODEL_NAME, PINECONE_API_KEY, PINECONE_ENV, INDEX_NAME, EMBEDDING_MODEL_NAME

class RetrieverGenerator:
    def __init__(self):
    
        self.pinecone_client = pinecone.Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pinecone_client.Index(INDEX_NAME)
        
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.llm = GoogleGenerativeAI(api_key=GEMINI_API_KEY, model=LLM_MODEL_NAME)

    def retrieve(self, question, top_k=5):
        query_vec = self.embedder.encode(question).tolist()
        results = self.index.query(vector=query_vec, top_k=top_k, include_metadata=True)
        return results.matches

    def generate_answer(self, question, context_chunks):
        context_text = "\n\n".join(context_chunks)
        prompt = f"Use the following context to answer the question:\n{context_text}\n\nQuestion: {question}\nAnswer:"
        response = self.llm.invoke(prompt)
        return response.strip()

    def answer(self, question, top_k=5):
        matches = self.retrieve(question, top_k=top_k)
        context_chunks = [match.metadata.get('text', '') for match in matches]
        return self.generate_answer(question, context_chunks)
