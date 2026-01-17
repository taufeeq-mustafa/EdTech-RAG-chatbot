# Physics Chatbot - EdTech Project

A sophisticated AI-powered chatbot system designed to answer physics questions using retrieval-augmented generation (RAG). The system combines semantic search with generative AI to provide accurate, context-aware answers based on physics educational content.

## 📋 Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system that:
- Embeds physics textbook content into vector embeddings
- Stores embeddings in Pinecone for fast semantic search
- Retrieves relevant context chunks based on user questions
- Uses Google Gemini API to generate accurate answers
- Provides both CLI and FastAPI interfaces for interaction

## 🏗️ Project Structure

```
Edtech/
├── app.py                      # FastAPI web server interface
├── main.py                     # CLI interface for chatbot
├── query_pinecone.py          # Direct Pinecone query utility
├── settings.py                # Configuration and environment variables
├── requirements.txt           # Python dependencies
├── data/
│   └── physics2e_chunks.json  # Physics textbook chunks in JSON format
├── generator/
│   ├── __init__.py
│   └── generator.py           # Core RetrieverGenerator class
└── indexing/
    ├── index_pinecone.py      # Script to index chunks into Pinecone
    └── query_test.py          # Testing utilities
```

## 📦 Dependencies

All required packages are listed in `requirements.txt`:

```
pinecone              # Vector database for semantic search
sentence-transformers # Embedding model (all-MiniLM-L6-v2)
langchain-core       # Core langchain components
langchain-community  # Community integrations
langchain-google-genai # Google Generative AI integration
google-ai-generativelanguage # Google AI language support
fastapi              # Web framework for API
uvicorn              # ASGI server for FastAPI
```

## 🔑 Configuration

Configuration is managed in `settings.py` using environment variables:

```python
PINECONE_API_KEY          # Your Pinecone API key
PINECONE_ENV              # Pinecone environment (e.g., 'us-east1-aws')
GEMINI_API_KEY            # Google Gemini API key
GOOGLE_API_KEY            # Alternative Google API key
GOOGLE_GENAI_MODEL_NAME   # Gemini model to use (e.g., 'gemini-pro')
```

### Required Settings:
- `INDEX_NAME` = "physics2e" (Pinecone index name)
- `EMBEDDING_MODEL_NAME` = "all-MiniLM-L6-v2" (Sentence-Transformers model)
- `CHUNK_JSON_PATH` = "data/physics2e_chunks.json" (Path to physics chunks)

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENV=your_pinecone_environment
GEMINI_API_KEY=your_gemini_api_key
GOOGLE_GENAI_MODEL_NAME=gemini-pro
```

### 3. Prepare Data

Place your physics textbook chunks in JSON format at `data/physics2e_chunks.json`:

```json
[
  {
    "text": "Newton's first law states that...",
    "chapter": 1,
    "page": 10
  },
  {
    "text": "The second law of motion...",
    "chapter": 2,
    "page": 25
  }
]
```

Each chunk should have:
- `text` (required): The actual content text
- `chapter` (optional): Chapter number
- `page` (optional): Page number

### 4. Index Data into Pinecone

```bash
python indexing/index_pinecone.py
```

This script will:
- Create a Pinecone index if it doesn't exist (dimension: 384, metric: cosine)
- Embed all chunks using the sentence-transformers model
- Upload embeddings to Pinecone with metadata

## 💻 Usage

### Option 1: CLI Interface

Run the interactive command-line chatbot:

```bash
python main.py
```

Then interact with the chatbot:
```
Enter your question (or 'exit' to quit): What is Newton's first law?
Answer: Newton's first law states that...

Enter your question (or 'exit' to quit): exit
```

### Option 2: FastAPI Web Server

Start the API server:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### API Endpoints

**POST /chat** - Ask a physics question

Request body:
```json
{
  "question": "What is the law of conservation of energy?"
}
```

Response:
```json
{
  "answer": "The law of conservation of energy states that energy cannot be created or destroyed, only transformed from one form to another."
}
```

Access the interactive API documentation at `http://localhost:8000/docs`

### Option 3: Direct Pinecone Query

Query the index directly without generating an answer:

```bash
python query_pinecone.py
```

Enter your question when prompted to see the top 5 relevant chunks with similarity scores.

## 🔧 Core Components

### RetrieverGenerator Class (`generator/generator.py`)

The main class that orchestrates the RAG pipeline:

```python
from generator.generator import RetrieverGenerator

rg = RetrieverGenerator()

# Get answer to a question
answer = rg.answer("What is momentum?", top_k=5)
```

**Methods:**

- `retrieve(question, top_k=5)` - Retrieve top K relevant chunks
- `generate_answer(question, context_chunks)` - Generate answer using context
- `answer(question, top_k=5)` - Complete RAG pipeline (retrieve + generate)

### Pinecone Indexing (`indexing/index_pinecone.py`)

Handles the indexing pipeline:

- Creates Pinecone index with serverless configuration
- Encodes all chunks into embeddings
- Uploads vectors with metadata to Pinecone

## 📊 How It Works

1. **Embedding**: User's question is converted to a vector embedding using the sentence-transformers model
2. **Retrieval**: The embedding is queried against Pinecone to find the top K most similar chunks
3. **Context Building**: Retrieved chunk texts are combined into a context string
4. **Generation**: The context and question are sent to Google Gemini to generate an answer
5. **Response**: The generated answer is returned to the user

## 🛠️ Advanced Configuration

### Adjust Retrieval Results

In `main.py` or `app.py`, modify the `top_k` parameter:

```python
answer = rg.answer(question, top_k=10)  # Retrieve top 10 chunks instead of 5
```

### Change Embedding Model

Modify `EMBEDDING_MODEL_NAME` in `settings.py`:

```python
EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"  # Higher quality embeddings
```

Then re-index: `python indexing/index_pinecone.py`

### Change LLM Model

Modify `GOOGLE_GENAI_MODEL_NAME` in `settings.py`:

```python
GOOGLE_GENAI_MODEL_NAME = "gemini-1.5-pro"  # Use different Gemini model
```

## 📝 Data Format

### JSON Chunks Format

The `physics2e_chunks.json` file should contain an array of chunk objects:

```json
[
  {
    "text": "Detailed physics content here...",
    "chapter": 3,
    "page": 45
  }
]
```

**Field Descriptions:**
- `text`: Required. The actual content of the chunk (300-500 words recommended)
- `chapter`: Optional. Chapter number for reference
- `page`: Optional. Page number for reference

## 🐛 Troubleshooting

### Issue: "Pinecone API key not found"
**Solution:** Ensure `.env` file has `PINECONE_API_KEY` set correctly

### Issue: "Index not found" error during query
**Solution:** Run `python indexing/index_pinecone.py` to create and index the data

### Issue: "Empty answers" or irrelevant responses
**Solution:** 
- Increase `top_k` value to retrieve more context
- Check that chunk data is properly formatted in JSON
- Verify that chunks contain sufficient relevant information

### Issue: Slow query performance
**Solution:**
- Use faster embedding model (though less accurate)
- Implement query result caching
- Increase Pinecone index replicas (paid feature)

## 🔐 Security Notes

- Never commit `.env` file with real API keys
- Store API keys securely in environment variables
- Consider adding authentication to the FastAPI endpoints
- Validate and sanitize user inputs before processing

## 📈 Performance Optimization

1. **Batch Indexing**: The system processes embeddings in batches of 100 for efficiency
2. **Caching**: Consider caching frequently asked questions
3. **Async Processing**: FastAPI uses async handlers for concurrent requests
4. **Embedding Reuse**: Embeddings are computed once and stored permanently

## 🤝 Contributing

To extend this project:

1. Add more physics content to `data/physics2e_chunks.json`
2. Implement caching layer for common questions
3. Add query analytics and logging
4. Implement user authentication for FastAPI
5. Add advanced prompt engineering for better answers

## 📚 Resources

- **Pinecone Documentation**: https://docs.pinecone.io
- **Sentence-Transformers**: https://www.sbert.net
- **LangChain Documentation**: https://python.langchain.com
- **FastAPI Documentation**: https://fastapi.tiangolo.com
- **Google Generative AI**: https://ai.google.dev

## 📄 License

[Add your license information here]

## 📧 Contact

[Add your contact information here]

---

**Last Updated**: January 17, 2026
