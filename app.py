from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from generator.generator import RetrieverGenerator

app = FastAPI(title="Physics Chatbot")
rg = RetrieverGenerator()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        answer = rg.answer(question)
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
