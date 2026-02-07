from fastapi import FastAPI
from pydantic import BaseModel
from .llm_pipeline import load_documents, build_vector_index, answer_question

app = FastAPI(title="RAG Service")

# Initialize once
documents = load_documents()
index, documents = build_vector_index(documents)

class Question(BaseModel):
    question: str

@app.post("/rag")
def rag_qa(payload: Question):
    answer = answer_question(
        payload.question,
        index,
        documents
    )
    return {
        "question": payload.question,
        "answer": answer
    }
