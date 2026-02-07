# src/llm_pipeline.py

import os
import numpy as np
import faiss
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Load env vars
load_dotenv()

# Create GenAI client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def load_documents():
    documents = []
    for file in Path("data/raw/documents").glob("*.txt"):
        documents.append(
            {
                "name": file.name,
                "text": file.read_text(encoding="utf-8")
            }
        )
    return documents


def embed_texts(texts):
    """
    Create embeddings using Google Gemini (new SDK).
    """
    response = client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=texts,
    )

    return np.array(
        [e.values for e in response.embeddings],
        dtype="float32"
    )


def build_vector_index(documents):
    texts = [doc["text"] for doc in documents]
    embeddings = embed_texts(texts)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, documents


def answer_question(question, index, documents, top_k=2):
    query_embedding = embed_texts([question])
    _, indices = index.search(query_embedding, top_k)

    retrieved_docs = [documents[i] for i in indices[0]]

    context = "\n\n".join(
        f"Document: {doc['name']}\n{doc['text']}"
        for doc in retrieved_docs
    )

    prompt = f"""
You are a customer support assistant.
Answer the question using ONLY the information provided below.
If the answer is not present, say you do not know.

INFORMATION:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="models/gemini-2.5-flash",
        contents=prompt,
    )

    return response.text.strip()

if __name__ == "__main__":
    print("Loading documents...")
    documents = load_documents()

    print("Building vector index...")
    index, documents = build_vector_index(documents)

    print("RAG system ready ✅")
    print("Type a question (or 'exit' to quit)\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ["exit", "quit"]:
            break

        answer = answer_question(question, index, documents)
        print("\nAnswer:")
        print(answer)
        print("-" * 50)
