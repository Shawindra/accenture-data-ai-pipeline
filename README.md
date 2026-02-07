# Data & AI Reference Pipeline

This project demonstrates a small but realistic Data & AI pipeline that integrates structured data (customers & transactions) with unstructured documents to support analytics and AI-driven use cases such as customer insights and document-based Q&A.

## Project Overview

This project consists of three main components:

1. **ETL Pipeline** - Loads, cleans, and validates raw customer and transaction data
2. **Feature Engineering** - Builds analytical features from transaction history
3. **RAG System** - Leverages FAISS vector search and Google Gemini LLM to answer questions about customer policies, refunds, and fraud rules

## How to Run the Project

### Prerequisites

- Python 3.8+
- pip or conda
- A Google Gemini API key (for the LLM/RAG component)

### Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API credentials:**
   - Create a `.env` file in the project root
   - Add your Google Gemini API key:
     ```
     GEMINI_API_KEY=your_api_key_here
     ```

3. **Prepare data:**
   - Place raw data files in `data/raw/`:
     - `customers.csv` - Customer master data
     - `transactions.csv` - Customer transactions
     - `documents/` - Policy, fraud guidelines and FAQ documents (txt files)

### Running the Application

#### Option 1: Interactive CLI Mode

```bash
python src/main.py
```

The application will:
1. Run the ETL pipeline to clean customer and transaction data
2. Build customer feature vectors
3. Initialize the RAG pipeline with document embeddings
4. Launch an interactive Q&A interface

**Example Usage:**

```
Your question: Are food items refundable?
Answer: Food items are non-refundable.
---
Your question: exit
Goodbye 👋
```

#### Option 2: REST API Server

```bash
python -m uvicorn src.api:app --reload
```

The API server will start at `http://127.0.0.1:8000`

**Interactive API Documentation:**
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### API Endpoints

#### POST /rag

Answer a question using the RAG pipeline.

**Request Body:**
```json
{
  "question": "Are food items refundable?"
}
```

**Response:**
```json
{
  "question": "Are food items refundable?",
  "answer": "Food items are non-refundable."
}
```

**Example cURL:**
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/rag' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "Are food items refundable?"
}'
```

## Key Assumptions & Trade-offs

### Assumptions

- **Small-scale Document Collection**: The system assumes a manageable number of policy documents (typically <100). No pagination or batch processing for embeddings.
- **Static Knowledge Base**: Documents are loaded once at startup. Real-time document updates require application restart.
- **Synchronous API Calls**: All Gemini API calls are blocking. High query volumes could cause latency.
- **Memory-based Vector Index**: FAISS index is held entirely in memory. Not suitable for massive document collections (>1M docs).
- **Data Quality**: Assumes input CSVs have consistent schema and minimal anomalies beyond what the ETL handles.

### Trade-offs

| Component | Choice | Trade-off |
|-----------|--------|-----------|
| **Vector DB** | FAISS (in-memory) | Fast, simple setup vs. no persistence or distributed querying |
| **Embedding Model** | `gemini-embedding-001` | Fast, no additional costs vs. limited customization |
| **LLM Model** | `gemini-2.5-flash` | Cost-effective, low latency vs. less sophisticated reasoning |
| **Retrieval Strategy** | Top-2 documents | Fast vs. may miss relevant context in complex queries |
| **Feature Engineering** | Basic aggregations | Quick implementation vs. limited predictive power |
| **Error Handling** | Minimal fallbacks | Simpler code vs. poor user experience on failures |

## What Could Be Improved With More Time

- **Persistent Vector Index**: Save FAISS index to disk to avoid re-embedding on every startup
- **Enhanced Feature Engineering**: Expand the customer feature set with time-based metrics such as recency, frequency, transaction trends, and simple behavioral indicators to support deeper customer insights.
- **Better Currency Handling**: Normalize multi-currency transactions to a base currency, track currency-specific trends, handle edge cases in conversion
- **Hybrid Search**: Combine semantic (vector) search with keyword-based search (BM25/TF-IDF) for improved recall
- **Lightweight predictive model**: Add a simple, interpretable model (e.g. logistic regression or tree-based model) to demonstrate how engineered features could be used for churn risk, high-value customer prediction, or anomaly detection.

## Project Structure

```
├── src/
│   ├── main.py              # Entry point, orchestrates ETL and RAG (CLI mode)
│   ├── api.py               # FastAPI server with /rag endpoint
│   ├── etl.py               # Data loading and cleaning
│   ├── features.py          # Feature engineering
│   └── llm_pipeline.py       # Embedding, indexing, and Q&A
├── data/
│   ├── raw/
│   │   ├── customers.csv
│   │   ├── transactions.csv
│   │   └── documents/
│   └── processed/
│       ├── customers_clean.csv
│       ├── transactions_clean.csv
│       └── customer_features.csv
├── .env                     # API credentials
├── requirements.txt         # Python dependencies
└── README.md
```

## Technologies Used

- **Data Processing**: Pandas
- **Vector Search**: FAISS
- **LLM & Embeddings**: Google Gemini API (Google GenAI SDK)
- **Web Framework**: FastAPI & Uvicorn
- **Environment**: Python-dotenv
