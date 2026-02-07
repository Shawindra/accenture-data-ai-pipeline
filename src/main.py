# src/main.py

import pandas as pd
from etl import run_etl
from features import build_customer_features
from llm_pipeline import load_documents, build_vector_index, answer_question


def main():
    print("=== Running ETL ===")
    run_etl()

    print("=== Loading cleaned data ===")
    customers = pd.read_csv("data/processed/customers_clean.csv")
    transactions = pd.read_csv("data/processed/transactions_clean.csv")

    print("=== Building customer features ===")
    customer_features = build_customer_features(customers, transactions)
    customer_features.to_csv(
        "data/processed/customer_features.csv",
        index=False
    )

    print("Customer features saved ✅")

    print("\n=== Initializing RAG pipeline ===")
    documents = load_documents()
    index, documents = build_vector_index(documents)

    print("RAG system ready ✅")
    print("Ask a question (type 'exit' to quit)\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("Goodbye 👋")
            break

        answer = answer_question(question, index, documents)
        print("\nAnswer:")
        print(answer)
        print("-" * 50)


if __name__ == "__main__":
    main()
