# src/features.py
import pandas as pd

def build_customer_features(customers, transactions):
    # Currency-agnostic feature
    tx_count = transactions.groupby("customer_id").agg(
        transaction_count=("transaction_id", "count")
    ).reset_index()

    # Currency-specific features (EUR only)
    eur_tx = transactions[transactions["currency"] == "EUR"]

    eur_agg = eur_tx.groupby("customer_id").agg(
        avg_amount_eur=("amount", "mean"),
        total_amount_eur=("amount", "sum")
    ).reset_index()

    features = customers.merge(tx_count, on="customer_id", how="left")
    features = features.merge(eur_agg, on="customer_id", how="left")

    features.fillna(0, inplace=True)

    features["high_value_customer"] = features["total_amount_eur"] > 1000

    return features

if __name__ == "__main__":
    print("Building customer features...")
    customers = pd.read_csv("data/processed/customers_clean.csv")
    transactions = pd.read_csv("data/processed/transactions_clean.csv")

    features = build_customer_features(customers, transactions)
    features.to_csv("data/processed/customer_features.csv", index=False)

    print("Customer features generated ✅")
