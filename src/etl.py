# src/etl.py
import pandas as pd

def load_data():
    customers = pd.read_csv("data/raw/customers.csv")
    transactions = pd.read_csv("data/raw/transactions.csv")
    return customers, transactions


def clean_customers(df):
    df = df.drop_duplicates()
    df.columns = df.columns.str.lower()
    return df


def clean_transactions(df):
    df = df.drop_duplicates().copy()
    df.columns = df.columns.str.lower()

    df.loc[:, "amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["customer_id", "amount"])

    df.loc[:, "currency"] = df["currency"].str.upper()
    df.loc[:, "currency_missing"] = df["currency"].isna()
    df.loc[:, "currency"] = df["currency"].fillna("UNKNOWN")

    df.loc[:, "category"] = df["category"].fillna("unknown")

    return df


def run_etl():
    customers, transactions = load_data()
    customers_clean = clean_customers(customers)
    transactions_clean = clean_transactions(transactions)

    customers_clean.to_csv("data/processed/customers_clean.csv", index=False)
    transactions_clean.to_csv("data/processed/transactions_clean.csv", index=False)


if __name__ == "__main__":
    run_etl()
