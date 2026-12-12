
import pandas as pd

file_path = "data/processed/smartphone_reviews_final_candidate.csv"

df = pd.read_csv(file_path)

print("VERIFIED PURCHASE DATA CHECK")
print("----------------------------")

print("\nColumn values:")
print(df["verified_purchase"].value_counts(dropna=False))

print("\nMissing values:")
print(df["verified_purchase"].isna().sum())

print("\nTotal reviews:")
print(len(df))
