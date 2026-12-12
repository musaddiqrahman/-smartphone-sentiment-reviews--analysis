
import pandas as pd

file = "data/interim/all_pending_products_for_final_review.csv"

df = pd.read_csv(file)

columns = [
    "parent_asin",
    "title",
    "brand",
    "model",
    "operating_system",
    "os",
    "form_factor",
    "decision",
    "final_decision",
    "pending_source"
]

print("\nMISSING INFORMATION REPORT")
print("--------------------------")

for col in columns:
    if col in df.columns:
        missing = df[col].isna().sum()
        print(f"{col}: {missing} missing")

print("\nPRODUCT SAMPLE")
print("--------------")

print(
    df[columns]
    .head(15)
    .to_string(index=False)
)

print("\nCURRENT STATUS COUNTS")
print("---------------------")

print(df["pending_source"].value_counts())

print("\nINSPECTION COMPLETE")
