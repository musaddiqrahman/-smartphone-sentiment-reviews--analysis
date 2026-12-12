import pandas as pd

file = "data/interim/validated_smartphone_candidates.csv"

df = pd.read_csv(file)

manual = df[
    df["final_decision"] == "MANUAL_REVIEW"
].copy()

print("Manual review products:", len(manual))

print("\nFirst 50 products:\n")

print(
    manual[["parent_asin", "title", "brand", "form_factor"]]
    .head(50)
    .to_string(index=False)
)