
import pandas as pd

file = "data/interim/all_pending_products_for_final_review.csv"

df = pd.read_csv(file)

columns_to_check = [
    "brand",
    "model",
    "operating_system",
    "os",
    "form_factor"
]

missing_mask = df[columns_to_check].isna().any(axis=1)

research = df[missing_mask].copy()

output = "data/interim/products_requiring_research.csv"

research.to_csv(output, index=False)

print("\nRESEARCH LIST CREATED")
print("---------------------")
print("Total pending products:", len(df))
print("Products requiring research:", len(research))
print("Products with complete listed fields:", len(df) - len(research))

print("\nFirst 20 products:")
print(
    research[["parent_asin", "title", "brand", "model",
              "operating_system", "os", "form_factor"]]
    .head(20)
    .to_string(index=False)
)

print("\nSaved:", output)
