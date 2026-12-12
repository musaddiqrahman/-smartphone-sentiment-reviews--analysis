
import pandas as pd
from pathlib import Path

old_file = Path("data/interim/smartphone_asin_allowlist.csv")
pending_file = Path("data/interim/pending_smartphone_final_decisions.csv")
output_file = Path("data/interim/smartphone_asin_allowlist_expanded.csv")

old_df = pd.read_csv(old_file)
pending_df = pd.read_csv(pending_file)

# Sirf KEEP products select karo
new_df = pending_df[
    pending_df["classification"].astype(str).str.upper() == "KEEP"
][["parent_asin", "title"]].copy()

new_df["source_file"] = "pending_smartphone_final_decisions.csv"

# Existing allowlist ke same columns rakho
new_df = new_df[old_df.columns]

# Combine old and new products
combined = pd.concat([old_df, new_df], ignore_index=True)

# ASIN duplicates remove karo
combined["parent_asin"] = combined["parent_asin"].astype(str).str.strip()
combined = combined.drop_duplicates(subset="parent_asin", keep="first")

combined.to_csv(output_file, index=False)

print("EXPANDED ALLOWLIST CREATED")
print("Previous products:", len(old_df))
print("New KEEP products:", len(new_df))
print("Final unique products:", len(combined))
print("Duplicate ASINs:", combined["parent_asin"].duplicated().sum())
print("Saved:", output_file)

