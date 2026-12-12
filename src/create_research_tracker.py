
import pandas as pd

source = "data/interim/all_pending_products_for_final_review.csv"

df = pd.read_csv(source)

# Research tracking columns
df["verified_model"] = ""
df["verified_operating_system"] = ""
df["verified_device_type"] = ""
df["evidence_source"] = ""
df["verification_notes"] = ""
df["verification_status"] = "NOT_VERIFIED"
df["research_decision"] = ""

output = "data/interim/product_research_tracker.csv"

df.to_csv(output, index=False)

print("\nRESEARCH TRACKER CREATED")
print("------------------------")
print("Total products:", len(df))
print("Not verified:", (df["verification_status"] == "NOT_VERIFIED").sum())
print("Research columns added:")
print([
    "verified_model",
    "verified_operating_system",
    "verified_device_type",
    "evidence_source",
    "verification_notes",
    "verification_status",
    "research_decision"
])
print("\nSaved:", output)

