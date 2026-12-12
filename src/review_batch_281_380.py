
import pandas as pd
from pathlib import Path

source = Path("data/interim/possible_smartphones_181_to_end.csv")

df = pd.read_csv(source)
batch = df.iloc[100:200].copy()

# Clearly non-smartphone products
exclude_asins = {
    "B01IMTX9MG",  # BLU Energy Diamond Mini
    "B0BKJX9FBP",  # Alcatel Go Flip 3
    "B002KI96L4",  # CECT Mini KA08
    "B01F3AZHOK",  # BLU Touchbook M7 tablet
    "B004IJCMQ4",  # Casio GzOne Boulder
    "B0758G556X",  # Alcatel router
    "B07FF9RRL3",  # Novatel MiFi router
    "B00H5FS870",  # JXD gaming tablet
    "B003A4HWO0",  # LG Arena
    "B00AFJBRVM",  # IPRO i7320 feature phone
    "B003KGB5T6",  # Motorola Motocubo A45 ECO
    "B074Q3SG3P",  # Apple Watch
    "B003BSXOS8",  # LG GD880 Mini
    "B00BSGHWME",  # BLU Spark TV feature phone
}

# Need additional model verification
manual_asins = {
    "B00A6FX4SY",  # Generic I9300 Style Android
    "B00DMP24Z4",  # Generic senior citizen phone
}

def classify(asin):
    if asin in exclude_asins:
        return "EXCLUDE"
    if asin in manual_asins:
        return "NEEDS_MANUAL_CHECK"
    return "KEEP"

batch["review_status"] = batch["parent_asin"].apply(classify)

def reason(row):
    if row["review_status"] == "EXCLUDE":
        return "Feature phone, tablet, router, smartwatch or non-smartphone device"
    if row["review_status"] == "NEEDS_MANUAL_CHECK":
        return "Model or operating system needs verification"
    return "Title indicates a smartphone or smartphone operating system"

batch["review_reason"] = batch.apply(reason, axis=1)

output = Path("data/interim/reviewed_smartphone_products_281_380.csv")
batch.to_csv(output, index=False)

print("\nCLASSIFICATION COMPLETED")
print("------------------------")
print(batch["review_status"].value_counts())
print("\nTotal records:", len(batch))
print("\nSaved:", output)

