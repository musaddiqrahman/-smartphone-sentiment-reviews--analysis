
import pandas as pd

source_file = "data/interim/possible_smartphones_181_to_end.csv"
output_file = "data/interim/reviewed_smartphone_products_481_580.csv"

df = pd.read_csv(source_file)

# Products 481 to 580
batch = df.iloc[300:400].copy()

if len(batch) != 100:
    raise ValueError(f"Expected 100 products, found {len(batch)}")

# Preliminary exclusions: feature phones, basic phones, or non-phone items
exclude_asins = {
    "B000M0BL3S",  # Sanyo SCP-7000
    "B008GX45NQ",  # RCA T1 QWERTY phone
    "B01IMTX9PS",  # BLU Energy Diamond Mini
    "B005K8AUW0",  # Motorola EX126
    "B004AWISLC",  # TTfone Mercury
    "B0092KJEB0",  # LG T375 Cookie Smart
    "B007WDNQ7C",  # Sanyo SCP-2700
    "B085P16MD8",  # TracFone service plan
    "B00K1KHPIO",  # Pantech Pursuit 2
    "B00AA6WX3Q",  # BLU S190i Hero
    "B0092KJECE",  # LG T375 Cookie Smart
    "B00II433HW",  # BLU Hero JR S250
    "B08JLVQB36",  # BLU Z5
    "B00A3BKOSO",  # Alcatel One Touch 901S
    "B008LVC6NO",  # LG Cookie Smart T375
}

# Uncertain product identity or smartphone classification
manual_asins = {
    "B079NJD6T2",  # HTC EVO 10: model/title needs verification
    "B00H87XB2W",  # Life One Quad Band: exact model unclear
    "B095YBT9GR",  # WWJ Note30 Plus: generic model, verify
}

batch["review_status"] = "KEEP"
batch["review_reason"] = "Preliminary smartphone identification from product title"

batch.loc[
    batch["parent_asin"].isin(exclude_asins),
    "review_status"
] = "EXCLUDE"

batch.loc[
    batch["parent_asin"].isin(exclude_asins),
    "review_reason"
] = "Appears to be a feature phone, basic phone, or non-phone item"

batch.loc[
    batch["parent_asin"].isin(manual_asins),
    "review_status"
] = "NEEDS_MANUAL_CHECK"

batch.loc[
    batch["parent_asin"].isin(manual_asins),
    "review_reason"
] = "Product model or smartphone classification needs verification"

# Verify every listed ASIN exists in this batch
found_asins = set(batch["parent_asin"])
missing = (exclude_asins | manual_asins) - found_asins

if missing:
    raise ValueError(f"ASINs not found in this batch: {missing}")

batch["batch_position"] = range(481, 581)

batch.to_csv(output_file, index=False)

print("\nCLASSIFICATION COMPLETED")
print("------------------------")
print(batch["review_status"].value_counts())
print("\nTotal records:", len(batch))
print("\nSaved:", output_file)
