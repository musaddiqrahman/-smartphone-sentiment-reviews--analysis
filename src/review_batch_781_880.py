
import pandas as pd
from pathlib import Path

input_file = Path("data/interim/possible_smartphones_781_880.csv")
output_file = Path("data/interim/reviewed_smartphone_products_781_880.csv")

df = pd.read_csv(input_file)

exclude_asins = {
    "B08MXPM6MJ",  # Zanco Tiny T2 mini phone
    "B08M4FDGX7",  # LG G Pad tablet
    "B0711S4T9J",  # Huawei WiFi hotspot
    "B0093K949G",  # Pantech Pursuit feature phone
    "B00GB0PCHO",  # BLU Spark TV feature phone
    "B01CWJDPRG",  # Pantech Laser feature phone
    "B006EY0U8S",  # Motorola EX124G feature phone
    "B004G0NK8Y",  # Motorola EX128 feature phone
    "B004TF109W",  # John's Phone basic phone
    "B003L8JO5U",  # Quickfire feature phone
}

manual_asins = {
    "B00KXB2C98",  # Maxwest Gravity 6: operating system needs verification
    "B00O15EGPA",  # LG Tribute: exact model details need verification
}

df["review_status"] = "KEEP"
df["review_reason"] = "Identifiable smartphone model or smartphone operating system"

df.loc[df["parent_asin"].isin(exclude_asins), "review_status"] = "EXCLUDE"
df.loc[df["parent_asin"].isin(exclude_asins), "review_reason"] = (
    "Feature phone, mini phone, tablet or WiFi hotspot"
)

df.loc[df["parent_asin"].isin(manual_asins), "review_status"] = "NEEDS_MANUAL_CHECK"
df.loc[df["parent_asin"].isin(manual_asins), "review_reason"] = (
    "Exact device type or smartphone operating system needs verification"
)

if len(df) != 100:
    raise ValueError(f"Expected 100 products, found {len(df)}")

all_reviewed = exclude_asins | manual_asins
missing = all_reviewed - set(df["parent_asin"])

if missing:
    raise ValueError(f"ASINs not found in input: {missing}")

df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("\nREVIEW COMPLETED")
print("-------------------------")
print(df["review_status"].value_counts().to_string())
print("\nTotal products:", len(df))
print("Saved:", output_file)
