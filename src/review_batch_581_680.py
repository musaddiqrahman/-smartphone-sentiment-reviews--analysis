
import pandas as pd
from pathlib import Path

input_file = Path("data/interim/possible_smartphones_681_780.csv")
output_file = Path("data/interim/reviewed_smartphone_products_681_780.csv")

df = pd.read_csv(input_file)

exclude_asins = {
    "B003KWXWDW",  # LG KS365 feature phone
    "B003S6LGMY",  # LG GX500 feature phone
    "B008VDCSUS",  # Motorola MOTOKEY feature phone
    "B000WPFE1S",  # Motorola W490 feature phone
    "B000PD2118",  # Sony Ericsson K610i feature phone
    "B002RS46FS",  # LG BL40 proprietary feature phone
    "B0046735QE",  # LG Cookie Plus feature phone
    "B00MY72PLO",  # Pantech Renue feature phone
    "B005DIPTLO",  # Sony Ericsson Txt Pro feature phone
    "B0081Q9Y9I",  # BLU Q360T feature phone
    "B01GW6H2DS",  # BLU Energy Diamond, feature phone
    "B07WNNGZQ6",  # Mini pen-style phone
    "B08MX48TBG",  # PADY mini flip phone
}

manual_asins = {
    "B07RZ1FSRT",  # Verizon Palm Titanium: exact model needs checking
}

df["review_status"] = "KEEP"
df["review_reason"] = "Identifiable smartphone model or smartphone OS"

df.loc[df["parent_asin"].isin(exclude_asins), "review_status"] = "EXCLUDE"
df.loc[df["parent_asin"].isin(exclude_asins), "review_reason"] = (
    "Feature phone or mini phone; not suitable for smartphone-only dataset"
)

df.loc[df["parent_asin"].isin(manual_asins), "review_status"] = "NEEDS_MANUAL_CHECK"
df.loc[df["parent_asin"].isin(manual_asins), "review_reason"] = (
    "Exact smartphone model needs verification"
)

if len(df) != 100:
    raise ValueError(f"Expected 100 products, found {len(df)}")

missing_excludes = exclude_asins - set(df["parent_asin"])
missing_manual = manual_asins - set(df["parent_asin"])

if missing_excludes or missing_manual:
    raise ValueError(
        f"ASIN verification failed. Missing EXCLUDE: {missing_excludes}; "
        f"Missing MANUAL: {missing_manual}"
    )

df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("\nREVIEW COMPLETED")
print("-------------------------")
print(df["review_status"].value_counts().to_string())
print("\nTotal products:", len(df))
print("Saved:", output_file)
