
import pandas as pd
from pathlib import Path

source = Path("data/interim/possible_smartphones_181_to_end.csv")

df = pd.read_csv(source)
batch = df.iloc[0:100].copy()

# Products that are clearly not smartphones
exclude_asins = {
    "B0060P8WVS",  # Huawei M735 basic phone
    "B00OSW74JQ",  # LG 306G
    "B01L7DF84Q",  # Samsung T528G
    "B001Q3LSVU",  # LG KP500 Cookie
    "B077XF5QN2",  # BM10 mini Bluetooth phone
    "B074N4LW1R",  # L8star Bluetooth dialer
    "B0057K6EVC",  # LG 800G
    "B07XRT8QRZ",  # Tosuny flip phone
    "B09NQ5SSN8",  # Android smartwatch
    "B001PKTRK8",  # LG Vu
    "B008WR08X2",  # Alcatel OT-808A
    "B01E4SUWH4",  # ZTE Z223
    "B01NGWIASA",  # BLU Tank Xtreme
    "B08XR1L7YS",  # Plum Ram 9 KaiOS phone
}

# Product identity is unclear from title alone
manual_asins = {
    "B0081Q9XVC",  # BLU Q360T
    "B08W1P46WF",  # Q Link Monarch Z5
    "B081Z4YYW2",  # V Mobile J5
    "B06XDSHLN8",  # Yezz 4E4
    "B002PLQQ82",  # Odyssey phone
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
        return "Feature phone, basic phone, smartwatch or Bluetooth dialer"
    if row["review_status"] == "NEEDS_MANUAL_CHECK":
        return "Smartphone status requires model or OS verification"
    return "Title indicates a smartphone or smartphone operating system"

batch["review_reason"] = batch.apply(reason, axis=1)

batch.to_csv(
    "data/interim/reviewed_smartphone_products_181_280.csv",
    index=False
)

print("\nCLASSIFICATION COMPLETED")
print("------------------------")
print(batch["review_status"].value_counts())
print("\nTotal records:", len(batch))
print("\nSaved: data/interim/reviewed_smartphone_products_181_280.csv")
