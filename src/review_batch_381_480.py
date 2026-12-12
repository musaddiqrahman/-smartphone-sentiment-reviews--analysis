
import pandas as pd
from pathlib import Path

source = Path("data/interim/possible_smartphones_181_to_end.csv")

df = pd.read_csv(source)
batch = df.iloc[200:300].copy()

# Clearly non-smartphone devices
exclude_asins = {
    "B002KKCT2K",  # LG KP500 Cookie
    "B003KTMWUE",  # LG GD510
    "B004D2HV2Q",  # Sharp Sidekick LX
    "B00F8YP22O",  # BLU Dash D171a
    "B08BLHRGF7",  # XBOSS mini phone
    "B007BYSMTE",  # BLU S210 Deejay Touch
    "B00367LOCW",  # Quickfire GTX 75
    "B07WWSX9D9",  # Mini pen-style Bluetooth dialer
    "B07WNPF8SG",  # Mini pen-style Bluetooth dialer
    "B002VJK4HW",  # T-Mobile Tap
    "B00J8VHZZU",  # LG T375 Cookie Smart
}

# Need additional verification
manual_asins = {
    "B00LA6A3W8",  # HDC S5 Android clone
    "B09Z39KB6V",  # BlindShell Classic II
    "B082YGMWSF",  # CAT B26 rugged phone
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
        return "Feature phone, mini dialer or non-smartphone device"
    if row["review_status"] == "NEEDS_MANUAL_CHECK":
        return "Smartphone status needs additional model verification"
    return "Title indicates a smartphone or smartphone operating system"

batch["review_reason"] = batch.apply(reason, axis=1)

output = Path("data/interim/reviewed_smartphone_products_381_480.csv")
batch.to_csv(output, index=False)

print("\nCLASSIFICATION COMPLETED")
print("------------------------")
print(batch["review_status"].value_counts())
print("\nTotal records:", len(batch))
print("\nSaved:", output)

