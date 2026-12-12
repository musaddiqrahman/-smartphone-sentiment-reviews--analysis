
import pandas as pd
from pathlib import Path

input_file = Path(
    "data/interim/pending_smartphone_classification.csv"
)

output_file = Path(
    "data/interim/pending_smartphone_final_decisions.csv"
)

df = pd.read_csv(input_file)

# ASIN-based decisions for previously uncertain products
decisions = {
    "B0BF619TYN": ("KEEP", "Xiaomi smartphone"),
    "B01LXLH405": ("KEEP", "ZTE Citrine smartphone"),
    "B001A5JS9S": ("MANUAL_CHECK", "C520 exact model unclear"),
    "B0081Q9XVC": ("EXCLUDE", "Basic phone"),
    "B08W1P46WF": ("MANUAL_CHECK", "Model identity unclear"),
    "B081Z4YYW2": ("MANUAL_CHECK", "Model identity unclear"),
    "B06XDSHLN8": ("KEEP", "Yezz Andy 4E4 Android smartphone"),
    "B002PLQQ82": ("MANUAL_CHECK", "Model identity unclear"),
    "B01N5PACC8": ("EXCLUDE", "7-inch tablet/phablet"),
    "B0033WSDVK": ("EXCLUDE", "Motorola feature phone"),
    "B06XWVLWB1": ("KEEP", "FCC identifies industrial smartphone"),
    "B006ZFSUMO": ("EXCLUDE", "Basic phone"),
    "B08782T24C": ("MANUAL_CHECK", "Product model unidentified"),
    "B09QKK5TDC": ("MANUAL_CHECK", "Generic Android listing"),
    "B00A6FX4SY": ("MANUAL_CHECK", "Unverified phone clone"),
    "B00LA6A3W8": ("MANUAL_CHECK", "Unverified phone clone"),
    "B09Z39KB6V": ("MANUAL_CHECK", "Specialized accessibility device"),
    "B082YGMWSF": ("EXCLUDE", "CAT B26 basic 2G phone"),
    "B079NJD6T2": ("KEEP", "HTC 10 evo smartphone"),
    "B00H87XB2W": ("KEEP", "BLU Life One smartphone"),
    "B095YBT9GR": ("MANUAL_CHECK", "Generic Android listing"),
    "B073WWY3Y5": ("MANUAL_CHECK", "Model specifications unclear"),
    "B07RZ1FSRT": ("MANUAL_CHECK", "Palm model unidentified"),
    "B00O15EGPA": ("KEEP", "LG Tribute Android smartphone"),
    "B00KXB2C98": ("MANUAL_CHECK", "Maxwest model needs verification"),
    "B01N1HBAOE": ("MANUAL_CHECK", "Kyocera exact model unclear"),
    "B07XQBG9ND": ("MANUAL_CHECK", "Simplified Android flip phone"),
    "B09FJPLJWP": ("MANUAL_CHECK", "Product model unidentified"),
    "B0BHWWCRRQ": ("MANUAL_CHECK", "Generic Android listing"),
    "B079Q9H47T": ("MANUAL_CHECK", "Hyundai model needs verification"),
    "B01IMTX7I2": ("EXCLUDE", "Basic phone"),
    "B00OGYY084": ("MANUAL_CHECK", "WAVA model needs verification"),
    "B00QL3URZI": ("KEEP", "Android smartphone"),
    "B08Y1T8PPT": ("MANUAL_CHECK", "Product model unidentified"),
    "B09859S1XT": ("EXCLUDE", "Feature-phone style device"),
    "B00M2GGBJE": ("MANUAL_CHECK", "Model identity unclear"),
    "B004DAHT8O": ("EXCLUDE", "Java feature phone"),
}

# Preserve existing KEEP / EXCLUDE decisions.
# Apply corrections only to uncertain records.
for index, row in df.iterrows():
    asin = str(row["parent_asin"]).strip()

    if asin in decisions:
        old = str(row["classification"]).upper()

        if old in ["MANUAL_CHECK", "LIKELY_KEEP"]:
            decision, reason = decisions[asin]
            df.at[index, "classification"] = decision
            df.at[index, "classification_reason"] = reason

df.to_csv(output_file, index=False)

print("FINAL DECISION FILE CREATED")
print("Total products:", len(df))
print("\nFinal classification:")
print(df["classification"].value_counts())
print("\nSaved:", output_file)
