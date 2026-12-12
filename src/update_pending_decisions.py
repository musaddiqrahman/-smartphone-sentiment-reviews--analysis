
import pandas as pd
from pathlib import Path

file = Path("data/interim/pending_smartphone_final_decisions.csv")
df = pd.read_csv(file)

decisions = {
    "B08782T24C": (
        "EXCLUDE",
        "Exact smartphone model could not be reliably identified"
    ),
    "B09FJPLJWP": (
        "EXCLUDE",
        "Xiaomi model name missing; smartphone identity unverified"
    ),
    "B0BHWWCRRQ": (
        "KEEP",
        "Asixxsix I13 Pro Max: Android 11 smartphone listing; low-confidence generic model"
    ),
    "B00OGYY084": (
        "EXCLUDE",
        "WAVA B12: Android smartphone identity not confirmed"
    ),
}

for index, row in df.iterrows():
    asin = str(row["parent_asin"]).strip()

    if asin in decisions:
        decision, reason = decisions[asin]
        df.at[index, "classification"] = decision
        df.at[index, "classification_reason"] = reason

df.to_csv(file, index=False)

print("FINAL PENDING CLASSIFICATION")
print("Total products:", len(df))
print(df["classification"].value_counts())
print("Saved:", file)
