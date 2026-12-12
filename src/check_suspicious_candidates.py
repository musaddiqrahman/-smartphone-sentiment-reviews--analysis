
import pandas as pd

file = "data/interim/validated_smartphone_candidates.csv"

df = pd.read_csv(file)

candidates = df[
    df["final_decision"] == "SMARTPHONE_CANDIDATE"
].copy()

# Search for obvious non-smartphone products
suspicious_words = [
    "ipod",
    "flip phone",
    "feature phone",
    "senior phone",
    "dumb phone",
    "keypad phone",
    "basic phone",
    "phone case",
    "smartphone case",
    "screen protector",
    "phone charger",
    "charging cable",
    "phone holder",
    "phone stand",
    "replacement battery",
    "walkie talkie",
    "two way radio",
    "landline"
    "screenless smartphone"
    "landlinescreenless smartphone"
]

pattern = "|".join(suspicious_words)

suspicious = candidates[
    candidates["title"].str.contains(
        pattern,
        case=False,
        na=False
    )
]
suspicious = suspicious[
    suspicious["parent_asin"] != "B07TXM1YMW"
]


columns = [
    "parent_asin",
    "title",
    "brand",
    "model",
    "operating_system",
    "os",
    "form_factor"
]

suspicious[columns].to_csv(
    "data/interim/suspicious_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Total smartphone candidates:", len(candidates))
print("Suspicious products found:", len(suspicious))
print("Saved: data/interim/suspicious_candidates.csv")
