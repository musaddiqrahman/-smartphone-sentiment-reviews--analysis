import pandas as pd

file = "data/interim/validated_smartphone_candidates.csv"

df = pd.read_csv(file)

manual = df[
    df["final_decision"] == "MANUAL_REVIEW"
].copy()

# Combine useful product information
manual["all_info"] = (
    manual["title"].fillna("") + " " +
    manual["operating_system"].fillna("") + " " +
    manual["os"].fillna("") + " " +
    manual["form_factor"].fillna("")
).str.lower()

# Possible smartphone indicators
smartphone_words = [
    "smartphone",
    "android",
    "iphone",
    "ios",
    "symbian",
    "palm web os",
    "palm os",
    "windows phone",
    "samsung galaxy",
    "google pixel",
    "motorola moto",
    "redmi",
    "oneplus"
]

# Clear non-smartphone indicators
exclude_words = [
    "feature phone",
    "senior phone",
    "basic phone",
    "keypad phone",
    "tablet",
    "ipad",
    "ipod",
    "modem",
    "satellite kit",
    "screenless"
]

def classify(text):

    if any(word in text for word in exclude_words):
        return "LIKELY_EXCLUDE"

    if any(word in text for word in smartphone_words):
        return "POSSIBLE_SMARTPHONE"

    return "NEEDS_MANUAL_CHECK"


manual["review_status"] = manual["all_info"].apply(classify)

print("\nMANUAL REVIEW ANALYSIS")
print(manual["review_status"].value_counts())

manual.to_csv(
    "data/interim/manual_review_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: data/interim/manual_review_analysis.csv")
